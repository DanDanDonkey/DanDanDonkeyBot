"""Track record and postmortems.

- Every forecast is logged to reports/postmortem.jsonl with a pointer to its saved map.
- Each run refreshes resolutions from Metaculus and scores resolved forecasts:
  Brier for binary and multiple choice; for numeric and date questions, where the
  outcome fell in the forecast distribution and whether it landed inside the 90% range.
- For newly resolved questions, MAP_MODEL rereads the saved map and writes a postmortem:
  which assumptions were wrong and what to do differently. Its one-line lessons are fed
  into future map drafts.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
from datetime import datetime, timezone, timedelta
from typing import Optional

import numpy as np

from llm_calls import MAP_MODEL, chat

logger = logging.getLogger(__name__)

REPORTS = "reports"
_DEFAULT_PATH = os.path.join(REPORTS, "postmortem.jsonl")
TRACK_RECORD_PATH = os.path.join(REPORTS, "track_record.md")
POSTMORTEM_DIR = os.path.join(REPORTS, "postmortems")
LESSONS_PATH = os.path.join(REPORTS, "lessons.jsonl")
MAX_REVIEWS_PER_RUN = 5
LESSONS_IN_PROMPT = 10
_POST_ID_RE = re.compile(r"/questions/(\d+)")
_file_lock = threading.Lock()


def _postmortem_path() -> str:
    return os.environ.get("DANDAN_POSTMORTEM_PATH", _DEFAULT_PATH)


def _load_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                logger.warning(f"Skipping malformed line in {path}: {line[:80]}")
    return out


def _load_all(path: str | None = None) -> list[dict]:
    return _load_jsonl(path or _postmortem_path())


def _save_all(records: list[dict], path: str | None = None) -> None:
    path = path or _postmortem_path()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        for rec in records:
            f.write(json.dumps(rec, default=str) + "\n")
    os.replace(tmp, path)


def post_id_from_url(url: str) -> Optional[int]:
    match = _POST_ID_RE.search(url or "")
    return int(match.group(1)) if match else None


###############################################################################
# LOGGING
###############################################################################


def log_prediction(
    *,
    question_url: str,
    question_text: str,
    question_type: str,
    prediction,
    map_path: str | None,
    cost_usd: float | None = None,
    options: list[str] | None = None,
    resolves_at: datetime | None = None,
) -> None:
    """prediction: float (binary), {option: p} (multiple choice) or
    [[percentile, value], ...] (numeric; dates as unix timestamps)."""
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "question_url": question_url,
        "question_text": question_text[:300],
        "question_type": question_type,
        "prediction": prediction,
        "options": options,
        "map_path": map_path,
        "cost_usd": cost_usd,
        "resolves_at": resolves_at.isoformat() if resolves_at else None,
        "resolution": None,
        "score": None,
        "reviewed": False,
    }
    with _file_lock:
        kept = [
            r for r in _load_all()
            if not (r.get("question_url") == question_url and r.get("resolution") is None)
        ]
        kept.append(record)
        _save_all(kept)
    logger.info(f"  Logged forecast for {question_url}")


###############################################################################
# RESOLUTIONS AND SCORES
###############################################################################


def _resolution_of(question, qtype: str):
    """Returns ("canceled", None), ("ok", value) or (None, None) if unresolved."""
    typed = getattr(question, "typed_resolution", None)
    if typed is None:
        return None, None
    kind = type(typed).__name__
    if kind == "CanceledResolution":
        return "canceled", None
    if kind == "OutOfBoundsResolution":
        return "ok", typed.value  # "above_upper_bound" / "below_lower_bound"
    if qtype == "binary" and isinstance(typed, bool):
        return "ok", 1.0 if typed else 0.0
    if qtype == "date" and isinstance(typed, datetime):
        return "ok", typed.timestamp()
    if qtype == "numeric" and isinstance(typed, (int, float)):
        return "ok", float(typed)
    if qtype == "multiple_choice" and isinstance(typed, str):
        return "ok", typed
    return None, None


def percentile_of_outcome(percentiles: list[list[float]], outcome) -> float:
    """Where the outcome fell in the forecast: 0 = below everything, 1 = above everything."""
    if outcome == "below_lower_bound":
        return 0.0
    if outcome == "above_upper_bound":
        return 1.0
    ps = [p for p, _ in percentiles]
    vs = [v for _, v in percentiles]
    x = float(outcome)
    if x <= vs[0]:
        return ps[0] / 2
    if x >= vs[-1]:
        return (1 + ps[-1]) / 2
    return float(np.interp(x, vs, ps))


def score(rec: dict, outcome) -> dict:
    qtype, pred = rec.get("question_type"), rec.get("prediction")
    if qtype == "binary":
        return {"brier": round((float(pred) - float(outcome)) ** 2, 6)}
    if qtype == "multiple_choice":
        probs = pred or {}
        brier = sum((p - (1.0 if opt == outcome else 0.0)) ** 2 for opt, p in probs.items())
        return {"brier": round(brier, 6), "p_outcome": round(float(probs.get(outcome, 0.0)), 4)}
    pit = percentile_of_outcome(pred, outcome)
    return {"outcome_percentile": round(pit, 4), "in_90_range": 0.05 <= pit <= 0.95}


# A record with no scheduled resolution time is re-checked at most this often.
RECHECK_HOURS = 12


def _due_for_check(rec: dict, now: datetime) -> bool:
    """Only ask Metaculus about questions that could have resolved: each lookup takes a
    few seconds, and checking every open forecast on every run grows without limit."""
    def parse(value):
        try:
            t = datetime.fromisoformat(value)
        except (TypeError, ValueError):
            return None
        return t if t.tzinfo else t.replace(tzinfo=timezone.utc)

    resolves_at = parse(rec.get("resolves_at"))
    if resolves_at:
        return resolves_at <= now
    checked = parse(rec.get("checked_at"))
    if checked:
        return now - checked >= timedelta(hours=RECHECK_HOURS)
    return True


def refresh_resolutions(client, path: str | None = None) -> int:
    """Fill in Metaculus resolutions and scores. Returns how many records changed."""
    updated = 0
    touched = False
    now = datetime.now(timezone.utc)
    with _file_lock:
        records = _load_all(path)
        for rec in records:
            if rec.get("resolution") is not None or not _due_for_check(rec, now):
                continue
            post_id = post_id_from_url(rec.get("question_url") or "")
            if post_id is None:
                continue
            try:
                question = client.get_question_by_post_id(post_id)
            except Exception as e:
                logger.warning(f"Could not refresh {rec.get('question_url')}: {e}")
                continue
            touched = True
            rec["checked_at"] = now.isoformat()
            if not rec.get("resolves_at") and getattr(question, "scheduled_resolution_time", None):
                rec["resolves_at"] = question.scheduled_resolution_time.isoformat()
            status, value = _resolution_of(question, rec.get("question_type", "binary"))
            if status is None:
                continue
            if status == "canceled":
                rec["resolution"] = "canceled"
            else:
                rec["resolution"] = value
                try:
                    rec["score"] = score(rec, value)
                except Exception as e:
                    logger.warning(f"Could not score {rec.get('question_url')}: {e}")
            rec["resolved_at"] = datetime.now(timezone.utc).isoformat()
            updated += 1
            logger.info(f"  Resolved {rec.get('question_url')}: {rec['resolution']} {rec.get('score')}")
        if updated or touched:
            _save_all(records, path)
    return updated


###############################################################################
# MAP POSTMORTEMS
###############################################################################

_REVIEW_TASK = """
This question has resolved. Here is the probability map the bot used, with its forecast.

Outcome: {outcome}
Score: {score}

Write a short postmortem in markdown:
1. **What happened** in one or two sentences.
2. **Assumptions that were wrong**: name the node ids, what the map assumed, and what
   turned out to be true. Say whether the evidence at the time could have shown it.
3. **Structure**: was a path to the actual outcome missing or mis-weighted?
4. **Was this luck or a mistake?** A good forecast can still miss.
5. End with exactly one line starting "LESSON:" giving one concrete, reusable rule for
   building future maps. If there is nothing to learn, write "LESSON: none".
"""


def _outcome_text(rec: dict) -> str:
    res = rec.get("resolution")
    if rec.get("question_type") == "date" and isinstance(res, (int, float)):
        return datetime.fromtimestamp(res, timezone.utc).strftime("%Y-%m-%d")
    return str(res)


def _slug_for(rec: dict) -> str:
    pid = post_id_from_url(rec.get("question_url") or "")
    return str(pid) if pid else re.sub(r"\W+", "-", rec.get("question_text", "q"))[:60]


async def review_resolved(max_reviews: int = MAX_REVIEWS_PER_RUN) -> int:
    """Write postmortems for resolved, unreviewed forecasts that have a saved map."""
    with _file_lock:
        records = _load_all()
    todo = [
        r for r in records
        if r.get("resolution") not in (None, "canceled")
        and not r.get("reviewed")
        and r.get("map_path") and os.path.exists(r["map_path"])
    ][:max_reviews]
    done = 0
    for rec in todo:
        with open(rec["map_path"]) as f:
            saved = json.load(f)
        context = json.dumps(
            {k: saved.get(k) for k in (
                "question", "final_map", "final_forecast", "sensitivity", "contested",
                "debate_arguments", "calibration", "past_cases",
            )},
            indent=1, default=str,
        )[:60_000]
        try:
            result = await chat(
                MAP_MODEL,
                _REVIEW_TASK.format(outcome=_outcome_text(rec), score=json.dumps(rec.get("score"))),
                shared="# Saved map record\n" + context,
                step="postmortem",
                max_tokens=2000,
            )
        except Exception as e:
            logger.warning(f"Postmortem stopped: {e}")
            break
        if not result.text.strip():
            continue
        os.makedirs(POSTMORTEM_DIR, exist_ok=True)
        path = os.path.join(POSTMORTEM_DIR, f"{_slug_for(rec)}.md")
        with open(path, "w") as f:
            f.write(f"# {rec.get('question_text')}\n\n{rec.get('question_url')}\n\n{result.text}\n")
        lesson = next(
            (ln.split(":", 1)[1].strip() for ln in result.text.splitlines() if ln.strip().upper().startswith("LESSON:")),
            "",
        )
        if lesson and lesson.lower() != "none":
            os.makedirs(REPORTS, exist_ok=True)
            with open(LESSONS_PATH, "a") as f:
                f.write(json.dumps({"lesson": lesson, "question_url": rec.get("question_url"),
                                    "date": datetime.now(timezone.utc).date().isoformat()}) + "\n")
        _mark_reviewed(rec.get("question_url"), path)
        done += 1
    return done


def _mark_reviewed(url: str, path: str) -> None:
    with _file_lock:
        records = _load_all()
        for r in records:
            if r.get("question_url") == url and r.get("resolution") is not None:
                r["reviewed"] = True
                r["review_path"] = path
        _save_all(records)


def recent_lessons(n: int = LESSONS_IN_PROMPT) -> list[str]:
    return [x["lesson"] for x in _load_jsonl(LESSONS_PATH)[-n:] if x.get("lesson")]


###############################################################################
# SUMMARY
###############################################################################


def compute_stats(path: str | None = None) -> dict:
    records = _load_all(path)
    resolved = [r for r in records if r.get("resolution") not in (None, "canceled") and r.get("score")]
    stats: dict = {
        "n_logged": len(records),
        "n_open": sum(1 for r in records if r.get("resolution") is None),
        "n_canceled": sum(1 for r in records if r.get("resolution") == "canceled"),
        "n_resolved": len(resolved),
        "total_cost_usd": round(sum(float(r.get("cost_usd") or 0) for r in records), 2),
    }
    for qtype in ("binary", "multiple_choice"):
        briers = [r["score"]["brier"] for r in resolved if r.get("question_type") == qtype]
        if briers:
            stats[f"{qtype}_n"] = len(briers)
            stats[f"{qtype}_brier"] = round(sum(briers) / len(briers), 4)
    cont = [r["score"] for r in resolved if r.get("question_type") in ("numeric", "date")]
    if cont:
        stats["continuous_n"] = len(cont)
        stats["continuous_in_90_range"] = round(sum(1 for s in cont if s.get("in_90_range")) / len(cont), 3)
    return stats


def write_track_record(output_path: str = TRACK_RECORD_PATH) -> None:
    stats = compute_stats()
    records = _load_all()
    lines = [
        "# DanDanDonkeyBot track record",
        f"*Updated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC*",
        "",
        f"- Forecasts logged: {stats['n_logged']} (open {stats['n_open']}, resolved {stats['n_resolved']}, canceled {stats['n_canceled']})",
        f"- Model cost of logged forecasts: ${stats['total_cost_usd']:.2f}",
    ]
    if "binary_brier" in stats:
        lines.append(f"- Binary Brier: {stats['binary_brier']} over {stats['binary_n']} (always saying 50% scores 0.25; lower is better)")
    if "multiple_choice_brier" in stats:
        lines.append(f"- Multiple choice Brier: {stats['multiple_choice_brier']} over {stats['multiple_choice_n']}")
    if "continuous_in_90_range" in stats:
        lines.append(
            f"- Numeric and date: outcome inside the 90% range {stats['continuous_in_90_range'] * 100:.0f}% of the time "
            f"over {stats['continuous_n']} (well calibrated is about 90%)"
        )
    resolved = [r for r in records if r.get("resolution") not in (None, "canceled")]
    if resolved:
        lines += ["", "## Resolved", "", "| Question | Type | Outcome | Score | Postmortem |", "|---|---|---|---|---|"]
        for r in resolved[-50:]:
            review = f"[read]({os.path.relpath(r['review_path'], REPORTS)})" if r.get("review_path") else ""
            lines.append(
                f"| [{r.get('question_text', '')[:70]}]({r.get('question_url')}) | {r.get('question_type')} | "
                f"{_outcome_text(r)} | {json.dumps(r.get('score'))} | {review} |"
            )
    lessons = recent_lessons()
    if lessons:
        lines += ["", "## Recent lessons fed into new maps", ""] + [f"- {x}" for x in lessons]
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        f.write("\n".join(lines) + "\n")
