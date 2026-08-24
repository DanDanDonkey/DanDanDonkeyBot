import json
import logging
import os
import re
import threading
from datetime import datetime, timezone
from typing import Optional

from llm_calls import COMMUNITY_WEIGHT_DEFAULT, EXTREMIZATION_ALPHA

logger = logging.getLogger(__name__)

_DEFAULT_PATH = "reports/postmortem.jsonl"
_TRACKER_MD_PATH = "reports/brier_tracker.md"
_MIN_RESOLVED_FOR_ADAPTIVE = 5
_ALPHA_GRID = [round(x * 0.1, 1) for x in range(8, 19)]  # 0.8 .. 1.8
_POST_ID_RE = re.compile(r"/questions/(\d+)")
_file_lock = threading.Lock()
_alpha_cache: tuple[float, dict] | None = None


def _postmortem_path() -> str:
    return os.environ.get("DANDAN_POSTMORTEM_PATH", _DEFAULT_PATH)


def _load_all(path: str | None = None) -> list[dict]:
    path = path or _postmortem_path()
    if not os.path.exists(path):
        return []
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                logger.warning(f"Skipping malformed postmortem line: {line[:80]}")
    return records


def _save_all(records: list[dict], path: str | None = None) -> None:
    path = path or _postmortem_path()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp_path = path + ".tmp"
    with open(tmp_path, "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    os.replace(tmp_path, path)


def _post_id_from_url(url: str) -> Optional[int]:
    match = _POST_ID_RE.search(url or "")
    return int(match.group(1)) if match else None


def _round_prob(value: Optional[float]) -> Optional[float]:
    if value is None:
        return None
    return round(float(value), 4)


def log_prediction(
    question_url: str,
    question_text: str,
    prediction: float,
    community_pred: Optional[float],
    ensemble_pred: float,
    question_type: str = "binary",
    metadata: dict | None = None,
    alpha: float | None = None,
    community_weight: float | None = None,
) -> None:
    from ensemble import get_community_weight

    extra = metadata or {}
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "question_url": question_url,
        "question_text": question_text[:200],
        "question_type": question_type,
        "prediction": _round_prob(prediction),
        "community_pred": _round_prob(community_pred),
        "ensemble_pred": _round_prob(ensemble_pred),
        "alpha": round(float(alpha if alpha is not None else EXTREMIZATION_ALPHA), 3),
        "community_weight": (
            community_weight
            if community_weight is not None
            else get_community_weight(question_text)
        ),
        "resolution": None,
        "brier_score": None,
        "community_brier": None,
        **extra,
    }
    with _file_lock:
        records = _load_all()
        kept = []
        for existing in records:
            same_url = existing.get("question_url") == question_url
            unresolved = existing.get("resolution") is None
            if same_url and unresolved:
                continue
            kept.append(existing)
        kept.append(record)
        _save_all(kept)
    logger.info(f"  Postmortem logged: {question_url}")


def _binary_outcome(question) -> Optional[float]:
    typed = getattr(question, "typed_resolution", None)
    if typed is True:
        return 1.0
    if typed is False:
        return 0.0
    raw = getattr(question, "resolution_string", None)
    if isinstance(raw, str):
        lowered = raw.strip().lower()
        if lowered == "yes":
            return 1.0
        if lowered == "no":
            return 0.0
    return None


def _is_canceled(question) -> bool:
    raw = getattr(question, "resolution_string", None)
    if isinstance(raw, str) and raw.strip().lower() in {"annulled", "ambiguous"}:
        return True
    typed = getattr(question, "typed_resolution", None)
    name = type(typed).__name__ if typed is not None else ""
    return name == "CanceledResolution" or getattr(typed, "value", None) in {
        "annulled",
        "ambiguous",
    }


def refresh_resolutions(client, path: str | None = None) -> int:
    """Fill in Metaculus yes/no resolutions and Brier scores. Returns rows updated."""
    updated = 0
    with _file_lock:
        records = _load_all(path)
        for rec in records:
            if rec.get("resolution") is not None:
                continue
            if rec.get("question_type", "binary") != "binary":
                continue
            url = rec.get("question_url") or ""
            post_id = _post_id_from_url(url)
            if post_id is None:
                continue
            try:
                question = client.get_question_by_post_id(post_id)
            except Exception as e:
                logger.warning(f"Could not refresh {url}: {e}")
                continue
            if _is_canceled(question):
                rec["resolution"] = "canceled"
                rec["brier_score"] = None
                rec["community_brier"] = None
                updated += 1
                continue
            outcome = _binary_outcome(question)
            if outcome is None:
                continue
            rec["resolution"] = outcome
            pred = rec.get("prediction")
            if isinstance(pred, (int, float)):
                rec["brier_score"] = round((float(pred) - outcome) ** 2, 6)
            comm = rec.get("community_pred")
            if isinstance(comm, (int, float)):
                rec["community_brier"] = round((float(comm) - outcome) ** 2, 6)
            updated += 1
            logger.info(
                f"  Resolved {url}: outcome={outcome} brier={rec.get('brier_score')}"
            )
        if updated:
            _save_all(records, path)
            global _alpha_cache
            _alpha_cache = None
    return updated


def _resolved_binary(records: list[dict]) -> list[dict]:
    resolved = []
    for rec in records:
        if rec.get("question_type", "binary") != "binary":
            continue
        resolution = rec.get("resolution")
        if resolution not in (0, 1, 0.0, 1.0):
            continue
        if rec.get("prediction") is None:
            continue
        resolved.append(rec)
    return resolved


def _model_prob_list(rec: dict) -> list[float]:
    raw = rec.get("model_probs") or {}
    if isinstance(raw, dict):
        values = [float(v) for v in raw.values() if isinstance(v, (int, float))]
        if values:
            return values
    ensemble_pred = rec.get("ensemble_pred")
    if isinstance(ensemble_pred, (int, float)):
        return [float(ensemble_pred)]
    return []


def replay_prediction(rec: dict, alpha: float) -> Optional[float]:
    from ensemble import community_anchored_blend, extremize_log_odds

    probs = _model_prob_list(rec)
    if not probs:
        return None
    ensemble_pred = extremize_log_odds(probs, alpha=alpha)
    weight = rec.get("community_weight")
    if not isinstance(weight, (int, float)):
        weight = COMMUNITY_WEIGHT_DEFAULT
    return community_anchored_blend(
        ensemble_pred,
        rec.get("community_pred"),
        float(weight),
        log=False,
    )


def choose_adaptive_alpha(*, force: bool = False) -> tuple[float, dict]:
    """Pick log-odds α that would have minimized Brier on resolved questions."""
    global _alpha_cache
    if _alpha_cache is not None and not force:
        return _alpha_cache

    records = _resolved_binary(_load_all())
    usable = [r for r in records if _model_prob_list(r)]
    info = {
        "n_resolved": len(records),
        "n_usable": len(usable),
        "min_needed": _MIN_RESOLVED_FOR_ADAPTIVE,
        "source": "default",
        "best_brier": None,
        "default_brier": None,
        "grid": {},
    }
    if len(usable) < _MIN_RESOLVED_FOR_ADAPTIVE:
        info["source"] = (
            f"default (need {_MIN_RESOLVED_FOR_ADAPTIVE} resolved, have {len(usable)})"
        )
        _alpha_cache = (EXTREMIZATION_ALPHA, info)
        return _alpha_cache

    def mean_brier(alpha: float) -> Optional[float]:
        scores = []
        for rec in usable:
            replayed = replay_prediction(rec, alpha)
            if replayed is None:
                continue
            scores.append((replayed - float(rec["resolution"])) ** 2)
        if not scores:
            return None
        return sum(scores) / len(scores)

    default_brier = mean_brier(EXTREMIZATION_ALPHA)
    best_alpha = EXTREMIZATION_ALPHA
    best_brier = default_brier if default_brier is not None else float("inf")
    grid = {}
    for alpha in _ALPHA_GRID:
        score = mean_brier(alpha)
        if score is None:
            continue
        grid[str(alpha)] = round(score, 6)
        closer_to_default = abs(alpha - EXTREMIZATION_ALPHA) < abs(
            best_alpha - EXTREMIZATION_ALPHA
        )
        if score < best_brier - 1e-9 or (
            abs(score - best_brier) <= 1e-9 and closer_to_default
        ):
            best_alpha = alpha
            best_brier = score

    info.update(
        {
            "source": "adaptive",
            "best_brier": round(best_brier, 6) if best_brier != float("inf") else None,
            "default_brier": round(default_brier, 6) if default_brier is not None else None,
            "grid": grid,
        }
    )
    logger.info(
        f"Adaptive α={best_alpha:.2f} (default {EXTREMIZATION_ALPHA:.2f}, "
        f"n={len(usable)}, brier={info['best_brier']} vs default {info['default_brier']})"
    )
    _alpha_cache = (best_alpha, info)
    return _alpha_cache


def compute_postmortem_stats(postmortem_path: str | None = None) -> dict:
    path = postmortem_path or _postmortem_path()
    if not os.path.exists(path):
        return {"error": "No postmortem file found"}

    records = _load_all(path)
    resolved = _resolved_binary(records)
    open_count = sum(
        1
        for r in records
        if r.get("resolution") is None and r.get("question_type", "binary") == "binary"
    )
    canceled = sum(1 for r in records if r.get("resolution") == "canceled")

    if not resolved:
        alpha, alpha_info = choose_adaptive_alpha()
        return {
            "error": "No resolved predictions found",
            "n_open": open_count,
            "n_canceled": canceled,
            "alpha": alpha,
            "alpha_source": alpha_info.get("source"),
        }

    brier_scores = [
        float(r["brier_score"])
        if r.get("brier_score") is not None
        else (float(r["prediction"]) - float(r["resolution"])) ** 2
        for r in resolved
    ]
    avg_brier = sum(brier_scores) / len(brier_scores)

    by_type: dict[str, list[float]] = {}
    for rec, score in zip(resolved, brier_scores):
        qt = rec.get("question_type", "binary")
        by_type.setdefault(qt, []).append(score)
    brier_by_type = {k: sum(v) / len(v) for k, v in by_type.items()}

    community_brier = [
        float(r["community_brier"])
        if r.get("community_brier") is not None
        else (float(r["community_pred"]) - float(r["resolution"])) ** 2
        for r in resolved
        if r.get("community_pred") is not None
    ]
    avg_community_brier = (
        sum(community_brier) / len(community_brier) if community_brier else None
    )

    bins: dict[float, list[float]] = {}
    for rec in resolved:
        bin_key = round(float(rec["prediction"]) * 10) / 10
        bins.setdefault(bin_key, []).append(float(rec["resolution"]))
    calibration = {
        str(k): {"predicted": k, "actual": sum(v) / len(v), "count": len(v)}
        for k, v in sorted(bins.items())
    }

    alpha, alpha_info = choose_adaptive_alpha()
    recommendations = []
    if avg_community_brier is not None:
        if avg_brier > avg_community_brier * 1.1:
            recommendations.append(
                f"Bot Brier ({avg_brier:.4f}) > Community ({avg_community_brier:.4f}). "
                f"Consider increasing COMMUNITY_WEIGHT_DEFAULT above {COMMUNITY_WEIGHT_DEFAULT}."
            )
        elif avg_brier < avg_community_brier * 0.95:
            recommendations.append(
                "Bot outperforming community — current community weight may be too high."
            )
    if alpha_info.get("source") == "adaptive" and alpha != EXTREMIZATION_ALPHA:
        recommendations.append(
            f"Adaptive α={alpha:.2f} beats default {EXTREMIZATION_ALPHA:.2f} "
            f"on {alpha_info.get('n_usable')} resolved questions."
        )

    recent = sorted(resolved, key=lambda r: r.get("timestamp") or "", reverse=True)[:10]
    recent_rows = [
        {
            "question": r.get("question_text", "")[:80],
            "url": r.get("question_url", ""),
            "prediction": r.get("prediction"),
            "community": r.get("community_pred"),
            "resolution": r.get("resolution"),
            "brier": r.get("brier_score"),
            "community_brier": r.get("community_brier"),
        }
        for r in recent
    ]

    return {
        "n_resolved": len(resolved),
        "n_open": open_count,
        "n_canceled": canceled,
        "avg_brier": round(avg_brier, 4),
        "brier_by_type": brier_by_type,
        "avg_community_brier": round(avg_community_brier, 4) if avg_community_brier else None,
        "calibration_bins": calibration,
        "alpha": alpha,
        "alpha_source": alpha_info.get("source"),
        "alpha_info": alpha_info,
        "recommendations": recommendations,
        "recent_resolved": recent_rows,
    }


def write_brier_tracker(output_path: str = _TRACKER_MD_PATH) -> None:
    stats = compute_postmortem_stats()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    alpha = stats.get("alpha", EXTREMIZATION_ALPHA)
    source = stats.get("alpha_source", "default")
    md = [
        "# Brier Tracker",
        f"*Updated: {now}*",
        f"*Calibeating α: {alpha:.2f} ({source})*",
        "",
    ]
    if "error" in stats and stats.get("n_resolved") is None:
        md += [
            stats["error"],
            f"- Open (unresolved) forecasts: {stats.get('n_open', 0)}",
            f"- Canceled: {stats.get('n_canceled', 0)}",
            "",
            "Adaptive α stays at the default until enough questions resolve.",
        ]
    else:
        comm = stats.get("avg_community_brier")
        comm_str = f"{comm:.4f}" if isinstance(comm, float) else "N/A"
        md += [
            "| Metric | Value |",
            "|--------|-------|",
            f"| Resolved | {stats.get('n_resolved', 0)} |",
            f"| Open | {stats.get('n_open', 0)} |",
            f"| Canceled | {stats.get('n_canceled', 0)} |",
            f"| Bot Brier | {stats.get('avg_brier', 'N/A')} |",
            f"| Community Brier | {comm_str} |",
            f"| Adaptive α | {alpha:.2f} |",
            "",
        ]
        if stats.get("recommendations"):
            md += ["## Recommendations", ""]
            md.extend(f"- {rec}" for rec in stats["recommendations"])
            md.append("")
        recent = stats.get("recent_resolved") or []
        if recent:
            md += [
                "## Recent resolved",
                "",
                "| Question | Pred | Community | Resolution | Bot Brier | Comm Brier |",
                "|----------|------|-----------|------------|-----------|------------|",
            ]
            for row in recent:
                q = row["question"]
                if row.get("url"):
                    q = f"[{q}]({row['url']})"
                pred = f"{row['prediction'] * 100:.1f}%" if row.get("prediction") is not None else "N/A"
                comm_cell = (
                    f"{row['community'] * 100:.1f}%"
                    if row.get("community") is not None
                    else "N/A"
                )
                res = "Yes" if row.get("resolution") == 1 else "No"
                brier = f"{row['brier']:.4f}" if row.get("brier") is not None else "N/A"
                cb = (
                    f"{row['community_brier']:.4f}"
                    if row.get("community_brier") is not None
                    else "N/A"
                )
                md.append(f"| {q} | {pred} | {comm_cell} | {res} | {brier} | {cb} |")

    with open(output_path, "w") as f:
        f.write("\n".join(md) + "\n")
    logger.info(f"Brier tracker saved to {output_path}")
