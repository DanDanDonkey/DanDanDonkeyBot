"""The forecasting pipeline: build a probability map, debate it, calibrate it, simulate it.

For one question:
 1. MAP_MODEL drafts a map from the research brief and the past cases.
 2. The two critics review its structure (missing paths, double counting, conditionals
    written as plain probabilities, assumptions that should move together).
 3. MAP_MODEL merges the critiques it accepts into one shared map. In the same call it
    drills down: it breaks the one or two most influential judgments into parts, where
    the parts have their own data or are easier to estimate. It replies with the
    changed nodes only, which keeps the output (the expensive part) short.
 4. Every debate model fills in their own values for every judgment node. Data
    nodes (numbers from sources and past cases) keep the value the map gives them.
 5. Values are combined node by node (median of each model's 90% range).
 6. Sensitivity analysis finds the assumptions that move the answer most. Where the
    models' values for those assumptions would move the forecast noticeably, it goes
    to a debate round; otherwise the debate is skipped.
 7. The helper checks each assumption against its past cases and compares the map's
    answer with the plain base rate. The engine adds its own checks (negative counts,
    routes that disagree). Any flag goes back to MAP_MODEL for one revision.
 8. The final map is simulated and the forecast read off it.
"""
from __future__ import annotations

import asyncio
import json
import logging
import statistics
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
from forecasting_tools import (
    BinaryQuestion,
    DateQuestion,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericQuestion,
)

import gmap
import run_health
from examples import example_block
from cases import find_past_cases, format_cases
from postmortem import recent_lessons
from llm_calls import (
    CRITIC_MODELS,
    DEBATE_MODELS,
    HELPER_MODEL,
    MAP_MODEL,
    REPAIR_MODEL,
    chat_json,
    current_question_costs,
)

logger = logging.getLogger(__name__)

MAX_REPAIRS = 2
MAP_TOKENS = 12000                # a 40-node map with notes runs to about 8k tokens
DRILL_NODES = 2                   # judgments to consider breaking down
DRILL_MIN_SENSITIVITY = 0.15      # only ones that explain this much of the spread
TOP_NODES = 3
MIN_SENSITIVITY = 0.03
DEBATE_SPREAD_BINARY = 0.05       # 5 percentage points
DEBATE_SPREAD_OPTIONS = 0.05      # 5 points on any option
DEBATE_SPREAD_IQR_SHARE = 0.25    # a quarter of the forecast's interquartile range
BASE_RATE_GAP_BINARY = 0.20       # 20 percentage points
SWAP_SAMPLES = 8000

###############################################################################
# QUESTION
###############################################################################


@dataclass
class QuestionSpec:
    qtype: str
    options: list[str] | None = None
    lower: float | None = None   # numeric: question units; date: days after today
    upper: float | None = None
    open_lower: bool = True
    open_upper: bool = True
    today: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @classmethod
    def from_question(cls, q: MetaculusQuestion) -> "QuestionSpec":
        today = datetime.now(timezone.utc)
        if isinstance(q, BinaryQuestion):
            return cls("binary", today=today)
        if isinstance(q, MultipleChoiceQuestion):
            return cls("multiple_choice", options=list(q.options), today=today)
        if isinstance(q, DateQuestion):
            return cls(
                "date",
                lower=(q.lower_bound - today).total_seconds() / 86400,
                upper=(q.upper_bound - today).total_seconds() / 86400,
                open_lower=q.open_lower_bound,
                open_upper=q.open_upper_bound,
                today=today,
            )
        if isinstance(q, NumericQuestion):
            return cls(
                "numeric",
                lower=q.lower_bound,
                upper=q.upper_bound,
                open_lower=q.open_lower_bound,
                open_upper=q.open_upper_bound,
                today=today,
            )
        raise ValueError(f"unsupported question type {type(q).__name__}")


def _type_details(q: MetaculusQuestion, spec: QuestionSpec) -> str:
    if spec.qtype == "binary":
        return "Type: binary (yes/no)."
    if spec.qtype == "multiple_choice":
        return "Type: multiple choice. Options:\n" + "\n".join(f"- {o}" for o in spec.options or [])
    unit = getattr(q, "unit_of_measure", None) or "(no unit given)"
    if spec.qtype == "numeric":
        lo = "open (values below are possible)" if spec.open_lower else "closed"
        hi = "open (values above are possible)" if spec.open_upper else "closed"
        return (
            f"Type: numeric. Unit: {unit}.\n"
            f"Range shown on Metaculus: {spec.lower} to {spec.upper}. Lower bound {lo}; upper bound {hi}."
        )
    q_date: DateQuestion = q  # type: ignore[assignment]
    return (
        "Type: date. Your output node is in DAYS AFTER TODAY.\n"
        f"Range shown on Metaculus: {q_date.lower_bound:%Y-%m-%d} to {q_date.upper_bound:%Y-%m-%d} "
        f"({spec.lower:.0f} to {spec.upper:.0f} days after today)."
    )


def _lessons_block() -> str:
    lessons = recent_lessons()
    if not lessons:
        return ""
    return "# Lessons from past postmortems\n" + "\n".join(f"- {x}" for x in lessons) + "\n\n"


def build_shared_context(q: MetaculusQuestion, spec: QuestionSpec, brief: str, past: dict) -> str:
    """Everything every call needs, in a stable order so providers can cache it."""
    return (
        "# Question\n"
        f"{q.question_text}\n\n"
        f"Today: {spec.today:%Y-%m-%d}\n"
        f"{_type_details(q, spec)}\n\n"
        f"## Background\n{q.background_info or ''}\n\n"
        f"## Resolution criteria\n{q.resolution_criteria or ''}\n\n"
        f"## Fine print\n{q.fine_print or ''}\n\n"
        f"# Research brief\n{brief}\n\n"
        f"# Past cases (from Wikipedia)\n{format_cases(past)}\n\n"
        f"{_lessons_block()}"
        f"# How maps work\n{gmap.MAP_FORMAT_GUIDE}\n\n"
        f"Output rule for this question: {gmap.OUTPUT_RULES[spec.qtype]}\n"
    )


###############################################################################
# MAP DESCRIPTION FOR PROMPTS
###############################################################################


def _cell(text) -> str:
    """Safe inside a markdown table cell: labels like "P(B | A)" contain pipes."""
    return str(text).replace("|", "\\|").replace("\n", " ")


def forecast_summary(sim: gmap.SimResult, spec: QuestionSpec) -> str:
    if spec.qtype == "binary":
        return f"{gmap.binary_probability(sim) * 100:.1f}% chance of Yes"
    if spec.qtype == "multiple_choice":
        return ", ".join(f"{o}: {p * 100:.1f}%" for o, p in sim.option_probs.items())
    p5, p50, p95 = np.percentile(sim.output_values, [5, 50, 95])
    unit = " days after today" if spec.qtype == "date" else ""
    return f"median {gmap._fmt(p50)}{unit}, 90% range {gmap._fmt(p5)} to {gmap._fmt(p95)}{unit}"


def describe_map(m: dict, sim: gmap.SimResult, spec: QuestionSpec) -> str:
    lines = [f"Current forecast from this map: {forecast_summary(sim, spec)}"]
    routes = gmap.route_values(m, sim, spec.qtype)
    if routes:
        lines.append("Routes: " + "; ".join(f"{k} = {gmap._fmt(v)}" for k, v in routes.items()))
    lines += ["", "| id | label | section | kind | value | simulated 90% range | influence |", "|---|---|---|---|---|---|---|"]
    for node in m["nodes"]:
        st = sim.node_stats(node["id"])
        value = gmap.describe_dist(node["dist"]) if node["kind"] == "input" else f"= {node['formula']}"
        kind = node.get("role", "judgment") if node["kind"] == "input" else "formula"
        infl = f"{sim.sensitivity.get(node['id'], 0):.2f}" if node["kind"] == "input" else ""
        unit = f" {node['unit']}" if node.get("unit") else ""
        lines.append(
            f"| {node['id']} | {_cell(node.get('label', ''))} | {_cell(node.get('section', ''))} | {kind} | "
            f"{_cell(value)} | {gmap._fmt(st['p5'])} to {gmap._fmt(st['p95'])}{_cell(unit)} | {infl} |"
        )
    lines.append("\n(Influence: share of the forecast's variation explained by that input, 0 to 1.)")
    lines.append("\nFull map JSON:\n```json\n" + json.dumps(m, separators=(",", ":")) + "\n```")
    return "\n".join(lines)


###############################################################################
# STEP 1-3: DRAFT, CRITIQUE, MERGE
###############################################################################

_DRAFT_TASK = """
Build a probability map for this question, in the style of the worked example below.

How to build it:
1. Past cases go inside the map. Enter the numbers from past cases as data nodes
   (role "data"), one group per case or era, in a "Past cases" section, and combine
   them with pick(...) so the spread between cases reaches the forecast. If no past
   cases fit the whole question, attach them lower down, to the step in the chain that
   does have a track record (how often similar votes pass, how long similar talks took).
2. Where you can, estimate the answer by two routes in the same map: one from the past
   cases, one from the mechanism (the chain of events or quantities that decides the
   question under the resolution criteria). Name both in "routes", add a gap node, and
   combine them in a result node. The routes must rest on different evidence: if both
   count the same events, their agreement proves nothing. Build each from its own
   evidence and never nudge one toward the other. If you cannot find independent
   evidence for a second route, use one route and leave "routes" out.
3. Put detail where the forecast is uncertain. Split a judgment into parts when the parts
   have their own data or are easier to estimate than the whole. Do not add nodes that
   would not change the answer.
4. Use 3 to 12 judgment inputs, and as many data nodes as the sources support, up to
   about 40 nodes in all.
5. Every judgment input needs "assumption", "evidence" citing sources like [S2], and
   "past_cases" (empty list if none fit). Every data node needs "source".
6. Ranges must be honest. A rate from two or three events is very uncertain. Counts,
   durations and prices can never be negative: use lognormal for them.
7. Steps in a chain are rarely independent. When one step makes the next more likely,
   write the next as a conditional ("P(B | A)") or add a correlation. Long chains of
   independent-looking probabilities drift too low.
8. Give every node a "section" and a "unit"; use "group" for the columns of the
   past-cases section.
9. Keep the output rule above exactly.

{example}

Reply with the map for THIS question as one JSON object in a ```json block.
"""

_REPAIR_TASK = """
This map failed validation:

{error}

The map was:
```json
{map_json}
```

Fix that problem and nothing else. Do not change any node the error does not involve.
Reply with the CHANGES only, as JSON:
```json
{{"changes": {{"nodes": [ ...each node you change or add, written in full... ],
               "remove": [], "correlations": null, "routes": null, "output": null}}}}
```
Leave "correlations", "routes" and "output" (or "outputs") null unless the error is in them.
"""

_RESEND_TASK = """
Your reply did not contain a map JSON object. Reply with the full map for this question
as one JSON object in a ```json block, following the map format above.
"""

_CRITIQUE_TASK = """
You are reviewing the STRUCTURE of a probability map another forecaster built for this
question. Do not argue about the numbers yet; that comes later.

{map_description}

Look for:
- missing paths: ways the question could resolve that the map ignores
- double counting: the same evidence or event entering twice, including two "routes"
  that rest on the same past cases or inputs and so cannot confirm each other
- conditionals written as plain probabilities (a P(B) that should be P(B | A))
- assumptions that should move together but are treated as independent
- formulas that do not match how the resolution criteria work
- an output that does not follow the output rule

Reply with JSON only:
```json
{{"issues": [{{"kind": "missing_path|double_counting|conditional|missing_correlation|formula|output|other",
   "nodes": ["node ids involved"], "problem": "...", "fix": "a concrete change"}}],
  "overall": "one or two sentences"}}
```
An empty issues list is fine if the structure is sound.
"""

_MERGE_TASK = """
You drafted this map:

{map_description}

Two reviewers critiqued its structure:

{critiques}
{drill}
Decide which critiques to accept and apply them. Reply with the CHANGES only, as JSON:
```json
{{"changes": {{"nodes": [ ...every node you add or change, each written in full... ],
               "remove": ["ids of nodes to delete"],
               "correlations": null, "routes": null, "output": null}},
  "decisions": [{{"issue": "short name", "accepted": true, "why": "..."}}],
  "expanded": [{{"node": "id", "expanded": true, "why": "..."}}]}}
```
Nodes you do not list stay as they are. Leave "correlations", "routes" and "output"
(or "outputs") null to keep them, or give the full new value to replace them.
"""

_DRILL_BLOCK = """
## Drill-down
The forecast depends most on these judgment inputs:
{targets}

For each one, decide whether breaking it into parts would ground it better: parts that
have their own data or past cases, or that are easier to estimate than the whole. If so,
keep the same node id, turn it into a formula node, and add the inputs (data and
judgment) and formulas it needs, in the same section. If it is already as grounded as
it can be, leave it as it is. Record each decision in "expanded".
"""


def apply_changes(m: dict, changes: dict) -> dict:
    """A copy of the map with a merge reply's changes applied (nodes added, replaced, removed)."""
    new = json.loads(json.dumps(m))
    remove = {str(x) for x in changes.get("remove") or []}
    nodes = [n for n in new["nodes"] if n.get("id") not in remove]
    index = {n["id"]: i for i, n in enumerate(nodes)}
    for node in changes.get("nodes") or []:
        if not isinstance(node, dict) or "id" not in node:
            continue
        if node["id"] in index:
            nodes[index[node["id"]]] = node
        else:
            index[node["id"]] = len(nodes)
            nodes.append(node)
    new["nodes"] = nodes
    for key in ("correlations", "routes", "output", "outputs"):
        if changes.get(key) is not None:
            new[key] = changes[key]
    ids = {n["id"] for n in nodes}
    new["correlations"] = [c for c in new.get("correlations") or [] if c.get("a") in ids and c.get("b") in ids]
    if new.get("routes") and not set(new["routes"]) <= ids:
        new.pop("routes")
    return new


def _map_from_reply(base: dict):
    """Read a merge reply: a changes block applied to the base map, or a full map."""
    def extract(data: dict | None) -> dict | None:
        data = data or {}
        if isinstance(data.get("map"), dict):
            return data["map"]
        if isinstance(data.get("changes"), dict):
            return apply_changes(base, data["changes"])
        return None
    return extract


def _repaired(broken: dict | None, reply: dict | None) -> dict | None:
    """A repair reply as a map: changes applied to the broken map, or a full map."""
    if not isinstance(reply, dict):
        return None
    if isinstance(reply.get("changes"), dict) and broken is not None:
        return apply_changes(broken, reply["changes"])
    if isinstance(reply.get("map"), dict):
        return reply["map"]
    return reply if "nodes" in reply else None


async def _valid_map_from(
    model: str, task: str, shared: str, spec: QuestionSpec, step: str, extract=None
) -> tuple[dict | None, gmap.SimResult | None, dict | None]:
    """Ask for a map, then validate by simulating; send errors back for repair.

    extract turns the reply into a map; by default the reply is the map itself.
    Repairs ask for the changed nodes only. The first repair goes to the cheap
    REPAIR_MODEL, since most errors are a typo in one formula; if its fix fails too,
    the second goes back to the model that built the map. A reply with no map at all
    is re-requested from the model that built it.
    """
    data, _ = await chat_json(model, task, shared=shared, step=step, max_tokens=MAP_TOKENS)
    try:
        candidate = extract(data) if extract else data
    except (TypeError, KeyError, AttributeError):
        candidate = None
    for attempt in range(MAX_REPAIRS + 1):
        if not isinstance(candidate, dict):
            error = "No map JSON object was found in the reply."
        else:
            try:
                sim = gmap.simulate(candidate, spec.qtype, spec.options)
                return candidate, sim, data
            except gmap.MapError as e:
                error = str(e)
        if attempt == MAX_REPAIRS:
            break
        logger.info(f"{step}: map invalid ({error}); asking for a repair")
        if not isinstance(candidate, dict):
            reply, _ = await chat_json(model, _RESEND_TASK, shared=shared, step=f"{step} resend", max_tokens=MAP_TOKENS)
            candidate = _repaired(None, reply)
            continue
        fixer = REPAIR_MODEL if attempt == 0 else model
        task = _REPAIR_TASK.format(error=error, map_json=json.dumps(candidate, separators=(",", ":")))
        reply, _ = await chat_json(fixer, task, shared=shared, step=f"{step} repair", max_tokens=4000)
        candidate = _repaired(candidate, reply)
    logger.warning(f"{step}: no valid map after {MAX_REPAIRS} repairs")
    return None, None, data


###############################################################################
# STEP 4-5: VALUES AND COMBINING
###############################################################################

_VALUES_TASK = """
Here is the shared map for this question:

{map_description}

Give YOUR OWN value for every judgment node, based on the research brief and the past
cases. Data nodes come from sources and are not yours to change. Keep each node's
distribution type unless it is clearly wrong. Explain each value in one or two
sentences, citing sources [S#] and past cases.

Judgment nodes: {input_ids}

Reply with JSON only:
```json
{{"values": {{"node_id": {{"dist": {{...}}, "why": "..."}}}}}}
```
"""


def _parse_values(data: dict | None, input_ids: set[str]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    raw = (data or {}).get("values")
    if not isinstance(raw, dict):
        return out
    for nid, entry in raw.items():
        if nid not in input_ids or not isinstance(entry, dict):
            continue
        dist = entry.get("dist")
        try:
            gmap.validate_dist(dist)
        except gmap.MapError:
            continue
        out[nid] = {"dist": dist, "why": str(entry.get("why", ""))[:600]}
    return out


async def collect_values(shared: str, m: dict, sim: gmap.SimResult, spec: QuestionSpec, step: str) -> dict[str, dict[str, dict]]:
    """model name -> node id -> {"dist", "why"}"""
    input_ids = [n["id"] for n in gmap.judgment_nodes(m)]
    task = _VALUES_TASK.format(map_description=describe_map(m, sim, spec), input_ids=", ".join(input_ids))
    names = list(DEBATE_MODELS)
    replies = await asyncio.gather(
        *(chat_json(DEBATE_MODELS[n], task, shared=shared, step=f"{step}: {n}") for n in names)
    )
    return {name: _parse_values(data, set(input_ids)) for name, (data, _) in zip(names, replies)}


def combine_node(base_dist: dict, model_dists: list[dict]) -> dict:
    """Median of the models' 90% ranges, rebuilt in the map's distribution type."""
    if not model_dists:
        return base_dist
    kind = base_dist["type"]
    if kind == "mixture":
        flat = [d for d in model_dists if d["type"] != "mixture"]
        if not flat:
            return base_dist
        return {"type": "mixture", "components": [{"weight": 1, "dist": d} for d in flat]}
    summaries = [gmap.dist_summary(d) for d in model_dists]
    return gmap.dist_from_quantiles(
        kind,
        statistics.median(s["p5"] for s in summaries),
        statistics.median(s["p95"] for s in summaries),
        statistics.median(s["mean"] for s in summaries),
    )


def combine(m: dict, values: dict[str, dict[str, dict]]) -> dict:
    combined = {}
    for node in gmap.judgment_nodes(m):
        dists = [v[node["id"]]["dist"] for v in values.values() if node["id"] in v]
        combined[node["id"]] = combine_node(node["dist"], dists)
    return gmap.with_values(m, combined)


###############################################################################
# STEP 6: SENSITIVITY AND DEBATE
###############################################################################


def _forecast_stat(sim: gmap.SimResult, spec: QuestionSpec):
    if spec.qtype == "binary":
        return float(np.clip(sim.output_values, 0, 1).mean())
    if spec.qtype == "multiple_choice":
        return np.array([sim.option_probs.get(o, 0.0) for o in spec.options or sorted(sim.option_probs)])
    return float(np.median(sim.output_values))


def find_contested(
    m: dict, sim: gmap.SimResult, values: dict[str, dict[str, dict]], spec: QuestionSpec
) -> list[dict]:
    """Influential nodes where the models' values would move the forecast noticeably.

    For each of the most influential assumptions, swap in each model's value (keeping
    everything else at the combined values, and the same random draws) and see how far
    the forecast moves.
    """
    judged = {n["id"] for n in gmap.judgment_nodes(m)}
    ranked = sorted(((k, v) for k, v in sim.sensitivity.items() if k in judged), key=lambda kv: kv[1], reverse=True)
    top = [nid for nid, r2 in ranked if r2 >= MIN_SENSITIVITY][:TOP_NODES]
    if spec.qtype in ("numeric", "date"):
        q25, q75 = np.percentile(sim.output_values, [25, 75])
        scale = (q75 - q25) or abs(float(np.median(sim.output_values))) * 0.1 or 1e-9
    contested = []
    for nid in top:
        per_model = {name: v[nid]["dist"] for name, v in values.items() if nid in v}
        if len(per_model) < 2:
            continue
        stats = {}
        for name, dist in per_model.items():
            try:
                swapped = gmap.simulate(gmap.with_values(m, {nid: dist}), spec.qtype, spec.options, n=SWAP_SAMPLES, with_sensitivity=False)
            except gmap.MapError:
                continue
            stats[name] = _forecast_stat(swapped, spec)
        if len(stats) < 2:
            continue
        vals = list(stats.values())
        if spec.qtype == "binary":
            spread, threshold = max(vals) - min(vals), DEBATE_SPREAD_BINARY
            shown = {k: f"{v * 100:.1f}%" for k, v in stats.items()}
        elif spec.qtype == "multiple_choice":
            arr = np.vstack(vals)
            spread, threshold = float((arr.max(0) - arr.min(0)).max()), DEBATE_SPREAD_OPTIONS
            shown = {k: ", ".join(f"{p * 100:.0f}%" for p in v) for k, v in stats.items()}
        else:
            spread = (max(vals) - min(vals)) / scale
            threshold = DEBATE_SPREAD_IQR_SHARE
            shown = {k: f"median {gmap._fmt(v)}" for k, v in stats.items()}
        logger.info(f"  node {nid}: influence {sim.sensitivity[nid]:.2f}, spread {spread:.3f} (threshold {threshold})")
        if spread > threshold:
            contested.append({
                "node": nid,
                "influence": sim.sensitivity[nid],
                "spread": round(float(spread), 4),
                "forecast_by_model": shown,
            })
    return contested


_DEBATE_TASK = """
You are {name}, one of {n_models} forecasters. The forecast depends most on the assumptions
below, and you disagree on them enough to move the answer.

{map_description}

## Contested assumptions
{contested}

Debate: for each contested node, read the other forecasters' values and reasons. Which
value is best supported by the research [S#] and the past cases? Point out what the
others got right or missed. Change your value if their argument is better; keep it if
yours is.

Reply with JSON only:
```json
{{"values": {{"node_id": {{"dist": {{...}}, "why": "your argument, 2-4 sentences"}}}},
  "argument": "one paragraph summary"}}
```
Give values for the contested nodes only.
"""


def _contested_block(m: dict, contested: list[dict], values: dict[str, dict[str, dict]]) -> str:
    by_id = {n["id"]: n for n in m["nodes"]}
    parts = []
    for c in contested:
        node = by_id[c["node"]]
        lines = [
            f"### {c['node']}: {node.get('label', '')}",
            f"Assumption: {node.get('assumption', '')}",
            f"Past cases cited: {', '.join(node.get('past_cases') or []) or 'none'}",
            f"Influence on the forecast: {c['influence']:.2f}",
        ]
        for name, v in values.items():
            if c["node"] in v:
                entry = v[c["node"]]
                forecast = c["forecast_by_model"].get(name, "?")
                lines.append(
                    f"- {name}: {gmap.describe_dist(entry['dist'])} (forecast with this value: {forecast}). "
                    f"Reason: {entry['why']}"
                )
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


async def debate(shared: str, m: dict, sim: gmap.SimResult, spec: QuestionSpec,
                 contested: list[dict], values: dict[str, dict[str, dict]]) -> tuple[dict[str, dict[str, dict]], dict[str, str]]:
    block = _contested_block(m, contested, values)
    description = describe_map(m, sim, spec)
    contested_ids = {c["node"] for c in contested}
    names = list(DEBATE_MODELS)
    replies = await asyncio.gather(*(
        chat_json(
            DEBATE_MODELS[n],
            _DEBATE_TASK.format(name=n, n_models=len(names), map_description=description, contested=block),
            shared=shared,
            step=f"debate: {n}",
        )
        for n in names
    ))
    updated = {name: dict(v) for name, v in values.items()}
    arguments = {}
    for name, (data, _) in zip(names, replies):
        revised = _parse_values(data, contested_ids)
        updated.setdefault(name, {}).update(revised)
        if data and data.get("argument"):
            arguments[name] = str(data["argument"])[:1200]
    return updated, arguments


###############################################################################
# STEP 7: CALIBRATION
###############################################################################

_CALIBRATION_TASK = """
Check this probability map against the past cases. Be strict and concrete.

{map_description}

1. For each input node, compare its value with the past cases it cites (and any other
   relevant cases above). Verdict: "fits", "too_high", "too_low", "too_narrow",
   "too_wide", or "no_cases" if no case is relevant.
2. Ignoring the map, what does the plain reference-class base rate from the past cases say?
   {base_rate_format}
   Use null if the cases do not support a base rate.
3. Structure: does the map reflect how this question actually gets decided under the
   resolution criteria? List concrete problems, or an empty list.

Reply with JSON only:
```json
{{"node_checks": [{{"node": "id", "verdict": "fits", "note": "..."}}],
  "base_rate": {base_rate_example},
  "base_rate_basis": "which cases and how you counted",
  "structure_issues": []}}
```
"""

_BASE_RATE_FORMATS = {
    "binary": ("Give the share of similar cases that resolved the way this question's Yes would.", '{"probability": 0.3}'),
    "numeric": ("Give the 5th, 50th and 95th percentiles of the outcome across similar cases, in the question's units.", '{"p5": 1, "p50": 2, "p95": 3}'),
    "date": ("Give the 5th, 50th and 95th percentiles in DAYS AFTER TODAY implied by similar cases.", '{"p5": 30, "p50": 120, "p95": 400}'),
    "multiple_choice": ("Give the share of similar cases matching each option.", '{"Option name": 0.5}'),
}

_REVISE_TASK = """
A calibration check raised these flags on your map:

{flags}

Current map:

{map_description}

For each flag, either change the map or keep it and say why. You may change input values.
If a structural flag is right, you may return a revised full map; list every input node
whose value you deliberately changed in "changed_nodes" (other inputs keep their current
debated values).

Reply with JSON only:
```json
{{"values": {{"node_id": {{"dist": {{...}}, "why": "..."}}}},
  "map": null,
  "changed_nodes": [],
  "responses": [{{"flag": "...", "action": "changed|kept", "why": "..."}}]}}
```
"""


def calibration_flags(check: dict | None, sim: gmap.SimResult, spec: QuestionSpec) -> list[str]:
    if not check:
        return []
    flags = []
    for nc in check.get("node_checks") or []:
        if isinstance(nc, dict) and nc.get("verdict") not in (None, "fits", "no_cases"):
            flags.append(f"Node {nc.get('node')}: {nc.get('verdict')}. {nc.get('note', '')}")
    br = check.get("base_rate")
    basis = check.get("base_rate_basis", "")
    try:
        if spec.qtype == "binary" and isinstance(br, dict) and br.get("probability") is not None:
            p_map = float(np.clip(sim.output_values, 0, 1).mean())
            p_base = float(br["probability"])
            if abs(p_map - p_base) > BASE_RATE_GAP_BINARY:
                flags.append(
                    f"The map says {p_map * 100:.0f}% but the plain base rate from past cases is "
                    f"{p_base * 100:.0f}% ({basis}). Explain the gap or fix the map."
                )
        elif spec.qtype in ("numeric", "date") and isinstance(br, dict) and br.get("p50") is not None:
            p10, p90 = np.percentile(sim.output_values, [10, 90])
            p50 = float(br["p50"])
            if not p10 <= p50 <= p90:
                flags.append(
                    f"The past cases' median ({gmap._fmt(p50)}) falls outside the map's 80% range "
                    f"({gmap._fmt(p10)} to {gmap._fmt(p90)}) ({basis}). Explain the gap or fix the map."
                )
        elif spec.qtype == "multiple_choice" and isinstance(br, dict):
            for opt, p in br.items():
                if opt in sim.option_probs and abs(float(p) - sim.option_probs[opt]) > BASE_RATE_GAP_BINARY:
                    flags.append(
                        f"Option {opt!r}: map {sim.option_probs[opt] * 100:.0f}% vs past cases {float(p) * 100:.0f}% ({basis})."
                    )
    except (TypeError, ValueError):
        pass
    for issue in check.get("structure_issues") or []:
        flags.append(f"Structure: {issue}")
    return flags


async def calibrate(shared: str, m: dict, sim: gmap.SimResult, spec: QuestionSpec) -> tuple[dict, gmap.SimResult, dict]:
    fmt, example = _BASE_RATE_FORMATS[spec.qtype]
    check, _ = await chat_json(
        HELPER_MODEL,
        _CALIBRATION_TASK.format(map_description=describe_map(m, sim, spec), base_rate_format=fmt, base_rate_example=example),
        shared=shared,
        step="calibration: check",
        max_tokens=2500,
    )
    flags = gmap.sanity_warnings(m, sim, spec.qtype) + calibration_flags(check, sim, spec)
    log = {"check": check, "flags": flags, "responses": [], "revised": False}
    if not flags:
        return m, sim, log

    data, _ = await chat_json(
        MAP_MODEL,
        _REVISE_TASK.format(flags="\n".join(f"- {f}" for f in flags), map_description=describe_map(m, sim, spec)),
        shared=shared,
        step="calibration: revise",
        max_tokens=MAP_TOKENS,
    )
    data = data or {}
    log["responses"] = data.get("responses") or []
    revised = m
    new_map = data.get("map")
    if isinstance(new_map, dict):
        changed = set(data.get("changed_nodes") or [])
        current = {n["id"]: n["dist"] for n in gmap.input_nodes(m)}
        keep = {
            n["id"]: current[n["id"]]
            for n in gmap.input_nodes(new_map)
            if isinstance(n, dict) and n.get("id") in current and n["id"] not in changed
        }
        try:
            candidate = gmap.with_values(new_map, keep)
            gmap.simulate(candidate, spec.qtype, spec.options, n=2000, with_sensitivity=False)
            revised = candidate
        except (gmap.MapError, KeyError, TypeError) as e:
            logger.warning(f"Calibration revision map rejected: {e}")
    new_values = _parse_values(data, {n["id"] for n in gmap.input_nodes(revised)})
    if new_values:
        revised = gmap.with_values(revised, {k: v["dist"] for k, v in new_values.items()})
    try:
        new_sim = gmap.simulate(revised, spec.qtype, spec.options)
        log["revised"] = revised is not m
        return revised, new_sim, log
    except gmap.MapError as e:
        logger.warning(f"Calibration revision broke the map ({e}); keeping the debated map")
        return m, sim, log


###############################################################################
# DRILL-DOWN TARGETS (used by the merge step)
###############################################################################


def drill_targets(m: dict, sim: gmap.SimResult) -> list[str]:
    judged = {n["id"] for n in gmap.judgment_nodes(m)}
    ranked = sorted(((k, v) for k, v in sim.sensitivity.items() if k in judged), key=lambda kv: kv[1], reverse=True)
    return [nid for nid, r2 in ranked if r2 >= DRILL_MIN_SENSITIVITY][:DRILL_NODES]


def drill_block(m: dict, sim: gmap.SimResult, targets: list[str]) -> str:
    if not targets:
        return ""
    by_id = {n["id"]: n for n in m["nodes"]}
    lines = "\n".join(
        f"- {t}: {by_id[t].get('label', '')} (explains {sim.sensitivity[t]:.0%} of the spread; "
        f"now {gmap.describe_dist(by_id[t]['dist'])})"
        for t in targets
    )
    return _DRILL_BLOCK.format(targets=lines)


###############################################################################
# WHOLE PIPELINE
###############################################################################


@dataclass
class MapForecast:
    spec: QuestionSpec
    map: dict
    sim: gmap.SimResult
    record: dict  # everything the viewer and postmortem need


async def build_map_forecast(question: MetaculusQuestion, brief: str) -> MapForecast:
    spec = QuestionSpec.from_question(question)
    past = await find_past_cases(question, brief)
    shared = build_shared_context(question, spec, brief, past)
    record: dict = {
        "question": {
            "title": question.question_text,
            "url": question.page_url,
            "type": spec.qtype,
            "options": spec.options,
            "unit": getattr(question, "unit_of_measure", None),
            "today": spec.today.isoformat(),
            "lower": spec.lower,
            "upper": spec.upper,
        },
        "research_brief": brief,
        "past_cases": past,
    }

    # 1. draft
    draft, draft_sim, _ = await _valid_map_from(
        MAP_MODEL, _DRAFT_TASK.format(example=example_block()), shared, spec, "map: draft"
    )
    if draft is None:
        raise RuntimeError("could not build a valid map")
    record["draft_forecast"] = forecast_summary(draft_sim, spec)

    # 2. critiques
    description = describe_map(draft, draft_sim, spec)
    critic_names = list(CRITIC_MODELS)
    critic_replies = await asyncio.gather(*(
        chat_json(CRITIC_MODELS[n], _CRITIQUE_TASK.format(map_description=description), shared=shared, step=f"map: critique {n}")
        for n in critic_names
    ))
    critiques = {n: (data or {}) for n, (data, _) in zip(critic_names, critic_replies)}
    record["critiques"] = critiques

    # 3. merge the accepted critiques and drill down into the most influential judgments
    critique_text = "\n\n".join(f"### {n}\n```json\n{json.dumps(c, indent=1)}\n```" for n, c in critiques.items())
    targets = drill_targets(draft, draft_sim)
    merged, merged_sim, merge_data = await _valid_map_from(
        MAP_MODEL,
        _MERGE_TASK.format(map_description=description, critiques=critique_text,
                           drill=drill_block(draft, draft_sim, targets)),
        shared, spec, "map: merge", extract=_map_from_reply(draft),
    )
    if merged is None:
        merged, merged_sim = draft, draft_sim
    record["merge_decisions"] = (merge_data or {}).get("decisions") or []
    record["drilldown"] = {
        "targets": targets,
        "expanded": (merge_data or {}).get("expanded") or [],
        "forecast_before": record["draft_forecast"],
        "forecast_after": forecast_summary(merged_sim, spec),
    }

    # 4-5. values from every debate model, combined node by node
    values = await collect_values(shared, merged, merged_sim, spec, "values")
    answered = sum(1 for v in values.values() if v)
    run_health.record_models(question.page_url, answered, len(DEBATE_MODELS))
    record["values_round1"] = values
    combined = combine(merged, values)
    combined_sim = gmap.simulate(combined, spec.qtype, spec.options)
    record["combined_forecast"] = forecast_summary(combined_sim, spec)

    # 6. debate only where it matters
    contested = find_contested(combined, combined_sim, values, spec)
    record["contested"] = contested
    record["debate_arguments"] = {}
    if contested:
        values, arguments = await debate(shared, combined, combined_sim, spec, contested, values)
        record["debate_arguments"] = arguments
        record["values_after_debate"] = {
            name: {c["node"]: v[c["node"]] for c in contested if c["node"] in v} for name, v in values.items()
        }
        combined = combine(merged, values)
        combined_sim = gmap.simulate(combined, spec.qtype, spec.options)
        record["debated_forecast"] = forecast_summary(combined_sim, spec)

    # 7. calibration against past cases and the base rate
    final_map, final_sim, calibration = await calibrate(shared, combined, combined_sim, spec)
    record["calibration"] = calibration
    record["final_map"] = final_map
    record["final_forecast"] = forecast_summary(final_sim, spec)
    record["sensitivity"] = final_sim.sensitivity
    record["routes"] = gmap.route_values(final_map, final_sim, spec.qtype)
    record["node_stats"] = {nid: final_sim.node_stats(nid) for nid in final_sim.order}
    record["histograms"] = {nid: histogram(final_sim.samples[nid]) for nid in final_sim.order}
    if spec.qtype == "multiple_choice":
        record["option_probs"] = final_sim.option_probs
    costs = current_question_costs()
    if costs is not None:
        record["cost_usd"] = round(costs.spent, 4)
        record["cost_by_step"] = {k: round(v, 4) for k, v in costs.by_step.items()}
    return MapForecast(spec=spec, map=final_map, sim=final_sim, record=record)


def histogram(samples: np.ndarray, bins: int = 30) -> dict:
    s = np.asarray(samples, dtype=float)
    lo, hi = np.percentile(s, [1, 99])
    if hi <= lo:
        return {"lo": float(lo), "hi": float(hi), "counts": [len(s)]}
    counts, _ = np.histogram(np.clip(s, lo, hi), bins=bins, range=(lo, hi))
    return {"lo": float(lo), "hi": float(hi), "counts": counts.tolist()}


###############################################################################
# COMMENT TEXT FOR METACULUS
###############################################################################


def _route_text(v: float, spec: QuestionSpec) -> str:
    if spec.qtype in ("binary", "multiple_choice"):
        return f"{v * 100:.1f}%"
    return f"median {gmap._fmt(v)}"


def reasoning_markdown(fc: MapForecast) -> str:
    rec, m, sim = fc.record, fc.map, fc.sim
    by_id = {n["id"]: n for n in m["nodes"]}
    lines = [
        f"## Forecast: {rec['final_forecast']}",
        f"Built from a probability map with {len(m['nodes'])} nodes ({len(gmap.judgment_nodes(m))} judgments, "
        f"{len(gmap.input_nodes(m)) - len(gmap.judgment_nodes(m))} data points), simulated {gmap.N_SAMPLES:,} times.",
    ]
    if fc.spec.qtype == "binary":
        raw = float(np.clip(sim.output_values, 0, 1).mean())
        if raw < 0.01 or raw > 0.99:
            lines.append(
                f"The map itself gives {raw * 100:.2g}%. The posted forecast is held at "
                f"{gmap.binary_probability(sim) * 100:.0f}%, the bot's limit, because a map "
                "this confident is more likely to be missing a path than to be right."
            )
    if rec.get("routes"):
        lines.append("Routes: " + "; ".join(
            f"{by_id[k].get('label', k)}: {_route_text(v, fc.spec)}" for k, v in rec["routes"].items()
        ))
    lines += [
        "",
        "### Judgments, most influential first",
        "| Judgment | Value (90% range) | Influence | Basis |",
        "|---|---|---|---|",
    ]
    judged = {n["id"] for n in gmap.judgment_nodes(m)}
    for nid, r2 in sorted(sim.sensitivity.items(), key=lambda kv: kv[1], reverse=True):
        if nid not in judged:
            continue
        node = by_id[nid]
        basis = (node.get("evidence") or "")[:160]
        cases = ", ".join(node.get("past_cases") or [])
        if cases:
            basis += f" Past cases: {cases[:120]}"
        lines.append(f"| {_cell(node.get('label', nid))} | {_cell(gmap.describe_dist(node['dist']))} | {r2:.2f} | {_cell(basis.strip())} |")
    data_nodes = [n for n in gmap.input_nodes(m) if not gmap.is_judgment(n)]
    if data_nodes:
        lines += ["", "### Data used"]
        for n in data_nodes[:25]:
            lines.append(f"- {n.get('label', n['id'])}: {gmap.describe_dist(n['dist'])} ({(n.get('source') or '')[:140]})")
    formulas = [n for n in m["nodes"] if n["kind"] == "formula"]
    if formulas:
        lines += ["", "### How they combine"]
        for n in formulas:
            lines.append(f"- {n.get('label', n['id'])} = `{n['formula']}`")
    lines += ["", "### Debate"]
    if rec.get("contested"):
        for c in rec["contested"]:
            label = by_id.get(c["node"], {}).get("label", c["node"])
            lines.append(f"- **{label}**: models' values implied {', '.join(f'{k} {v}' for k, v in c['forecast_by_model'].items())}.")
        lines.append(f"- Before debate: {rec['combined_forecast']}. After: {rec.get('debated_forecast', rec['combined_forecast'])}.")
    else:
        lines.append("- The models agreed closely enough on the influential assumptions that no debate round was needed.")
    cal = rec.get("calibration") or {}
    lines += ["", "### Calibration against past cases"]
    check = cal.get("check") or {}
    if check.get("base_rate") is not None:
        lines.append(f"- Plain base rate from past cases: {json.dumps(check['base_rate'])} ({check.get('base_rate_basis', '')})")
    if cal.get("flags"):
        for f in cal["flags"]:
            lines.append(f"- Flag: {f}")
        for r in cal.get("responses") or []:
            if isinstance(r, dict):
                lines.append(f"  - {r.get('action', '')}: {r.get('why', '')}")
    else:
        lines.append("- No assumption conflicted with its past cases.")
    if rec.get("cost_usd") is not None:
        lines += ["", f"_Model cost for this forecast: ${rec['cost_usd']:.2f}_"]
    return "\n".join(lines)[:15000]
