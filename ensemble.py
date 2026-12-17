import asyncio
import logging
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional

from llm_calls import (
    COMMUNITY_WEIGHT_DEFAULT,
    COMMUNITY_WEIGHT_ECON,
    ENSEMBLE_MODELS,
    EXTREMIZATION_ALPHA,
    call_model,
)

logger = logging.getLogger(__name__)

ECON_KEYWORDS = [
    "gdp", "inflation", "unemployment", "interest rate", "fed ", "federal reserve",
    "stock", "market cap", "earnings", "revenue", "recession", "economic", "economy",
    "trade deficit", "currency", "exchange rate", "bond", "yield", "monetary",
    "fiscal", "budget", "debt", "deficit", "oil price", "commodity",
]

_P1_CONTEXT_CAP = 700

_BINARY_STRUCTURE = """

## Your Forecast (follow this structure exactly — keep each section to 2-4 sentences)

**A. Reference Class & Base Rate**
Name the reference class. What % of similar past situations resolved Yes?
Give a concrete number (e.g. "~30% of similar X situations resolve Yes").
If you cannot find a base rate, say so explicitly — do not skip this section.

**B. Inside View Adjustment**
Name ONE or TWO specific facts from the research brief that shift you from the base rate.
State clearly: does each fact push the probability UP or DOWN, and by roughly how much?

**C. Probability Range**
Before your final number, state a range (e.g. "I estimate 30–50%").
In one sentence: what would push you to the low end? The high end?

**D. Community Prior Check**
State the Metaculus community prediction (if in research above).
If you deviate by more than 10pp, name the specific evidence that justifies it.
If you have no specific counter-evidence, default to within 10pp of the community.

**E. Final Probability**
One line only: "Probability: ZZ%"
"""

_PHASE2_DEBATE_STRUCTURE = """

## Debate Task (keep each section to 2-3 sentences)

**1. Diagnose the disagreement**
What is the single biggest gap between the forecasters above?
Is it: (a) different reference class / base rate, (b) different weight on a specific
piece of evidence, or (c) different interpretation of the community prior?

**2. Steel-man the outlier**
Take the forecast furthest from the median. Write its strongest possible case
using only evidence from the research brief. No dismissals.

**3. What the outlier missed**
Name one specific thing the outlier ignored or underweighted from the research.

**4. Coherence check**
In one sentence: does your Phase 1 reasoning actually justify your Phase 1 number,
or is there a mismatch you need to correct?

**5. Revised forecast**
Range first (e.g. "35–45%"), then: "Revised Probability: ZZ%"
"""


###############################################################################
# ENSEMBLE MATH
###############################################################################

# "Probability: 35%", "**Probability:** 35%", "Probability: **35%**", "Probability: 0.35".
# A heading such as "Probability Range" does not match because a colon must follow "Probability".
_PROB_LINE = re.compile(
    r"(?i)\b(revised\s+)?probability\s*\**\s*[:=]\s*\**\s*(\d+(?:\.\d+)?)\s*(%)?"
)


def parse_probability(text: str) -> Optional[float]:
    """Read the model's stated final probability.

    Returns None when there is no explicit "Probability:" line (for example when the
    output was cut off), so a failed model is dropped instead of a stray percentage
    from its reasoning being used as its forecast.
    """
    matches = list(_PROB_LINE.finditer(text or ""))
    if not matches:
        return None
    revised = [m for m in matches if m.group(1)]
    m = (revised or matches)[-1]
    value = float(m.group(2))
    prob = value / 100 if (m.group(3) or value > 1) else value
    return max(0.01, min(0.99, prob))


def extremize_log_odds(
    probabilities: List[float], alpha: float = EXTREMIZATION_ALPHA
) -> float:
    if not probabilities:
        return 0.5
    clipped = [max(0.02, min(0.98, p)) for p in probabilities]
    log_odds = [math.log(p / (1 - p)) for p in clipped]
    avg_lo = sum(log_odds) / len(log_odds)
    extremized = alpha * avg_lo
    return max(0.01, min(0.99, 1 / (1 + math.exp(-extremized))))


def community_anchored_blend(
    model_pred: float,
    community_pred: Optional[float],
    community_weight: float = COMMUNITY_WEIGHT_DEFAULT,
    *,
    log: bool = True,
) -> float:
    if community_pred is None:
        return model_pred
    blended = (1 - community_weight) * model_pred + community_weight * community_pred
    if log:
        logger.info(
            f"  Community blend: ensemble={model_pred:.3f}, community={community_pred:.3f} "
            f"→ {blended:.3f} (weight={community_weight})"
        )
    return max(0.01, min(0.99, blended))


def get_community_weight(question_text: str) -> float:
    if any(kw in question_text.lower() for kw in ECON_KEYWORDS):
        logger.info("  Economics question detected → community_weight=0.55")
        return COMMUNITY_WEIGHT_ECON
    return COMMUNITY_WEIGHT_DEFAULT


_MAGNITUDE_WORDS = {
    "k", "thousand", "m", "mn", "mil", "million", "millions",
    "b", "bn", "billion", "billions", "t", "tn", "trillion", "trillions",
}


def _is_increasing(values: List[float]) -> bool:
    return all(a < b for a, b in zip(values, values[1:]))


def parse_numeric_percentiles(text: str) -> Optional[Dict[float, float]]:
    """Regex-parse "Percentile NN: value" lines.

    Returns None (so the caller falls back to the LLM parser) when a value carries a
    magnitude word like "1.2 million", or when the values do not increase with the
    percentile, rather than guessing.
    """
    matches = re.findall(
        r"[Pp]ercentile\s+(\d+)\s*:\s*[$£€]?\s*([-+]?[\d,]*\.?\d+)[ \t]*([A-Za-z]+)?",
        text,
    )
    if len(matches) < 3:
        return None
    parsed: Dict[float, float] = {}
    for raw_p, raw_v, suffix in matches:
        if suffix and suffix.lower() in _MAGNITUDE_WORDS:
            return None
        p = float(raw_p)
        if p > 1:
            p = p / 100.0
        if not 0 <= p <= 1:
            continue
        try:
            parsed[p] = float(raw_v.replace(",", ""))
        except ValueError:
            continue
    if len(parsed) < 3 or not _is_increasing([parsed[k] for k in sorted(parsed)]):
        return None
    return parsed


def parse_date_percentiles(text: str) -> Optional[Dict[float, datetime]]:
    matches = re.findall(r"[Pp]ercentile\s+(\d+)\s*:\s*(\d{4}-\d{2}-\d{2})", text)
    if len(matches) < 3:
        return None
    parsed: Dict[float, datetime] = {}
    for raw_p, raw_d in matches:
        p = float(raw_p)
        if p > 1:
            p = p / 100.0
        if not 0 <= p <= 1:
            continue
        try:
            parsed[p] = datetime.strptime(raw_d, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    if len(parsed) < 3 or not _is_increasing([parsed[k].timestamp() for k in sorted(parsed)]):
        return None
    return parsed


def average_percentile_maps(
    maps: List[Dict[float, float]],
) -> Optional[Dict[float, float]]:
    if not maps:
        return None
    keys: set[float] = set()
    for item in maps:
        keys.update(item.keys())
    averaged: Dict[float, float] = {}
    for key in sorted(keys):
        values = [item[key] for item in maps if key in item]
        if values:
            averaged[key] = sum(values) / len(values)
    # Averaging percentiles that only some models gave can break the ordering.
    if not averaged or not _is_increasing([averaged[k] for k in sorted(averaged)]):
        return None
    return averaged


def count_percentile_lines(text: str) -> int:
    return len(re.findall(r"[Pp]ercentile\s+\d+", text))


###############################################################################
# PARALLEL MODEL CALLS
###############################################################################

async def gather_ensemble_texts(prompt: str) -> Dict[str, str]:
    tasks = {
        name: call_model(model_id, prompt)
        for name, model_id in ENSEMBLE_MODELS.items()
    }
    raw = await asyncio.gather(*tasks.values(), return_exceptions=True)
    results: Dict[str, str] = {}
    for name, result in zip(tasks.keys(), raw):
        if isinstance(result, Exception):
            logger.warning(f"  {name} raised {result}")
            results[name] = ""
        else:
            results[name] = result or ""
    return results


###############################################################################
# DEBATE + CALIBEATING
###############################################################################

@dataclass
class EnsembleResult:
    final_pred: float
    ensemble_pred: float
    reasoning: str
    alpha: float
    alpha_source: str
    community_weight: float
    phase1_probs: Dict[str, Optional[float]] = field(default_factory=dict)
    phase2_probs: Dict[str, Optional[float]] = field(default_factory=dict)
    model_probs: Dict[str, float] = field(default_factory=dict)
    debate_ran: bool = False


def _fmt_prob(prob: Optional[float]) -> str:
    return f"{prob * 100:.1f}%" if prob is not None else "failed"


def format_ensemble_reasoning(
    phase1_probs: Dict[str, Optional[float]],
    phase2_texts: Dict[str, str],
    phase2_probs: Dict[str, Optional[float]],
    final_probs: Dict[str, Optional[float]],
    ensemble_pred: float,
    final_pred: float,
    community_pred: Optional[float],
    community_weight: float,
    alpha: float,
    alpha_source: str,
    debate_ran: bool,
) -> str:
    valid = [p for p in final_probs.values() if p is not None]
    spread = (max(valid) - min(valid)) * 100 if len(valid) > 1 else 0
    p1_valid = [p for p in phase1_probs.values() if p is not None]
    p1_spread = (max(p1_valid) - min(p1_valid)) * 100 if len(p1_valid) > 1 else 0

    lines = ["## Multi-Model Debate Results\n"]
    lines.append("### Phase 1 — Independent forecasts")
    if p1_valid:
        lines.append(
            f"*Range {min(p1_valid) * 100:.0f}–{max(p1_valid) * 100:.0f}% "
            f"(spread {p1_spread:.0f}pp)*"
        )
    for name in ENSEMBLE_MODELS:
        lines.append(f"- **{name}**: {_fmt_prob(phase1_probs.get(name))}")

    if debate_ran:
        lines.append("\n### Phase 2 — Debate")
        for name in ENSEMBLE_MODELS:
            lines.append(f"- **{name}**: {_fmt_prob(phase2_probs.get(name))}")
            excerpt = (phase2_texts.get(name) or "").strip()
            if excerpt:
                lines.append(f"  _{excerpt[:400]}_\n")
    else:
        lines.append("\n### Phase 2 — Skipped (not enough Phase 1 forecasts to debate)")

    lines.append("\n### Aggregation")
    lines.append(f"Spread after debate: {spread:.0f}pp")
    lines.append(
        f"Calibeating log-odds extremization (α={alpha:.2f}, {alpha_source}): "
        f"**{ensemble_pred * 100:.1f}%**"
    )
    if community_pred is not None:
        lines.append(
            f"Community blend (prior={community_pred * 100:.1f}%, weight={community_weight}): "
            f"**{final_pred * 100:.1f}%**"
        )
    else:
        lines.append(f"Final: **{final_pred * 100:.1f}%**")
    return "\n".join(lines)


async def _run_debate_round(
    question_text: str,
    phase1_texts: Dict[str, str],
    phase1_probs: Dict[str, Optional[float]],
    community_pred: Optional[float],
) -> Dict[str, str]:
    valid = [p for p in phase1_probs.values() if p is not None]
    p1_summary = (
        f"Phase 1 range: {min(valid) * 100:.0f}% – {max(valid) * 100:.0f}%  "
        f"(spread: {(max(valid) - min(valid)) * 100:.0f}pp)"
        if valid
        else "Phase 1 produced no valid probabilities."
    )
    community_line = (
        f"Metaculus community prediction: {community_pred * 100:.1f}%"
        if community_pred is not None
        else "Metaculus community prediction: unknown"
    )
    debate_context = "\n\n".join(
        f"### {name} — Phase 1: {_fmt_prob(phase1_probs.get(name))}\n"
        f"{(text or '')[:_P1_CONTEXT_CAP]}"
        for name, text in phase1_texts.items()
    )
    n_models = len(ENSEMBLE_MODELS)
    revision_prompt = (
        f"You are one of {n_models} independent forecasters debating this question:\n\n"
        f"**{question_text}**\n\n"
        f"{community_line}\n\n"
        f"**{p1_summary}** — read the other forecasts and revise yours.\n\n"
        f"## All Phase 1 Forecasts\n\n"
        f"{debate_context}\n"
        + _PHASE2_DEBATE_STRUCTURE
    )
    return await gather_ensemble_texts(revision_prompt)


async def run_forecast_ensemble(
    prompt: str,
    question_text: str,
    community_pred: Optional[float] = None,
) -> EnsembleResult:
    from postmortem import choose_adaptive_alpha

    logger.info("=== FORECAST ENSEMBLE: Phase 1 — independent forecasts ===")
    phase1_texts = await gather_ensemble_texts(prompt + _BINARY_STRUCTURE)
    phase1_probs: Dict[str, Optional[float]] = {}
    for name, text in phase1_texts.items():
        prob = parse_probability(text)
        phase1_probs[name] = prob
        logger.info(f"  Phase 1 – {name}: {_fmt_prob(prob)}")

    valid_p1 = {n: p for n, p in phase1_probs.items() if p is not None}
    debate_ran = len(valid_p1) >= 2
    phase2_texts: Dict[str, str] = {}
    phase2_probs: Dict[str, Optional[float]] = {name: None for name in ENSEMBLE_MODELS}
    final_probs: Dict[str, Optional[float]] = dict(phase1_probs)

    if debate_ran:
        logger.info("=== FORECAST ENSEMBLE: Phase 2 — debate ===")
        phase2_texts = await _run_debate_round(
            question_text, phase1_texts, phase1_probs, community_pred
        )
        for name, text in phase2_texts.items():
            prob = parse_probability(text)
            phase2_probs[name] = prob
            if prob is not None:
                final_probs[name] = prob
                logger.info(f"  Phase 2 – {name}: {prob * 100:.1f}%")
            else:
                fallback = phase1_probs.get(name)
                logger.info(
                    f"  Phase 2 – {name}: parse fail → P1 fallback {_fmt_prob(fallback)}"
                )
    else:
        logger.info("=== FORECAST ENSEMBLE: Phase 2 skipped (need ≥2 Phase 1 forecasts) ===")

    valid = [p for p in final_probs.values() if p is not None]
    alpha, alpha_info = choose_adaptive_alpha()
    alpha_source = str(alpha_info.get("source", "default"))
    if not valid:
        logger.error("All ensemble calls failed — returning 0.5")
        ensemble_pred = 0.5
    else:
        ensemble_pred = extremize_log_odds(valid, alpha=alpha)

    weight = get_community_weight(question_text)
    final_pred = community_anchored_blend(ensemble_pred, community_pred, weight)
    reasoning = format_ensemble_reasoning(
        phase1_probs,
        phase2_texts,
        phase2_probs,
        final_probs,
        ensemble_pred,
        final_pred,
        community_pred,
        weight,
        alpha,
        alpha_source,
        debate_ran,
    )
    logger.info(
        f"  Ensemble final: {final_pred * 100:.1f}% "
        f"(α={alpha:.2f} {alpha_source}, debate={'yes' if debate_ran else 'no'})"
    )
    return EnsembleResult(
        final_pred=final_pred,
        ensemble_pred=ensemble_pred,
        reasoning=reasoning,
        alpha=alpha,
        alpha_source=alpha_source,
        community_weight=weight,
        phase1_probs=phase1_probs,
        phase2_probs=phase2_probs,
        model_probs={n: p for n, p in final_probs.items() if p is not None},
        debate_ran=debate_ran,
    )
