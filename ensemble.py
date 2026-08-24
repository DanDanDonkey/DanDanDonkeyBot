import asyncio
import logging
import math
import re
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


###############################################################################
# ENSEMBLE MATH
###############################################################################

def parse_probability(text: str) -> Optional[float]:
    for pattern in [
        r"[Pp]robability[:\s]+(\d+\.?\d*)\s*%",
        r"\b(\d+\.?\d*)\s*%",
    ]:
        matches = re.findall(pattern, text)
        if matches:
            return max(0.01, min(0.99, float(matches[-1]) / 100))
    return None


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
) -> float:
    if community_pred is None:
        return model_pred
    blended = (1 - community_weight) * model_pred + community_weight * community_pred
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


def parse_numeric_percentiles(text: str) -> Optional[Dict[float, float]]:
    matches = re.findall(r"[Pp]ercentile\s+(\d+)\s*:\s*([-+]?[\d,]*\.?\d+)", text)
    if len(matches) < 3:
        return None
    parsed: Dict[float, float] = {}
    for raw_p, raw_v in matches:
        p = float(raw_p)
        if p > 1:
            p = p / 100.0
        if not 0 <= p <= 1:
            continue
        try:
            parsed[p] = float(raw_v.replace(",", ""))
        except ValueError:
            continue
    return parsed if len(parsed) >= 3 else None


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
    return parsed if len(parsed) >= 3 else None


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
    return averaged or None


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


def format_ensemble_reasoning(
    texts: Dict[str, str],
    probs: Dict[str, Optional[float]],
    ensemble_pred: float,
    final_pred: float,
    community_pred: Optional[float],
    community_weight: float,
) -> str:
    valid = [p for p in probs.values() if p is not None]
    spread = (max(valid) - min(valid)) * 100 if len(valid) > 1 else 0
    lines = ["## Multi-Model Ensemble Results\n"]
    for name in ENSEMBLE_MODELS:
        prob = probs.get(name)
        lines.append(f"- **{name}**: {f'{prob * 100:.1f}%' if prob is not None else 'failed'}")
        excerpt = (texts.get(name) or "").strip()
        if excerpt:
            lines.append(f"  _{excerpt[:400]}_\n")
    lines.append("\n### Aggregation")
    lines.append(f"Spread: {spread:.0f}pp")
    lines.append(
        f"Log-odds extremization (α={EXTREMIZATION_ALPHA}): **{ensemble_pred * 100:.1f}%**"
    )
    if community_pred is not None:
        lines.append(
            f"Community blend (prior={community_pred * 100:.1f}%, weight={community_weight}): "
            f"**{final_pred * 100:.1f}%**"
        )
    else:
        lines.append(f"Final: **{final_pred * 100:.1f}%**")
    return "\n".join(lines)


async def run_forecast_ensemble(
    prompt: str,
    question_text: str,
    community_pred: Optional[float] = None,
) -> tuple[float, float, str]:
    logger.info("=== FORECAST ENSEMBLE: 3-model parallel ===")
    texts = await gather_ensemble_texts(prompt + _BINARY_STRUCTURE)
    probs: Dict[str, Optional[float]] = {}
    for name, text in texts.items():
        prob = parse_probability(text)
        probs[name] = prob
        logger.info(f"  {name}: {f'{prob * 100:.1f}%' if prob is not None else 'PARSE FAIL'}")

    valid = [p for p in probs.values() if p is not None]
    if not valid:
        logger.error("All ensemble calls failed — returning 0.5")
        ensemble_pred = 0.5
    else:
        ensemble_pred = extremize_log_odds(valid)

    weight = get_community_weight(question_text)
    final_pred = community_anchored_blend(ensemble_pred, community_pred, weight)
    reasoning = format_ensemble_reasoning(
        texts, probs, ensemble_pred, final_pred, community_pred, weight
    )
    logger.info(f"  Ensemble final: {final_pred * 100:.1f}%")
    return final_pred, ensemble_pred, reasoning
