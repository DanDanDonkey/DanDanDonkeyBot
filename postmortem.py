import json
import logging
import os
from datetime import datetime, timezone
from typing import Optional

from ensemble import get_community_weight
from llm_calls import COMMUNITY_WEIGHT_DEFAULT, EXTREMIZATION_ALPHA

logger = logging.getLogger(__name__)

_POSTMORTEM_PATH = "reports/postmortem.jsonl"


def log_prediction(
    question_url: str,
    question_text: str,
    prediction: float,
    community_pred: Optional[float],
    ensemble_pred: float,
    question_type: str = "binary",
    metadata: dict | None = None,
) -> None:
    os.makedirs(os.path.dirname(_POSTMORTEM_PATH), exist_ok=True)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "question_url": question_url,
        "question_text": question_text[:200],
        "question_type": question_type,
        "prediction": round(prediction, 4),
        "community_pred": round(community_pred, 4) if community_pred is not None else None,
        "ensemble_pred": round(ensemble_pred, 4),
        "alpha": EXTREMIZATION_ALPHA,
        "community_weight": get_community_weight(question_text),
        "resolution": None,
        "brier_score": None,
        **(metadata or {}),
    }
    try:
        with open(_POSTMORTEM_PATH, "a") as f:
            f.write(json.dumps(record) + "\n")
        logger.info(f"  Postmortem logged: {question_url}")
    except Exception as e:
        logger.warning(f"Failed to log postmortem: {e}")


def compute_postmortem_stats(postmortem_path: str = _POSTMORTEM_PATH) -> dict:
    if not os.path.exists(postmortem_path):
        return {"error": "No postmortem file found"}

    records = []
    with open(postmortem_path) as f:
        for line in f:
            try:
                r = json.loads(line.strip())
                if r.get("resolution") is not None and r.get("prediction") is not None:
                    records.append(r)
            except json.JSONDecodeError:
                continue

    if not records:
        return {"error": "No resolved predictions found"}

    brier_scores = [(r["prediction"] - r["resolution"]) ** 2 for r in records]
    avg_brier = sum(brier_scores) / len(brier_scores)

    by_type: dict[str, list[float]] = {}
    for r in records:
        qt = r.get("question_type", "binary")
        by_type.setdefault(qt, []).append((r["prediction"] - r["resolution"]) ** 2)
    brier_by_type = {k: sum(v) / len(v) for k, v in by_type.items()}

    community_brier = [
        (r["community_pred"] - r["resolution"]) ** 2
        for r in records if r.get("community_pred") is not None
    ]
    avg_community_brier = (
        sum(community_brier) / len(community_brier) if community_brier else None
    )

    bins: dict[float, list[float]] = {}
    for r in records:
        bin_key = round(r["prediction"] * 10) / 10
        bins.setdefault(bin_key, []).append(r["resolution"])
    calibration = {
        str(k): {"predicted": k, "actual": sum(v) / len(v), "count": len(v)}
        for k, v in sorted(bins.items())
    }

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

    return {
        "n_resolved": len(records),
        "avg_brier": round(avg_brier, 4),
        "brier_by_type": brier_by_type,
        "avg_community_brier": round(avg_community_brier, 4) if avg_community_brier else None,
        "calibration_bins": calibration,
        "recommendations": recommendations,
    }
