import argparse
import asyncio
import inspect
import json
import logging
import os
import re
from datetime import datetime
from typing import Literal

import dotenv

dotenv.load_dotenv()

from forecasting_tools import ForecastBot, MetaculusClient

from bot import DanDanDonkeyBot, _extract_community_float
from llm_calls import (
    COMMUNITY_WEIGHT_DEFAULT,
    COMMUNITY_WEIGHT_ECON,
    ENSEMBLE_MODELS,
    EXTREMIZATION_ALPHA,
    RESEARCH_MODEL,
    get_default_forecast_llm,
    get_parser_llm,
    get_researcher_llm,
    require_openrouter_key,
)
import run_health
from postmortem import (
    choose_adaptive_alpha,
    compute_postmortem_stats,
    refresh_resolutions,
    write_brier_tracker,
)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logging.getLogger("LiteLLM").setLevel(logging.WARNING)
logging.getLogger("LiteLLM").propagate = False

logger = logging.getLogger(__name__)

EXAMPLE_QUESTIONS = [
    "https://www.metaculus.com/questions/25523/nigel-farage-uk-pm-before-jan-1-2035/",
]


###############################################################################
# SUMMARY REPORT
###############################################################################

_MODEL_LINE = re.compile(r"- \*\*([^*]+)\*\*:\s*(\d+\.?\d*)%")


def save_summary_report(
    forecast_reports: list,
    output_path: str = "reports/summary.md",
) -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    rows = []
    for report in forecast_reports:
        if isinstance(report, Exception):
            continue
        try:
            question = report.question
            q_short = question.question_text[:80] + (
                "..." if len(question.question_text) > 80 else ""
            )
            url = getattr(question, "page_url", "")
            community_raw = _extract_community_float(question)
            community_str = f"{community_raw * 100:.1f}%" if community_raw is not None else "N/A"

            pred = getattr(report, "prediction", None)
            if not isinstance(pred, float):
                continue

            reasoning = getattr(report, "explanation", "") or ""
            model_probs = {m.group(1).strip(): m.group(2) for m in _MODEL_LINE.finditer(reasoning)}

            final_str = f"{pred * 100:.1f}%"
            delta_str = "N/A"
            if community_raw is not None:
                delta_str = f"{(pred - community_raw) * 100:+.1f}pp"

            rows.append({
                "question": q_short,
                "url": url,
                "community": community_str,
                "models": model_probs,
                "final": final_str,
                "delta": delta_str,
            })
        except Exception as e:
            logger.warning(f"Could not parse report for summary: {e}")

    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    model_names = list(ENSEMBLE_MODELS.keys())
    header_models = " | ".join(model_names)
    sep_models = " | ".join(["--------"] * len(model_names))
    alpha, alpha_info = choose_adaptive_alpha()

    md = [
        "# DanDanDonkeyBot — Forecast Summary",
        f"*Generated: {now} | Questions: {len(rows)}*",
        f"*Research: GDELT + {RESEARCH_MODEL} | Ensemble: {', '.join(model_names)} (Phase 1 + debate)*",
        f"*Calibeating α={alpha:.2f} ({alpha_info.get('source')}; default {EXTREMIZATION_ALPHA})*",
        f"*Community weight: {COMMUNITY_WEIGHT_DEFAULT} (default) / {COMMUNITY_WEIGHT_ECON} (econ)*",
        "",
        f"| # | Question | Community | {header_models} | Final | Δ Community |",
        f"|---|----------|-----------| {sep_models} |-------|-------------|",
    ]
    for i, row in enumerate(rows, 1):
        q_cell = f"[{row['question']}]({row['url']})" if row["url"] else row["question"]
        model_cells = " | ".join(
            f"{row['models'][name]}%" if name in row["models"] else "N/A"
            for name in model_names
        )
        md.append(
            f"| {i} | {q_cell} | {row['community']} | {model_cells} | {row['final']} | {row['delta']} |"
        )

    md += ["", "## Diverged from Community (>5pp)", ""]
    diverged = [
        row for row in rows
        if row["delta"] != "N/A"
        and abs(float(row["delta"].replace("pp", "").replace("+", ""))) > 5
    ]
    if diverged:
        for row in diverged:
            md.append(f"- **{row['delta']}** — {row['question']}")
    else:
        md.append("- None — all within 5pp of community.")

    stats = compute_postmortem_stats()
    md += ["", "## Brier tracker", ""]
    if "error" in stats and stats.get("n_resolved") is None:
        md.append(f"- {stats['error']}")
        md.append(f"- Open forecasts: {stats.get('n_open', 0)}")
        md.append(f"- Adaptive α: {stats.get('alpha', EXTREMIZATION_ALPHA):.2f} ({stats.get('alpha_source')})")
    else:
        md += [
            f"- Resolved: {stats.get('n_resolved', 0)} | Open: {stats.get('n_open', 0)}",
            f"- Bot Brier: {stats.get('avg_brier', 'N/A')}",
            f"- Community Brier: {stats.get('avg_community_brier', 'N/A')}",
            f"- Adaptive α: {stats.get('alpha', EXTREMIZATION_ALPHA):.2f} ({stats.get('alpha_source')})",
        ]
        if stats.get("recommendations"):
            md += ["", "### Tuning Recommendations"]
            for rec in stats["recommendations"]:
                md.append(f"- {rec}")

    with open(output_path, "w") as f:
        f.write("\n".join(md))
    logger.info(f"Summary report saved to {output_path}")


def _build_bot(*, publish: bool, skip_previous: bool) -> DanDanDonkeyBot:
    kwargs = dict(
        research_reports_per_question=1,
        predictions_per_research_report=1,
        use_research_summary_to_forecast=False,
        publish_reports_to_metaculus=publish,
        folder_to_save_reports_to="reports",
        skip_previously_forecasted_questions=skip_previous,
        extra_metadata_in_explanation=True,
        llms={
            "researcher": get_researcher_llm(),
            "default": get_default_forecast_llm(),
            "parser": get_parser_llm(),
            "summarizer": None,
        },
    )
    if "enable_summarize_research" in inspect.signature(ForecastBot.__init__).parameters:
        kwargs["enable_summarize_research"] = False
    return DanDanDonkeyBot(**kwargs)


###############################################################################
# ENTRYPOINT
###############################################################################

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DanDanDonkeyBot")
    parser.add_argument(
        "--mode",
        choices=["tournament", "metaculus_cup", "test_questions", "postmortem"],
        default="tournament",
    )
    args = parser.parse_args()

    if args.mode == "postmortem":
        client = MetaculusClient()
        try:
            n_refreshed = refresh_resolutions(client)
            logger.info(f"Refreshed {n_refreshed} resolutions")
        except Exception as e:
            logger.warning(f"Could not refresh resolutions: {e}")
        choose_adaptive_alpha(force=True)
        stats = compute_postmortem_stats()
        write_brier_tracker()
        print(json.dumps(stats, indent=2, default=str))
        raise SystemExit(0)

    require_openrouter_key()
    run_mode: Literal["tournament", "metaculus_cup", "test_questions"] = args.mode
    publish = run_mode != "test_questions"
    skip_previous = run_mode == "tournament"

    danbot = _build_bot(publish=publish, skip_previous=skip_previous)
    run_health.reset()
    client = MetaculusClient()
    try:
        n_refreshed = refresh_resolutions(client)
        logger.info(f"Refreshed {n_refreshed} resolutions from Metaculus")
    except Exception as e:
        logger.warning(f"Could not refresh resolutions: {e}")
    alpha, alpha_info = choose_adaptive_alpha(force=True)
    logger.info(
        f"Calibeating α={alpha:.2f} ({alpha_info.get('source')}, "
        f"n_resolved={alpha_info.get('n_resolved')})"
    )

    if run_mode == "tournament":
        reports1 = asyncio.run(
            danbot.forecast_on_tournament(
                client.CURRENT_AI_COMPETITION_ID, return_exceptions=True
            )
        )
        reports2 = asyncio.run(
            danbot.forecast_on_tournament(
                client.CURRENT_MINIBENCH_ID, return_exceptions=True
            )
        )
        forecast_reports = reports1 + reports2
    elif run_mode == "metaculus_cup":
        forecast_reports = asyncio.run(
            danbot.forecast_on_tournament(
                client.CURRENT_METACULUS_CUP_ID, return_exceptions=True
            )
        )
    elif run_mode == "test_questions":
        questions = [client.get_question_by_url(url) for url in EXAMPLE_QUESTIONS]
        forecast_reports = asyncio.run(
            danbot.forecast_questions(questions, return_exceptions=True)
        )

    ok = [r for r in forecast_reports if not isinstance(r, BaseException)]
    failed = [r for r in forecast_reports if isinstance(r, BaseException)]
    logger.info(
        f"Forecasts complete: {len(ok)} ok, {len(failed)} failed "
        f"(models={list(ENSEMBLE_MODELS.keys())})"
    )
    for report in ok:
        reasoning = getattr(report, "explanation", "") or ""
        for name in ENSEMBLE_MODELS:
            line = next((ln for ln in reasoning.splitlines() if f"**{name}**:" in ln), "")
            logger.info(f"  {name}: {line.strip() or 'not found in explanation'}")
    for err in failed:
        logger.error(f"Forecast failed: {err}")

    save_summary_report(forecast_reports)
    write_brier_tracker()
    run_health.log_summary()
    danbot.log_report_summary(forecast_reports)

    # Test mode exists to check the live pipeline, so a degraded run must fail it.
    if run_mode == "test_questions" and (failed or run_health.problems()):
        logger.error("Test run degraded: see the Health lines above.")
        raise SystemExit(1)
