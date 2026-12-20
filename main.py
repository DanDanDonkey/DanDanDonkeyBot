import argparse
import asyncio
import json
import logging
import os
import time
from datetime import datetime
from typing import Literal

import dotenv

dotenv.load_dotenv()

from forecasting_tools import MetaculusClient

import run_health
from bot import RUN_LOG, DanDanDonkeyBot
from llm_calls import (
    DEBATE_MODELS,
    BudgetExceeded,
    HELPER_MODEL,
    MAP_MODEL,
    RUN_COSTS,
    get_cached_llm,
    log_key_credit,
    require_openrouter_key,
)
from postmortem import compute_stats, refresh_resolutions, review_resolved, write_track_record

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logging.getLogger("LiteLLM").setLevel(logging.WARNING)
logging.getLogger("LiteLLM").propagate = False
logging.getLogger("httpx").setLevel(logging.WARNING)

logger = logging.getLogger(__name__)

TEST_TOURNAMENT = "bot-testing-area"

# Credit floors on the OpenRouter key, so the prize tournaments keep first call on the
# donated credit: the Metaculus Cup (practice, no prizes for bots) stops well before
# the seasonal tournament and MiniBench do.
CREDIT_FLOOR_USD = {
    "tournament": float(os.environ.get("TOURNAMENT_CREDIT_FLOOR_USD") or 5),
    "metaculus_cup": float(os.environ.get("CUP_CREDIT_FLOOR_USD") or 40),
    "test_questions": 2.0,
}
CREDIT_FLOOR_USD["live"] = CREDIT_FLOOR_USD["tournament"]


def credit_below_floor(credit: dict | None, run_mode: str) -> bool:
    """True if the key reports less credit left than this mode's floor."""
    left = (credit or {}).get("limit_remaining")
    if not isinstance(left, (int, float)):
        return False  # no limit on the key, or it could not be read: carry on
    floor = CREDIT_FLOOR_USD.get(run_mode, 0.0)
    if left < floor:
        logger.warning(f"Only ${left:.2f} of credit left, below the ${floor:.2f} floor for {run_mode}; not forecasting")
        return True
    return False
TEST_TYPES = ("binary", "numeric", "multiple_choice", "date")


###############################################################################
# SUMMARY REPORT
###############################################################################

def save_summary_report(forecast_reports: list, output_path: str = "reports/summary.md") -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    failed = [r for r in forecast_reports if isinstance(r, BaseException)]
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    md = [
        "# DanDanDonkeyBot run summary",
        f"*{now} | forecasts made: {len(RUN_LOG)} | failed: {len(failed)} | "
        f"model cost this run: ${RUN_COSTS.spent:.2f} of ${RUN_COSTS.limit:.2f} cap*",
        f"*Map: {MAP_MODEL} | debate: {', '.join(DEBATE_MODELS)} | helper: {HELPER_MODEL}*",
        "",
        "| # | Question | Type | Forecast | Debated | Calibration flags | Cost | Map |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for i, row in enumerate(RUN_LOG, 1):
        title = row["title"][:80] + ("..." if len(row["title"]) > 80 else "")
        q_cell = f"[{title}]({row['url']})" if row.get("url") else title
        cost = f"${row['cost']:.2f}" if row.get("cost") is not None else "?"
        map_link = os.path.relpath(row["map"], os.path.dirname(output_path))
        md.append(
            f"| {i} | {q_cell} | {row['type']} | {row['forecast']} | "
            f"{'yes' if row['debated'] else 'no'} | {row['flags']} | {cost} | [view]({map_link}) |"
        )
    if failed:
        md += ["", "## Failed", ""] + [f"- {type(e).__name__}: {str(e)[:300]}" for e in failed]
    if RUN_COSTS.by_step:
        md += ["", "## Cost by step (whole run)", ""]
        for step, amount in sorted(RUN_COSTS.by_step.items(), key=lambda kv: -kv[1]):
            md.append(f"- {step}: ${amount:.3f}")
    stats = compute_stats()
    md += ["", "## Track record", "", "```json", json.dumps(stats, indent=2), "```"]
    with open(output_path, "w") as f:
        f.write("\n".join(md) + "\n")
    logger.info(f"Summary report saved to {output_path}")


def _build_bot(*, publish: bool, skip_previous: bool) -> DanDanDonkeyBot:
    return DanDanDonkeyBot(
        research_reports_per_question=1,
        predictions_per_research_report=1,
        use_research_summary_to_forecast=False,
        publish_reports_to_metaculus=publish,
        folder_to_save_reports_to="reports",
        skip_previously_forecasted_questions=skip_previous,
        extra_metadata_in_explanation=True,
        enable_summarize_research=False,
        # Only for ForecastBot internals; the pipeline calls its models directly.
        llms={
            "default": get_cached_llm(MAP_MODEL),
            "parser": get_cached_llm(HELPER_MODEL),
            "researcher": get_cached_llm(HELPER_MODEL),
            "summarizer": None,
        },
    )


def _one_of_each_type(client: MetaculusClient) -> list:
    """One open question of each type from the bot-testing area, to exercise every path."""
    questions = client.get_all_open_questions_from_tournament(TEST_TOURNAMENT)
    picked = {}
    for q in questions:
        qtype = getattr(q, "question_type", None)
        if qtype in TEST_TYPES and qtype not in picked:
            picked[qtype] = q
    missing = [t for t in TEST_TYPES if t not in picked]
    if missing:
        logger.warning(f"No open {', '.join(missing)} question in {TEST_TOURNAMENT}")
    return list(picked.values())


async def _postmortems() -> None:
    try:
        n = await review_resolved()
        if n:
            logger.info(f"Wrote {n} postmortem(s)")
    except Exception as e:
        logger.warning(f"Postmortems skipped: {e}")


def _tournament_ids(client: MetaculusClient, run_mode: str) -> list:
    if run_mode == "tournament":
        return [client.CURRENT_AI_COMPETITION_ID, client.CURRENT_MINIBENCH_ID]
    if run_mode == "metaculus_cup":
        return [client.CURRENT_METACULUS_CUP_ID]
    return []


def _forecast_pass(danbot: DanDanDonkeyBot, client: MetaculusClient, modes: list[str]) -> list:
    """Forecast every new open question in the given modes' tournaments, once."""
    reports: list = []
    credit = log_key_credit()
    for mode in modes:
        if credit_below_floor(credit, mode):
            continue
        for tid in _tournament_ids(client, mode):
            try:
                reports += asyncio.run(danbot.forecast_on_tournament(tid, return_exceptions=True))
            except BudgetExceeded:
                raise
            except Exception as e:  # e.g. Metaculus briefly down: try again next pass
                logger.error(f"Could not forecast on tournament {tid}: {type(e).__name__}: {e}")
    return reports


def _live_loop(danbot: DanDanDonkeyBot, client: MetaculusClient, minutes: float, interval: float) -> list:
    """Check for new questions every `interval` minutes for `minutes` minutes.

    Seasonal tournament questions are open for only about 3 hours, and GitHub runs
    scheduled workflows hours late when it is busy, so one long run that polls catches
    questions a 20-minute schedule misses. The schedule only has to restart it.
    """
    deadline = time.monotonic() + minutes * 60
    reports: list = []
    passes = 0
    while True:
        passes += 1
        try:
            new = _forecast_pass(danbot, client, ["tournament", "metaculus_cup"])
        except BudgetExceeded as e:
            logger.warning(f"Run budget reached, stopping: {e}")
            break
        reports += new
        if RUN_COSTS.spent >= RUN_COSTS.limit:
            logger.warning(f"Run budget of ${RUN_COSTS.limit:.2f} reached, stopping")
            break
        if new:
            logger.info(f"Pass {passes}: {len(new)} forecast(s); {len(reports)} this run")
            save_summary_report(reports)
            write_track_record()
        if time.monotonic() + interval * 60 >= deadline:
            _signal_restart()
            break
        time.sleep(interval * 60)
    logger.info(f"Live run finished after {passes} passes")
    return reports


def _signal_restart() -> None:
    """Tell the workflow this run reached its deadline normally, so it starts the next.
    A run that stops early (budget reached) doesn't, and waits for the schedule."""
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a") as f:
            f.write("restart=true\n")


###############################################################################
# ENTRYPOINT
###############################################################################

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DanDanDonkeyBot")
    parser.add_argument(
        "--mode",
        choices=["live", "tournament", "metaculus_cup", "test_questions", "postmortem"],
        default="tournament",
    )
    parser.add_argument("--loop-minutes", type=float, default=320,
                        help="live mode: how long to keep checking for new questions")
    parser.add_argument("--interval-minutes", type=float, default=10,
                        help="live mode: minutes between checks")
    args = parser.parse_args()
    client = MetaculusClient()

    if args.mode == "postmortem":
        require_openrouter_key()
        try:
            logger.info(f"Refreshed {refresh_resolutions(client)} resolutions")
        except Exception as e:
            logger.warning(f"Could not refresh resolutions: {e}")
        asyncio.run(_postmortems())
        write_track_record()
        print(json.dumps(compute_stats(), indent=2))
        raise SystemExit(0)

    require_openrouter_key()
    run_mode: Literal["live", "tournament", "metaculus_cup", "test_questions"] = args.mode
    if run_mode != "live" and credit_below_floor(log_key_credit(), run_mode):
        raise SystemExit(0)
    publish = run_mode != "test_questions"
    # Each question is forecast once; re-forecasting every open question on every
    # check would spend the credit many times over.
    skip_previous = run_mode != "test_questions"

    danbot = _build_bot(publish=publish, skip_previous=skip_previous)
    run_health.reset()
    try:
        logger.info(f"Refreshed {refresh_resolutions(client)} resolutions from Metaculus")
    except Exception as e:
        logger.warning(f"Could not refresh resolutions: {e}")

    if run_mode == "live":
        forecast_reports = _live_loop(danbot, client, args.loop_minutes, args.interval_minutes)
    elif run_mode in ("tournament", "metaculus_cup"):
        forecast_reports = _forecast_pass(danbot, client, [run_mode])
    else:
        questions = _one_of_each_type(client)
        forecast_reports = asyncio.run(danbot.forecast_questions(questions, return_exceptions=True))

    ok = [r for r in forecast_reports if not isinstance(r, BaseException)]
    failed = [r for r in forecast_reports if isinstance(r, BaseException)]
    logger.info(f"Forecasts complete: {len(ok)} ok, {len(failed)} failed, model cost ${RUN_COSTS.spent:.2f}")
    for err in failed:
        logger.error(f"Forecast failed: {type(err).__name__}: {err}")

    if run_mode != "test_questions":
        asyncio.run(_postmortems())
    save_summary_report(forecast_reports)
    write_track_record()
    run_health.log_summary()
    danbot.log_report_summary(forecast_reports)

    # Test mode exists to check the live pipeline, so a degraded run must fail it.
    if run_mode == "test_questions" and (failed or run_health.problems() or not ok):
        logger.error("Test run degraded: see the Health lines above.")
        raise SystemExit(1)
