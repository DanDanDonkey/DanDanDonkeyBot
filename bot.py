"""DanDanDonkeyBot: research, then a debated and calibrated probability map per question.

ForecastBot (from forecasting-tools) handles fetching questions, skipping ones already
forecast, and posting. This class supplies the research and the forecasts; every
question type goes through the same map pipeline in mapping.py.
"""
import asyncio
import logging
import re
from datetime import datetime, timedelta, timezone

import dotenv
from forecasting_tools import (
    BinaryQuestion,
    ConditionalPrediction,
    ConditionalQuestion,
    DateQuestion,
    ForecastBot,
    ForecastReport,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    Percentile,
    PredictedOptionList,
    PredictionAffirmed,
    ReasonedPrediction,
    clean_indents,
)
from forecasting_tools.data_models.multiple_choice_report import PredictedOption

import gmap
from llm_calls import start_question_budget
from mapping import MapForecast, build_map_forecast, reasoning_markdown
from postmortem import log_prediction, post_id_from_url
from research import run_research as gather_research
from viewer import save_map

dotenv.load_dotenv()
logger = logging.getLogger(__name__)

# One line per forecast made in this run, for the run summary.
RUN_LOG: list[dict] = []


def _slug(question: MetaculusQuestion) -> str:
    post = question.id_of_post or post_id_from_url(question.page_url or "") or "q"
    qid = question.id_of_question or ""
    sub = getattr(question, "conditional_type", None) or ""
    raw = "-".join(str(p) for p in (post, qid, sub) if p)
    return re.sub(r"[^\w-]+", "-", raw)


class DanDanDonkeyBot(ForecastBot):
    """Live bot: AskNews + web search research, Wikipedia past cases, debated probability maps."""

    _max_concurrent_questions = 3

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._concurrency_limiter = asyncio.Semaphore(self._max_concurrent_questions)

    async def _run_individual_question(self, question: MetaculusQuestion) -> ForecastReport:
        async with self._concurrency_limiter:
            start_question_budget(question.page_url or question.question_text[:60])
            return await super()._run_individual_question(question)

    async def run_research(self, question: MetaculusQuestion) -> str:
        return await gather_research(question)

    async def _map_forecast(self, question: MetaculusQuestion, research: str) -> MapForecast:
        disclaimer = self._get_conditional_disclaimer_if_necessary(question)
        brief = f"{disclaimer}\n\n{research}" if disclaimer else research
        fc = await build_map_forecast(question, brief)
        json_path, html_path = save_map(fc.record, _slug(question))
        fc.record["map_path"] = json_path
        RUN_LOG.append({
            "title": question.question_text,
            "url": question.page_url,
            "type": fc.spec.qtype,
            "forecast": fc.record.get("final_forecast"),
            "debated": bool(fc.record.get("contested")),
            "flags": len((fc.record.get("calibration") or {}).get("flags") or []),
            "cost": fc.record.get("cost_usd"),
            "map": html_path,
        })
        logger.info(f"Map saved: {html_path}")
        return fc

    @staticmethod
    def _log(question: MetaculusQuestion, fc: MapForecast, prediction, options=None) -> None:
        # Conditional sub-questions share their parent's URL and resolve differently,
        # so they stay out of the track record.
        if getattr(question, "conditional_type", None) is not None:
            return
        log_prediction(
            question_url=question.page_url or "",
            question_text=question.question_text,
            question_type=fc.spec.qtype,
            prediction=prediction,
            map_path=fc.record.get("map_path"),
            cost_usd=fc.record.get("cost_usd"),
            options=options,
            resolves_at=getattr(question, "scheduled_resolution_time", None),
        )

    async def _run_forecast_on_binary(
        self, question: BinaryQuestion, research: str
    ) -> ReasonedPrediction[float]:
        fc = await self._map_forecast(question, research)
        p = gmap.binary_probability(fc.sim)
        self._log(question, fc, round(p, 4))
        logger.info(f"Forecasted {question.page_url}: {p:.3f}")
        return ReasonedPrediction(prediction_value=p, reasoning=reasoning_markdown(fc))

    async def _run_forecast_on_multiple_choice(
        self, question: MultipleChoiceQuestion, research: str
    ) -> ReasonedPrediction[PredictedOptionList]:
        fc = await self._map_forecast(question, research)
        probs = gmap.option_probabilities(fc.sim, list(question.options))
        prediction = PredictedOptionList(
            predicted_options=[PredictedOption(option_name=o, probability=p) for o, p in probs.items()]
        )
        self._log(question, fc, {o: round(p, 4) for o, p in probs.items()}, options=list(question.options))
        logger.info(f"Forecasted {question.page_url}: {probs}")
        return ReasonedPrediction(prediction_value=prediction, reasoning=reasoning_markdown(fc))

    async def _run_forecast_on_numeric(
        self, question: NumericQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        fc = await self._map_forecast(question, research)
        pcts = gmap.output_percentiles(
            fc.sim.output_values, question.lower_bound, question.upper_bound,
            question.open_lower_bound, question.open_upper_bound,
        )
        distribution = NumericDistribution.from_question(
            [Percentile(percentile=p, value=v) for p, v in pcts], question
        )
        self._log(question, fc, [[p, v] for p, v in pcts])
        logger.info(f"Forecasted {question.page_url}: {pcts}")
        return ReasonedPrediction(prediction_value=distribution, reasoning=reasoning_markdown(fc))

    async def _run_forecast_on_date(
        self, question: DateQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        fc = await self._map_forecast(question, research)
        spec = fc.spec
        pcts_days = gmap.output_percentiles(
            fc.sim.output_values, spec.lower, spec.upper, spec.open_lower, spec.open_upper
        )
        pcts = [(p, (spec.today + timedelta(days=d)).timestamp()) for p, d in pcts_days]
        distribution = NumericDistribution.from_question(
            [Percentile(percentile=p, value=v) for p, v in pcts], question
        )
        self._log(question, fc, [[p, v] for p, v in pcts])
        logger.info(f"Forecasted {question.page_url}: median {datetime.fromtimestamp(pcts[6][1], timezone.utc):%Y-%m-%d}")
        return ReasonedPrediction(prediction_value=distribution, reasoning=reasoning_markdown(fc))

    async def _run_forecast_on_conditional(
        self, question: ConditionalQuestion, research: str
    ) -> ReasonedPrediction[ConditionalPrediction]:
        parent_info, full_research = await self._get_question_prediction_info(
            question.parent, research, "parent"
        )
        child_info, full_research = await self._get_question_prediction_info(
            question.child, research, "child"
        )
        yes_info, full_research = await self._get_question_prediction_info(
            question.question_yes, full_research, "yes"
        )
        no_info, full_research = await self._get_question_prediction_info(
            question.question_no, full_research, "no"
        )
        full_reasoning = clean_indents(
            f"""
            ## Parent Question Reasoning
            {parent_info.reasoning}
            ## Child Question Reasoning
            {child_info.reasoning}
            ## Yes Question Reasoning
            {yes_info.reasoning}
            ## No Question Reasoning
            {no_info.reasoning}
            """
        )
        return ReasonedPrediction(
            reasoning=full_reasoning,
            prediction_value=ConditionalPrediction(
                parent=parent_info.prediction_value,
                child=child_info.prediction_value,
                prediction_yes=yes_info.prediction_value,
                prediction_no=no_info.prediction_value,
            ),
        )

    async def _get_question_prediction_info(self, question, research, question_type):
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        previous_forecasts = question.previous_forecasts
        if (
            question_type in ["parent", "child"]
            and previous_forecasts
            and question_type not in getattr(self, "force_reforecast_in_conditional", ())
        ):
            pf = previous_forecasts[-1]
            if pf.timestamp_end is None or pf.timestamp_end > datetime.now(timezone.utc):
                pretty = DataOrganizer.get_readable_prediction(pf)
                return (
                    ReasonedPrediction(
                        prediction_value=PredictionAffirmed(),
                        reasoning=f"Reaffirmed at {pretty}.",
                    ),
                    research,
                )
        info = await self._make_prediction(question, research)
        full_research = self._add_reasoning_to_research(research, info, question_type)
        return info, full_research

    def _add_reasoning_to_research(self, research, reasoning, question_type):
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        qt = question_type.title()
        return clean_indents(
            f"""
            {research}
            ---
            ## {qt} Question Info
            Previous forecast: {DataOrganizer.get_readable_prediction(reasoning.prediction_value)}
            Reasoning: ```{reasoning.reasoning}```
            Do NOT re-forecast the {qt} question.
            """
        )

    def _get_conditional_disclaimer_if_necessary(self, question):
        if question.conditional_type not in ["yes", "no"]:
            return ""
        return clean_indents(
            """
            You are forecasting the CHILD question given the parent's resolution.
            Never re-forecast the parent question.
            """
        )

