import asyncio
import logging
import re
from datetime import datetime, timezone

import dotenv
from forecasting_tools import (
    BinaryQuestion,
    ConditionalPrediction,
    ConditionalQuestion,
    DatePercentile,
    DateQuestion,
    ForecastBot,
    ForecastReport,
    GeneralLlm,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    Percentile,
    PredictedOptionList,
    PredictionAffirmed,
    ReasonedPrediction,
    clean_indents,
    structure_output,
)

from ensemble import (
    average_percentile_maps,
    count_percentile_lines,
    gather_ensemble_texts,
    parse_date_percentiles,
    parse_numeric_percentiles,
    run_forecast_ensemble,
)
from llm_calls import ENSEMBLE_MODELS
import run_health
from postmortem import log_prediction
from research import extract_community_float, run_research as gather_research

dotenv.load_dotenv()
logger = logging.getLogger(__name__)

try:
    from forecasting_tools.data_models.multiple_choice_report import PredictedOption
except ImportError:  # pragma: no cover
    PredictedOption = None  # type: ignore

try:
    from forecasting_tools import PredictionExtractor
except ImportError:
    try:
        from forecasting_tools.helpers.prediction_extractor import PredictionExtractor
    except ImportError:
        PredictionExtractor = None


def _extract_community_float(question: MetaculusQuestion) -> float | None:
    return extract_community_float(question)


class DanDanDonkeyBot(ForecastBot):
    """Live bot: GDELT + GPT-4o research, 3-model debate, calibeating aggregation."""

    _max_concurrent_questions = 3
    _structure_output_validation_samples = 1

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._concurrency_limiter = asyncio.Semaphore(self._max_concurrent_questions)

    async def _run_individual_question(self, question: MetaculusQuestion) -> ForecastReport:
        async with self._concurrency_limiter:
            return await super()._run_individual_question(question)

    async def run_research(self, question: MetaculusQuestion) -> str:
        researcher = self.get_llm("researcher")
        researcher_llm = researcher if isinstance(researcher, GeneralLlm) else None
        return await gather_research(question, researcher_llm=researcher_llm)

    async def _run_forecast_on_binary(
        self, question: BinaryQuestion, research: str
    ) -> ReasonedPrediction[float]:
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            Question background:
            {question.background_info}

            Resolution criteria (not yet satisfied):
            {question.resolution_criteria}

            {question.fine_print}

            Your research assistant's structured brief:
            {research}

            Today is {datetime.now().strftime("%Y-%m-%d")}.

            Before answering you write:
            (a) The time left until the outcome is known.
            (b) The status quo outcome if nothing changed.
            (c) The OUTSIDE VIEW base rate -- what % of similar situations historically resolved Yes?
            (d) The INSIDE VIEW adjustment -- what specific current evidence shifts the probability?
            (e) A brief No scenario.
            (f) A brief Yes scenario.
            (g) If prediction market or community forecasts are available, note them and whether you agree.

            Rationale guidelines:
            - Anchor on the outside view base rate, then adjust with inside view evidence.
            - Put extra weight on the status quo.
            - Respect prediction market and community forecasts as informative priors.
            {self._get_conditional_disclaimer_if_necessary(question)}

            The last thing you write is your final answer as: "Probability: ZZ%", 0-100
            """
        )
        community = extract_community_float(question)
        result = await run_forecast_ensemble(
            prompt, question.question_text, community
        )
        run_health.record_models(
            question.page_url, len(result.model_probs), len(ENSEMBLE_MODELS)
        )
        # Conditional sub-questions share their parent's URL and don't resolve like
        # ordinary binaries, so keep them out of the Brier tracker.
        if getattr(question, "conditional_type", None) is None:
            self._log_binary(question, community, result)
        logger.info(f"Forecasted {question.page_url}: {result.final_pred}")
        return ReasonedPrediction(
            prediction_value=result.final_pred, reasoning=result.reasoning
        )

    @staticmethod
    def _log_binary(question: BinaryQuestion, community, result) -> None:
        log_prediction(
            question_url=getattr(question, "page_url", "") or "",
            question_text=question.question_text,
            prediction=result.final_pred,
            community_pred=community,
            ensemble_pred=result.ensemble_pred,
            question_type="binary",
            alpha=result.alpha,
            community_weight=result.community_weight,
            metadata={
                "alpha_source": result.alpha_source,
                "debate_ran": result.debate_ran,
                "phase1_probs": result.phase1_probs,
                "phase2_probs": result.phase2_probs,
                "model_probs": result.model_probs,
            },
        )

    async def _run_forecast_on_multiple_choice(
        self, question: MultipleChoiceQuestion, research: str
    ) -> ReasonedPrediction[PredictedOptionList]:
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            The options are: {question.options}

            Background:
            {question.background_info}

            {question.resolution_criteria}
            {question.fine_print}

            Your research assistant's structured brief:
            {research}

            Today is {datetime.now().strftime("%Y-%m-%d")}.

            Before answering you write:
            (a) Time left until outcome is known.
            (b) Status quo outcome if nothing changed.
            (c) OUTSIDE VIEW -- base rates, prediction markets, community forecasts.
            (d) INSIDE VIEW -- specific current evidence favoring certain options.
            (e) An unexpected outcome scenario.

            {self._get_conditional_disclaimer_if_necessary(question)}
            Remember: (1) anchor on base rates, (2) weight status quo, (3) leave moderate probability on most options.

            Final probabilities for options {question.options} as:
            Option_A: Probability_A
            Option_B: Probability_B
            ...
            Option_N: Probability_N
            """
        )
        texts = await gather_ensemble_texts(prompt)
        self._record_answers(question, texts)
        parsed: list[PredictedOptionList] = []
        for name, text in texts.items():
            option_list = self._parse_multiple_choice(text, question)
            if option_list is not None:
                parsed.append(option_list)
                logger.info(f"  {name}: parsed MC forecast")
            else:
                logger.info(f"  {name}: MC parse fail")

        if not parsed:
            combined = "\n\n".join(
                f"### {name}\n{text}" for name, text in texts.items() if text.strip()
            )
            option_list = await self._structure_multiple_choice(combined, question)
        elif len(parsed) == 1:
            option_list = parsed[0]
        else:
            option_list = self._average_option_lists(parsed, question.options)

        reasoning = self._format_text_ensemble(texts)
        logger.info(f"Forecasted {question.page_url}: {option_list}")
        return ReasonedPrediction(prediction_value=option_list, reasoning=reasoning)

    def _parse_multiple_choice(
        self, text: str, question: MultipleChoiceQuestion
    ) -> PredictedOptionList | None:
        if not text.strip():
            return None
        if PredictionExtractor is not None:
            try:
                return PredictionExtractor.extract_option_list_with_percentage_afterwards(
                    text, question.options
                )
            except Exception:
                pass
        probs: dict[str, float] = {}
        for option in question.options:
            # The final answer block comes last, so take the last mention of each option.
            found = re.findall(
                re.escape(option) + r"[:\s]+(\d+\.?\d*)\s*%",
                text,
                flags=re.IGNORECASE,
            )
            if found:
                probs[option] = max(0.01, min(0.99, float(found[-1]) / 100))
        if len(probs) != len(question.options):
            return None
        return self._option_dict_to_list(probs, question.options)

    async def _structure_multiple_choice(
        self, text: str, question: MultipleChoiceQuestion
    ) -> PredictedOptionList:
        parsing_instructions = clean_indents(
            f"""
            Make sure all option names are one of: {question.options}
            Remove any "Option" prefix not part of the actual option names.
            Do not skip 0% options -- include them with 0% probability.
            """
        )
        return await structure_output(
            text_to_structure=text or "No ensemble output.",
            output_type=PredictedOptionList,
            model=self.get_llm("parser", "llm"),
            num_validation_samples=self._structure_output_validation_samples,
            additional_instructions=parsing_instructions,
        )

    def _option_dict_to_list(
        self, probs: dict[str, float], options: list[str]
    ) -> PredictedOptionList:
        total = sum(probs[o] for o in options)
        normalized = {o: probs[o] / total for o in options} if total else probs
        if PredictedOption is not None:
            return PredictedOptionList(
                predicted_options=[
                    PredictedOption(option_name=o, probability=normalized[o])
                    for o in options
                ]
            )
        return PredictedOptionList(
            predicted_options=[
                {"option_name": o, "probability": normalized[o]} for o in options
            ]
        )

    def _average_option_lists(
        self, parsed: list[PredictedOptionList], options: list[str]
    ) -> PredictedOptionList:
        averages: dict[str, float] = {}
        for option in options:
            values = []
            for option_list in parsed:
                for item in option_list.predicted_options:
                    name = getattr(item, "option_name", None) or item.get("option_name")
                    prob = getattr(item, "probability", None)
                    if prob is None and isinstance(item, dict):
                        prob = item.get("probability")
                    if name == option and prob is not None:
                        values.append(float(prob))
            if values:
                averages[option] = sum(values) / len(values)
        if len(averages) != len(options):
            raise ValueError("Could not average option lists; missing options")
        return self._option_dict_to_list(averages, options)

    async def _run_forecast_on_numeric(
        self, question: NumericQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        prompt = self._numeric_prompt(question, research)
        texts = await gather_ensemble_texts(prompt)
        self._record_answers(question, texts)
        maps = [parsed for parsed in (parse_numeric_percentiles(t) for t in texts.values()) if parsed]
        averaged = average_percentile_maps(maps)
        if averaged:
            percentile_list = [
                Percentile(percentile=p, value=v) for p, v in sorted(averaged.items())
            ]
        else:
            best = max(texts.values(), key=count_percentile_lines, default="")
            percentile_list = await self._structure_numeric(best, question)
        prediction = NumericDistribution.from_question(percentile_list, question)
        reasoning = self._format_text_ensemble(texts)
        logger.info(f"Forecasted {question.page_url}: {prediction.declared_percentiles}")
        return ReasonedPrediction(prediction_value=prediction, reasoning=reasoning)

    def _numeric_prompt(self, question: NumericQuestion, research: str) -> str:
        upper_msg, lower_msg = self._create_upper_and_lower_bound_messages(question)
        return clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            Background: {question.background_info}
            {question.resolution_criteria}
            {question.fine_print}
            Units: {question.unit_of_measure if question.unit_of_measure else "Not stated (infer)"}

            Research brief:
            {research}

            Today is {datetime.now().strftime("%Y-%m-%d")}.
            {lower_msg}
            {upper_msg}

            Formatting: Use correct units. No scientific notation. Percentile 10 < 20 < 40 < 60 < 80 < 90.

            Before answering:
            (a) Time left.
            (b) OUTSIDE VIEW -- historical base rates.
            (c) INSIDE VIEW -- current specific evidence.
            (d) Expert/market expectations.
            (e) Low outcome scenario.
            (f) High outcome scenario.

            {self._get_conditional_disclaimer_if_necessary(question)}
            Set wide 90/10 confidence intervals for unknown unknowns.

            Final answer:
            "
            Percentile 10: XX
            Percentile 20: XX
            Percentile 40: XX
            Percentile 60: XX
            Percentile 80: XX
            Percentile 90: XX
            "
            """
        )

    async def _structure_numeric(
        self, text: str, question: NumericQuestion
    ) -> list[Percentile]:
        parsing_instructions = clean_indents(
            f"""
            Parsing a numeric forecast for: "{question.question_text}".
            Units: {question.unit_of_measure}. Example range: {question.lower_bound} to {question.upper_bound}.
            Parse values in correct units. Convert scientific notation to regular numbers.
            If percentiles not explicitly given, indicate that.
            """
        )
        return await structure_output(
            text or "No ensemble output.",
            list[Percentile],
            model=self.get_llm("parser", "llm"),
            additional_instructions=parsing_instructions,
            num_validation_samples=self._structure_output_validation_samples,
        )

    async def _run_forecast_on_date(
        self, question: DateQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        prompt = self._date_prompt(question, research)
        texts = await gather_ensemble_texts(prompt)
        self._record_answers(question, texts)
        maps = [parsed for parsed in (parse_date_percentiles(t) for t in texts.values()) if parsed]
        if maps:
            keys: set[float] = set()
            for item in maps:
                keys.update(item.keys())
            percentile_list = []
            for key in sorted(keys):
                values = [item[key] for item in maps if key in item]
                avg_ts = sum(v.timestamp() for v in values) / len(values)
                percentile_list.append(Percentile(percentile=key, value=avg_ts))
            avg_values = [pct.value for pct in percentile_list]
            if any(a >= b for a, b in zip(avg_values, avg_values[1:])):
                maps = []  # averaging broke the ordering; use the LLM parser instead
        if not maps:
            best = max(texts.values(), key=count_percentile_lines, default="")
            date_percentiles = await self._structure_dates(best, question)
            percentile_list = [
                Percentile(percentile=p.percentile, value=p.value.timestamp())
                for p in date_percentiles
            ]
        prediction = NumericDistribution.from_question(percentile_list, question)
        reasoning = self._format_text_ensemble(texts)
        logger.info(f"Forecasted {question.page_url}: {prediction.declared_percentiles}")
        return ReasonedPrediction(prediction_value=prediction, reasoning=reasoning)

    def _date_prompt(self, question: DateQuestion, research: str) -> str:
        upper_msg, lower_msg = self._create_upper_and_lower_bound_messages(question)
        return clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Question: {question.question_text}
            Background: {question.background_info}
            {question.resolution_criteria}
            {question.fine_print}

            Research brief:
            {research}

            Today is {datetime.now().strftime("%Y-%m-%d")}.
            {lower_msg}
            {upper_msg}

            Format: YYYY-MM-DD. Chronological order (earliest first).

            Before answering:
            (a) Time left. (b) OUTSIDE VIEW. (c) INSIDE VIEW.
            (d) Expert expectations. (e) Early scenario. (f) Late scenario.

            {self._get_conditional_disclaimer_if_necessary(question)}
            Set wide confidence intervals.

            Final answer:
            "
            Percentile 10: YYYY-MM-DD
            Percentile 20: YYYY-MM-DD
            Percentile 40: YYYY-MM-DD
            Percentile 60: YYYY-MM-DD
            Percentile 80: YYYY-MM-DD
            Percentile 90: YYYY-MM-DD
            "
            """
        )

    async def _structure_dates(
        self, text: str, question: DateQuestion
    ) -> list[DatePercentile]:
        parsing_instructions = clean_indents(
            f"""
            Parsing a date forecast for: "{question.question_text}".
            Range: {question.lower_bound} to {question.upper_bound}.
            Format dates as valid datetime strings. Assume midnight UTC if no hour given.
            If percentiles not explicitly given, indicate that.
            """
        )
        return await structure_output(
            text or "No ensemble output.",
            list[DatePercentile],
            model=self.get_llm("parser", "llm"),
            additional_instructions=parsing_instructions,
            num_validation_samples=self._structure_output_validation_samples,
        )

    def _create_upper_and_lower_bound_messages(
        self, question: NumericQuestion | DateQuestion
    ) -> tuple[str, str]:
        if isinstance(question, NumericQuestion):
            upper = (
                question.nominal_upper_bound
                if question.nominal_upper_bound is not None
                else question.upper_bound
            )
            lower = (
                question.nominal_lower_bound
                if question.nominal_lower_bound is not None
                else question.lower_bound
            )
            unit = question.unit_of_measure
        elif isinstance(question, DateQuestion):
            upper = question.upper_bound.date().isoformat()
            lower = question.lower_bound.date().isoformat()
            unit = ""
        else:
            raise ValueError()
        upper_msg = (
            f"The question creator thinks the number is likely not higher than {upper} {unit}."
            if question.open_upper_bound
            else f"The outcome can not be higher than {upper} {unit}."
        )
        lower_msg = (
            f"The question creator thinks the number is likely not lower than {lower} {unit}."
            if question.open_lower_bound
            else f"The outcome can not be lower than {lower} {unit}."
        )
        return upper_msg, lower_msg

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

    @staticmethod
    def _record_answers(question: MetaculusQuestion, texts: dict[str, str]) -> None:
        answered = sum(1 for text in texts.values() if text.strip())
        run_health.record_models(question.page_url, answered, len(ENSEMBLE_MODELS))

    @staticmethod
    def _format_text_ensemble(texts: dict[str, str]) -> str:
        lines = ["## Multi-Model Ensemble Results\n"]
        for name in ENSEMBLE_MODELS:
            excerpt = (texts.get(name) or "").strip()
            status = "responded" if excerpt else "failed"
            lines.append(f"- **{name}**: {status}")
            if excerpt:
                lines.append(f"  _{excerpt[:500]}_\n")
        return "\n".join(lines)
