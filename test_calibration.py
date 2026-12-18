import asyncio
import json
import os
import tempfile
import unittest
from unittest.mock import patch

import main
import postmortem
import run_health
from ensemble import (
    average_percentile_maps,
    parse_numeric_percentiles,
    parse_probability,
    run_forecast_ensemble,
)
from forecasting_tools import BinaryQuestion
from research import extract_community_float, run_research
from llm_calls import EXTREMIZATION_ALPHA
from postmortem import choose_adaptive_alpha, log_prediction, replay_prediction


class ParseProbabilityTests(unittest.TestCase):
    def test_prefers_revised_probability(self):
        text = "Probability: 40%\nRevised Probability: 28%"
        self.assertAlmostEqual(parse_probability(text), 0.28)

    def test_truncated_output_is_a_parse_failure(self):
        # Cut off before the final line: must not fall back to a percentage in the reasoning.
        text = "A. Base rate ~30%. B. Polling swing 12%. C. I estimate 55-70%. D. Community"
        self.assertIsNone(parse_probability(text))

    def test_decimal_answer(self):
        self.assertAlmostEqual(parse_probability("Base rate ~20%.\nProbability: 0.35"), 0.35)

    def test_markdown_bold_forms(self):
        self.assertAlmostEqual(parse_probability("**Probability:** 35%"), 0.35)
        text = "Probability: **35%**\n(I'd go up to 45% if X happens)"
        self.assertAlmostEqual(parse_probability(text), 0.35)

    def test_probability_range_heading_is_ignored(self):
        text = "**C. Probability Range**\nI estimate 30-50%.\n**E. Final Probability**\nProbability: 41%"
        self.assertAlmostEqual(parse_probability(text), 0.41)


class NumericParseTests(unittest.TestCase):
    def test_magnitude_words_defer_to_llm_parser(self):
        text = "Percentile 10: 1.2 million\nPercentile 50: 1.5 million\nPercentile 90: 2 million"
        self.assertIsNone(parse_numeric_percentiles(text))

    def test_currency_and_commas(self):
        text = "Percentile 10: $1,200\nPercentile 50: $1,500\nPercentile 90: $2,000"
        self.assertEqual(parse_numeric_percentiles(text), {0.1: 1200.0, 0.5: 1500.0, 0.9: 2000.0})

    def test_non_increasing_values_rejected(self):
        text = "Percentile 10: 50\nPercentile 50: 40\nPercentile 90: 60"
        self.assertIsNone(parse_numeric_percentiles(text))

    def test_average_that_breaks_ordering_is_rejected(self):
        maps = [{0.1: 10.0, 0.5: 20.0, 0.9: 30.0}, {0.1: 10.0, 0.4: 50.0, 0.9: 60.0}]
        self.assertIsNone(average_percentile_maps(maps))


class CommunityPredictionTests(unittest.TestCase):
    def test_reads_forecasting_tools_field(self):
        q = BinaryQuestion(question_text="x", community_prediction_at_access_time=0.3)
        self.assertAlmostEqual(extract_community_float(q), 0.3)

    def test_hidden_community_is_none(self):
        self.assertIsNone(extract_community_float(BinaryQuestion(question_text="x")))


class AdaptiveAlphaTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False)
        self.tmp.close()
        os.environ["DANDAN_POSTMORTEM_PATH"] = self.tmp.name
        postmortem._alpha_cache = None

    def tearDown(self):
        os.environ.pop("DANDAN_POSTMORTEM_PATH", None)
        postmortem._alpha_cache = None
        if os.path.exists(self.tmp.name):
            os.remove(self.tmp.name)

    def _write_yes_records(self, n: int, model_probs: dict) -> None:
        records = []
        for i in range(n):
            records.append(
                {
                    "question_url": f"https://www.metaculus.com/questions/{1000 + i}",
                    "question_text": f"Will event {i} happen?",
                    "question_type": "binary",
                    "prediction": 0.6,
                    "community_pred": None,
                    "ensemble_pred": 0.6,
                    "alpha": 1.2,
                    "community_weight": 0.4,
                    "model_probs": model_probs,
                    "resolution": 1.0,
                    "brier_score": (0.6 - 1.0) ** 2,
                }
            )
        with open(self.tmp.name, "w") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")

    def test_default_alpha_until_enough_resolutions(self):
        self._write_yes_records(3, {"A": 0.6, "B": 0.6, "C": 0.6})
        alpha, info = choose_adaptive_alpha(force=True)
        self.assertEqual(alpha, EXTREMIZATION_ALPHA)
        self.assertIn("default", info["source"])

    def test_underconfident_yes_forecasts_raise_alpha(self):
        # Models ~60% on questions that all resolved Yes → higher α is better.
        self._write_yes_records(8, {"A": 0.58, "B": 0.60, "C": 0.62})
        alpha, info = choose_adaptive_alpha(force=True)
        self.assertEqual(info["source"], "adaptive")
        self.assertGreater(alpha, EXTREMIZATION_ALPHA)
        self.assertLess(info["best_brier"], info["default_brier"])

    def test_log_prediction_upserts_unresolved_same_url(self):
        log_prediction(
            "https://www.metaculus.com/questions/1",
            "Q",
            0.2,
            None,
            0.2,
            metadata={"model_probs": {"A": 0.2}},
            alpha=1.2,
            community_weight=0.4,
        )
        log_prediction(
            "https://www.metaculus.com/questions/1",
            "Q",
            0.4,
            None,
            0.4,
            metadata={"model_probs": {"A": 0.4}},
            alpha=1.3,
            community_weight=0.4,
        )
        records = postmortem._load_all()
        self.assertEqual(len(records), 1)
        self.assertAlmostEqual(records[0]["prediction"], 0.4)

    def test_replay_uses_stored_model_probs(self):
        rec = {
            "model_probs": {"A": 0.2, "B": 0.2, "C": 0.2},
            "community_pred": None,
            "community_weight": 0.4,
        }
        replayed = replay_prediction(rec, 1.5)
        self.assertIsNotNone(replayed)
        self.assertLess(replayed, 0.2)


class DebateRoundTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False)
        self.tmp.close()
        os.environ["DANDAN_POSTMORTEM_PATH"] = self.tmp.name
        postmortem._alpha_cache = None

    def tearDown(self):
        os.environ.pop("DANDAN_POSTMORTEM_PATH", None)
        postmortem._alpha_cache = None
        if os.path.exists(self.tmp.name):
            os.remove(self.tmp.name)

    async def _fake_call(self, model_id, prompt, **kwargs):
        if "Debate Task" in prompt:
            return "The gap is base rates.\nRevised Probability: 22%"
        return "Probability: 18%"

    def test_phase2_runs_and_uses_revised_probability(self):
        with patch("ensemble.call_model", side_effect=self._fake_call):
            result = asyncio.run(
                run_forecast_ensemble("base prompt", "Will X happen?", None)
            )
        self.assertTrue(result.debate_ran)
        self.assertTrue(result.model_probs)
        for name, prob in result.model_probs.items():
            self.assertAlmostEqual(prob, 0.22, msg=name)
        self.assertIn("Phase 2", result.reasoning)


class RunHealthTests(unittest.TestCase):
    """The live run that published a forecast with no research and 2/3 models must be flagged."""

    def setUp(self):
        run_health.reset()
        self.tmp = tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False)
        self.tmp.close()
        os.environ["DANDAN_POSTMORTEM_PATH"] = self.tmp.name
        os.environ.setdefault("OPENROUTER_API_KEY", "test-key")
        postmortem._alpha_cache = None

    def tearDown(self):
        run_health.reset()
        os.environ.pop("DANDAN_POSTMORTEM_PATH", None)
        postmortem._alpha_cache = None
        os.remove(self.tmp.name)

    def _question(self):
        return BinaryQuestion(
            question_text="Will X happen?",
            page_url="https://www.metaculus.com/questions/1/x/",
        )

    def test_empty_research_is_a_problem(self):
        class TimesOut:
            async def invoke(self, prompt):
                raise TimeoutError("researcher timed out")

        with patch("research.fetch_gdelt_articles", return_value=""):
            brief = asyncio.run(run_research(self._question(), researcher_llm=TimesOut()))
        self.assertEqual(brief, "(No research retrieved.)")
        self.assertTrue(any("research brief is empty" in p for p in run_health.problems()))

    def test_one_model_answering_is_a_problem(self):
        async def only_one(model_id, prompt, **kwargs):
            return "Probability: 10%" if "gpt-4o" in model_id else ""

        bot = main._build_bot(publish=False, skip_previous=False)
        with patch("ensemble.call_model", side_effect=only_one):
            asyncio.run(bot._run_forecast_on_binary(self._question(), "brief"))
        self.assertTrue(any("only 1/3 models" in p for p in run_health.problems()))

    def test_healthy_run_has_no_problems(self):
        async def all_answer(model_id, prompt, **kwargs):
            return "Probability: 10%"

        bot = main._build_bot(publish=False, skip_previous=False)
        with patch("ensemble.call_model", side_effect=all_answer):
            asyncio.run(bot._run_forecast_on_binary(self._question(), "brief"))
        self.assertEqual(run_health.problems(), [])


if __name__ == "__main__":
    unittest.main()
