import asyncio
import json
import os
import tempfile
import unittest
from unittest.mock import patch

import postmortem
from ensemble import parse_probability, run_forecast_ensemble
from llm_calls import EXTREMIZATION_ALPHA
from postmortem import choose_adaptive_alpha, log_prediction, replay_prediction


class ParseProbabilityTests(unittest.TestCase):
    def test_prefers_revised_probability(self):
        text = "Probability: 40%\nRevised Probability: 28%"
        self.assertAlmostEqual(parse_probability(text), 0.28)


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


if __name__ == "__main__":
    unittest.main()
