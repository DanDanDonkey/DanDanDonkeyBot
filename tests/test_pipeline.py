"""End-to-end run of the bot with scripted model replies (no network).

The fake models disagree on one influential assumption so the debate round runs, the
calibration check raises a base-rate flag so the revision runs, and the first draft
of each map is broken so the repair loop runs.
"""
import asyncio
import json
import os
import re
import shutil
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from unittest import mock

from forecasting_tools import BinaryQuestion, DateQuestion, MultipleChoiceQuestion, NumericQuestion

import bot
import cases
import gmap
import llm_calls
import mapping
import postmortem
import research
import run_health

MAPS = {
    "binary": {
        "title": "bill passes",
        "nodes": [
            {"id": "support", "label": "P(enough support)", "kind": "input",
             "dist": {"type": "probability", "p5": 0.3, "p95": 0.6},
             "assumption": "a", "evidence": "[S1]", "past_cases": ["Bill 2019"]},
            {"id": "p_floor_given_support", "label": "P(floor vote | support)", "kind": "input",
             "dist": {"type": "probability", "p5": 0.6, "p95": 0.9}, "assumption": "b", "evidence": "[S2]", "past_cases": []},
            {"id": "p_yes", "label": "P(passes)", "kind": "formula", "formula": "support * p_floor_given_support"},
        ],
        "output": "p_yes",
    },
    "numeric": {
        "nodes": [
            {"id": "current", "label": "Current level", "kind": "input", "dist": {"type": "normal", "p5": 100, "p95": 120}},
            {"id": "growth", "label": "Growth factor", "kind": "input", "dist": {"type": "lognormal", "p5": 1.0, "p95": 1.3}},
            {"id": "value", "label": "Value at resolution", "kind": "formula", "formula": "current * growth"},
        ],
        "output": "value",
    },
    "multiple_choice": {
        "nodes": [
            {"id": "pa", "label": "P(A)", "kind": "input", "dist": {"type": "probability", "p5": 0.3, "p95": 0.6}},
            {"id": "pb", "label": "P(B)", "kind": "input", "dist": {"type": "probability", "p5": 0.1, "p95": 0.3}},
            {"id": "pc", "label": "P(C)", "kind": "formula", "formula": "max(0.01, 1 - pa - pb)"},
        ],
        "outputs": {"A": "pa", "B": "pb", "C": "pc"},
    },
    "date": {
        "nodes": [
            {"id": "delay", "label": "Days until announcement", "kind": "input", "dist": {"type": "lognormal", "p5": 30, "p95": 300}},
            {"id": "days", "label": "Days after today", "kind": "formula", "formula": "delay"},
        ],
        "output": "days",
    },
}

# Per model: values for the first input node. Far apart, so the debate is triggered.
SPREAD = {
    "binary": {"Claude Sonnet 5.5": (0.2, 0.35), "GPT-6.2 Sol": (0.55, 0.75)},
    "numeric": {"Claude Sonnet 5.5": (80, 95), "GPT-6.2 Sol": (130, 150)},
    "multiple_choice": {"Claude Sonnet 5.5": (0.2, 0.3), "GPT-6.2 Sol": (0.6, 0.7)},
    "date": {"Claude Sonnet 5.5": (10, 40), "GPT-6.2 Sol": (200, 500)},
}


def _qtype(shared: str) -> str:
    m = re.search(r"Type: (binary|numeric|multiple choice|date)", shared)
    return {"multiple choice": "multiple_choice"}.get(m.group(1), m.group(1)) if m else "binary"


def _dist_like(base: dict, lo: float, hi: float) -> dict:
    return gmap.dist_from_quantiles(base["type"], lo, hi, (lo + hi) / 2)


def _drilled_binary() -> dict:
    """The binary map with its second judgment broken into a data node and a judgment."""
    m = json.loads(json.dumps(MAPS["binary"]))
    m["nodes"] = [n for n in m["nodes"] if n["id"] != "p_floor_given_support"] + [
        {"id": "floor_rate", "label": "Share of similar bills given a floor vote", "kind": "input",
         "role": "data", "dist": {"type": "point", "value": 0.8}, "unit": "probability",
         "section": "Past cases", "source": "Bill 2019"},
        {"id": "floor_adj", "label": "This bill vs similar bills", "kind": "input", "role": "judgment",
         "dist": {"type": "probability", "p5": 0.8, "p95": 0.99}, "unit": "probability",
         "assumption": "c", "evidence": "[S1]", "past_cases": []},
        {"id": "p_floor_given_support", "label": "P(floor vote | support)", "kind": "formula",
         "formula": "floor_rate * floor_adj", "unit": "probability"},
    ]
    return m


class FakeModels:
    def __init__(self):
        self.calls: list[str] = []
        self.tasks: dict[str, str] = {}
        self.models: dict[str, str] = {}

    def reply(self, model: str, task: str, shared: str, step: str) -> str:
        self.calls.append(step)
        self.tasks[step] = task
        self.models[step] = model
        qtype = _qtype(shared)
        base = MAPS[qtype]
        first = gmap.input_nodes(base)[0]
        name = step.split(": ", 1)[-1]
        if step == "research: brief":
            return "### Latest developments\n- Something happened [S1]\n### Sources\n[S1] Example, 2026"
        if step == "cases: classes":
            return '```json\n{"reference_classes": [{"name": "similar bills", "why": "x", "search": "list of bills"}]}\n```'
        if step == "cases: extract":
            return json.dumps({"cases": [{"name": "Bill 2019", "year": "2019", "reference_class": "similar bills",
                                          "outcome": "failed", "value": None, "source": "Wikipedia: Bills"}],
                               "base_rates": [{"reference_class": "similar bills", "rate": "1 of 8", "basis": "list"}]})
        if step == "map: draft":
            broken = json.loads(json.dumps(base))
            broken["nodes"][-1]["formula"] = "not_a_node + 1"
            return "Here is my map:\n```json\n" + json.dumps(broken) + "\n```"
        if step.startswith("map: draft repair"):
            return "```json\n" + json.dumps(base) + "\n```"
        if step.startswith("map: critique"):
            return json.dumps({"issues": [{"kind": "conditional", "nodes": [first["id"]], "problem": "p", "fix": "f"}], "overall": "ok"})
        if step == "map: merge":
            decisions = [{"issue": "conditional", "accepted": False, "why": "already conditional"}]
            if qtype == "binary":  # changes only: one judgment broken into data + judgment
                drilled = [n for n in _drilled_binary()["nodes"] if n["id"] in ("floor_rate", "floor_adj", "p_floor_given_support")]
                return json.dumps({"changes": {"nodes": drilled, "remove": [], "correlations": None, "routes": None, "output": None},
                                   "decisions": decisions, "expanded": [
                    {"node": "p_floor_given_support", "expanded": True, "why": "has a base rate"},
                    {"node": "support", "expanded": False, "why": "already grounded"}]})
            return json.dumps({"map": base, "decisions": decisions, "expanded": []})
        if step.startswith("values: "):
            lo, hi = SPREAD[qtype][name]
            values = {n["id"]: {"dist": n["dist"], "why": "same as map"} for n in gmap.input_nodes(base)}
            values[first["id"]] = {"dist": _dist_like(first["dist"], lo, hi), "why": f"{name} view"}
            return json.dumps({"values": values})
        if step.startswith("debate: "):
            (a_lo, a_hi), (b_lo, b_hi) = SPREAD[qtype].values()
            mid = ((a_lo + b_lo) / 2, (a_hi + b_hi) / 2)
            return json.dumps({"values": {first["id"]: {"dist": _dist_like(first["dist"], *mid), "why": "converged"}},
                               "argument": f"{name} moves to the middle"})
        if step == "calibration: check":
            base_rate = {"binary": {"probability": 0.9}, "numeric": {"p5": 1, "p50": 5, "p95": 9},
                         "multiple_choice": {"A": 0.1, "B": 0.1, "C": 0.8}, "date": {"p5": 1000, "p50": 2000, "p95": 3000}}[qtype]
            return json.dumps({"node_checks": [{"node": first["id"], "verdict": "too_low", "note": "cases say higher"}],
                               "base_rate": base_rate, "base_rate_basis": "8 cases", "structure_issues": []})
        if step == "calibration: revise":
            lo, hi = SPREAD[qtype]["GPT-6.2 Sol"]
            return json.dumps({"values": {first["id"]: {"dist": _dist_like(first["dist"], lo, hi), "why": "moved toward cases"}},
                               "map": None, "changed_nodes": [first["id"]],
                               "responses": [{"flag": "base rate", "action": "changed", "why": "fair point"}]})
        if step == "postmortem":
            return "1. **What happened**: it failed.\n\nLESSON: weight committee base rates more."
        raise AssertionError(f"unexpected step {step}")


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.old_cwd = os.getcwd()
        os.chdir(self.tmp)
        os.environ["DANDAN_POSTMORTEM_PATH"] = os.path.join(self.tmp, "reports", "postmortem.jsonl")
        self.fake = FakeModels()

        async def fake_chat(model, task, *, shared="", step, **kwargs):
            llm_calls.check_budget()
            llm_calls.record_cost(step, 0.01)
            return llm_calls.LlmResult(text=self.fake.reply(model, task, shared, step), model=model, cost=0.01)

        async def fake_asknews(q):
            return "**Article** something"

        async def fake_web(q):
            return "Search results"

        self.patches = [
            mock.patch.object(llm_calls, "chat", fake_chat),
            mock.patch.object(research, "chat", fake_chat),
            mock.patch.object(postmortem, "chat", fake_chat),
            mock.patch.object(research, "fetch_asknews", fake_asknews),
            mock.patch.object(research, "fetch_web", fake_web),
            mock.patch.object(cases, "_fetch_articles", lambda searches: [("Bills", "Bill 2019 failed.")]),
        ]
        for p in self.patches:
            p.start()
        llm_calls.RUN_COSTS.spent = 0.0
        llm_calls.RUN_COSTS.by_step.clear()
        run_health.reset()
        bot.RUN_LOG.clear()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        os.chdir(self.old_cwd)
        shutil.rmtree(self.tmp, ignore_errors=True)
        os.environ.pop("DANDAN_POSTMORTEM_PATH", None)

    def _questions(self):
        now = datetime.now(timezone.utc)
        return [
            BinaryQuestion(question_text="Will the bill pass?", page_url="https://www.metaculus.com/questions/101/",
                           id_of_post=101, id_of_question=1),
            NumericQuestion(question_text="How many?", page_url="https://www.metaculus.com/questions/102/", id_of_post=102,
                            id_of_question=2, upper_bound=300, lower_bound=50, open_upper_bound=True, open_lower_bound=False),
            MultipleChoiceQuestion(question_text="Which one?", options=["A", "B", "C"],
                                   page_url="https://www.metaculus.com/questions/103/", id_of_post=103, id_of_question=3),
            DateQuestion(question_text="When?", page_url="https://www.metaculus.com/questions/104/", id_of_post=104,
                         id_of_question=4, upper_bound=now + timedelta(days=400), lower_bound=now,
                         open_upper_bound=True, open_lower_bound=False),
        ]

    def _bot(self):
        return bot.DanDanDonkeyBot(
            publish_reports_to_metaculus=False,
            folder_to_save_reports_to=None,
            enable_summarize_research=False,
            llms={"default": "openrouter/x", "parser": "openrouter/x", "researcher": "openrouter/x", "summarizer": None},
        )

    def test_all_question_types_end_to_end(self):
        reports = asyncio.run(self._bot().forecast_questions(self._questions(), return_exceptions=True))
        errors = [r for r in reports if isinstance(r, BaseException)]
        self.assertEqual(errors, [], msg=[repr(e) for e in errors])
        self.assertEqual(len(bot.RUN_LOG), 4)

        for row in bot.RUN_LOG:
            self.assertTrue(row["debated"], row)            # the spread triggered a debate
            self.assertGreater(row["flags"], 0, row)         # the base-rate check flagged
            self.assertTrue(os.path.exists(row["map"]), row)
            html = open(row["map"]).read()
            self.assertIn('id="board"', html)
            self.assertNotIn("</script><", html.split('id="data"')[1].split("</script>")[0])

        for step in ("map: draft repair", "map: merge", "debate: GPT-6.2 Sol", "calibration: revise"):
            self.assertIn(step, self.fake.calls)
        # The draft prompt carries the worked example.
        self.assertIn("Worked example", self.fake.tasks["map: draft"])
        self.assertIn("## Drill-down", self.fake.tasks["map: merge"])
        # The first repair goes to the cheap model, asking for changes only.
        self.assertEqual(self.fake.models["map: draft repair"], llm_calls.REPAIR_MODEL)
        self.assertIn('"changes"', self.fake.tasks["map: draft repair"])

        binary = reports[0]
        self.assertGreater(binary.prediction, 0.01)
        self.assertLess(binary.prediction, 0.99)
        self.assertIn("Judgments, most influential first", binary.explanation)
        self.assertIn("Data used", binary.explanation)
        mc = reports[2].prediction
        self.assertAlmostEqual(sum(o.probability for o in mc.predicted_options), 1.0, places=3)

        logged = postmortem._load_all()
        self.assertEqual({r["question_type"] for r in logged}, {"binary", "numeric", "multiple_choice", "date"})
        self.assertTrue(all(r["map_path"] and os.path.exists(r["map_path"]) for r in logged))
        self.assertEqual(run_health.problems(), [])

    def test_debate_moves_contested_node_toward_agreement(self):
        q = self._questions()[0]
        llm_calls.start_question_budget("t")
        fc = asyncio.run(mapping.build_map_forecast(q, "brief"))
        contested = {c["node"] for c in fc.record["contested"]}
        self.assertIn("support", contested)
        after = fc.record["values_after_debate"]
        self.assertTrue(all(v["support"]["why"] == "converged" for v in after.values()))

    def test_drill_down_adds_data_and_only_judgments_get_values(self):
        q = self._questions()[0]
        llm_calls.start_question_budget("t")
        fc = asyncio.run(mapping.build_map_forecast(q, "brief"))
        drill = fc.record["drilldown"]
        self.assertIn("p_floor_given_support", drill["targets"])
        self.assertIn("forecast_after", drill)
        ids = {n["id"] for n in fc.map["nodes"]}
        self.assertTrue({"floor_rate", "floor_adj"} <= ids)
        # The values prompt lists judgment nodes only; the data node keeps its source value.
        judgment_line = [line for line in self.fake.tasks["values: GPT-6.2 Sol"].splitlines() if line.startswith("Judgment nodes:")][0]
        self.assertIn("floor_adj", judgment_line)
        self.assertNotIn("floor_rate", judgment_line)
        floor = next(n for n in fc.map["nodes"] if n["id"] == "floor_rate")
        self.assertEqual(floor["dist"], {"type": "point", "value": 0.8})

    def test_budget_cap_stops_a_question(self):
        q = self._questions()[0]
        with mock.patch.object(llm_calls, "QUESTION_BUDGET_USD", 0.05):
            llm_calls.start_question_budget("t")
            with self.assertRaises(llm_calls.BudgetExceeded):
                asyncio.run(mapping.build_map_forecast(q, "brief"))

    def test_postmortem_scores_and_reviews(self):
        asyncio.run(self._bot().forecast_questions(self._questions(), return_exceptions=True))

        class FakeQuestion:
            def __init__(self, typed):
                self.typed_resolution = typed

        outcomes = {101: False, 102: 140.0, 103: "B", 104: datetime.now(timezone.utc) + timedelta(days=90)}

        class FakeClient:
            def get_question_by_post_id(self, post_id):
                return FakeQuestion(outcomes[post_id])

        self.assertEqual(postmortem.refresh_resolutions(FakeClient()), 4)
        records = {r["question_type"]: r for r in postmortem._load_all()}
        self.assertIn("brier", records["binary"]["score"])
        self.assertIn("p_outcome", records["multiple_choice"]["score"])
        self.assertIn("in_90_range", records["numeric"]["score"])
        self.assertIn("outcome_percentile", records["date"]["score"])

        self.assertEqual(asyncio.run(postmortem.review_resolved()), 4)
        self.assertIn("weight committee base rates more.", postmortem.recent_lessons())
        postmortem.write_track_record()
        self.assertIn("Binary Brier", open(postmortem.TRACK_RECORD_PATH).read())
        # Lessons now reach the next map's shared context.
        spec = mapping.QuestionSpec.from_question(self._questions()[0])
        ctx = mapping.build_shared_context(self._questions()[0], spec, "brief", {"cases": []})
        self.assertIn("Lessons from past postmortems", ctx)


class WebSearchRouteTest(unittest.TestCase):
    def test_no_perplexity_key_uses_native_search_with_citations(self):
        from types import SimpleNamespace

        from openai.types.chat import ChatCompletion
        # A real SDK object: annotations arrive as a typed field, not in model_extra
        # (a dict-shaped fake hid exactly that bug).
        resp = ChatCompletion.model_validate({
            "id": "x", "object": "chat.completion", "created": 0, "model": llm_calls.SEARCH_MODEL,
            "choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant", "content": "Turnout rose [1].",
                "annotations": [{"type": "url_citation", "url_citation": {
                    "url": "https://example.org/a", "title": "A", "start_index": 0, "end_index": 5}}]}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20, "cost": 0.006,
                      "server_tool_use": {"web_search_requests": 2}},
        })
        calls = {}

        async def create(**kwargs):
            calls.update(kwargs)
            return resp

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        q = BinaryQuestion(question_text="Q?", page_url="https://www.metaculus.com/questions/1/", id_of_post=1, id_of_question=1)
        with mock.patch.dict(os.environ, {"PERPLEXITY_API_KEY": ""}), mock.patch.object(research, "_openrouter", lambda: client):
            text = asyncio.run(research.fetch_web(q))
        self.assertEqual(calls["model"], llm_calls.SEARCH_MODEL)
        # native only: OpenRouter's Exa engine is not covered by the Metaculus credits
        self.assertEqual(calls["extra_body"]["plugins"], [{"id": "web", "engine": "native"}])
        self.assertIn("[1] https://example.org/a", text)

    def test_answer_without_citations_counts_as_no_research(self):
        from types import SimpleNamespace
        message = SimpleNamespace(content="From memory: turnout rose.", model_extra={})
        resp = SimpleNamespace(choices=[SimpleNamespace(message=message)], model_extra={},
                               usage=SimpleNamespace(model_extra={"cost": 0.001}, prompt_tokens=10, completion_tokens=10))

        async def create(**kwargs):
            return resp

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        q = BinaryQuestion(question_text="Q?", page_url="https://www.metaculus.com/questions/1/", id_of_post=1, id_of_question=1)
        with mock.patch.dict(os.environ, {"PERPLEXITY_API_KEY": ""}), mock.patch.object(research, "_openrouter", lambda: client):
            self.assertEqual(asyncio.run(research.fetch_web(q)), "")


class ResearchFallbackTest(unittest.TestCase):
    def setUp(self):
        run_health.reset()
        self.q = BinaryQuestion(question_text="Will the Fed cut rates in March 2027?",
                                page_url="https://www.metaculus.com/questions/2/", id_of_post=2, id_of_question=2)

    @staticmethod
    async def _empty(question):
        return ""

    def test_no_research_skips_without_calling_a_model(self):
        async def no_chat(*a, **kw):
            raise AssertionError("a model was called with no research")

        with mock.patch.object(research, "fetch_asknews", self._empty), \
             mock.patch.object(research, "fetch_web", self._empty), \
             mock.patch.object(research, "chat", no_chat):
            with self.assertRaises(research.NoResearch):
                asyncio.run(research.run_research(self.q))
        self.assertTrue(any("no research" in p for p in run_health.problems()))

    def test_web_search_alone_is_enough(self):
        from types import SimpleNamespace

        async def web(question):
            return "facts"

        async def fake_chat(*a, **kw):
            return SimpleNamespace(text="brief")

        with mock.patch.object(research, "fetch_asknews", self._empty), \
             mock.patch.object(research, "fetch_web", web), \
             mock.patch.object(research, "chat", fake_chat):
            self.assertEqual(asyncio.run(research.run_research(self.q)), "brief")
        self.assertFalse(run_health.problems())


class CreditFloorTest(unittest.TestCase):
    def test_cup_stops_before_the_tournament(self):
        import main
        credit = {"limit": 150, "limit_remaining": 20}
        self.assertTrue(main.credit_below_floor(credit, "metaculus_cup"))
        self.assertFalse(main.credit_below_floor(credit, "tournament"))
        self.assertTrue(main.credit_below_floor({"limit_remaining": 3}, "tournament"))
        # a key with no limit, or an unreadable one, never blocks
        self.assertFalse(main.credit_below_floor({"limit": None, "limit_remaining": None}, "tournament"))
        self.assertFalse(main.credit_below_floor(None, "metaculus_cup"))


class LiveLoopTest(unittest.TestCase):
    def test_polls_until_the_deadline_and_stops_at_the_budget(self):
        import main
        clock = {"t": 0.0}
        passes = []

        def fake_pass(danbot, client, modes):
            passes.append(modes)
            return ["report"]

        with mock.patch.object(main, "_forecast_pass", fake_pass), \
             mock.patch.object(main, "save_summary_report", lambda r: None), \
             mock.patch.object(main, "write_track_record", lambda: None), \
             mock.patch.object(main.time, "monotonic", lambda: clock["t"]), \
             mock.patch.object(main.time, "sleep", lambda s: clock.__setitem__("t", clock["t"] + s)):
            out = os.path.join(tempfile.mkdtemp(), "github_output")
            open(out, "w").close()
            with mock.patch.dict(os.environ, {"GITHUB_OUTPUT": out}):
                llm_calls.RUN_COSTS.spent = 0.0
                reports = main._live_loop(None, None, minutes=60, interval=10)
                self.assertEqual(len(passes), 6)  # t = 0, 10, ..., 50 minutes
                self.assertEqual(passes[0], ["tournament", "metaculus_cup"])
                self.assertEqual(len(reports), 6)
                self.assertEqual(open(out).read(), "restart=true\n")  # deadline: start the next run

                open(out, "w").close()
                passes.clear()
                clock["t"] = 0.0
                llm_calls.RUN_COSTS.spent = llm_calls.RUN_COSTS.limit
                main._live_loop(None, None, minutes=60, interval=10)
                self.assertEqual(len(passes), 1)
                self.assertEqual(open(out).read(), "")  # budget spent: no restart
        llm_calls.RUN_COSTS.spent = 0.0

    def test_cup_skipped_below_its_floor_but_tournament_runs(self):
        import main
        from types import SimpleNamespace
        seen = []

        class FakeBot:
            async def forecast_on_tournament(self, tid, return_exceptions=True):
                seen.append(tid)
                return []

        client = SimpleNamespace(CURRENT_AI_COMPETITION_ID=1, CURRENT_MINIBENCH_ID="minibench",
                                 CURRENT_METACULUS_CUP_ID=3)
        with mock.patch.object(main, "log_key_credit", lambda: {"limit": 150, "limit_remaining": 20}):
            main._forecast_pass(FakeBot(), client, ["tournament", "metaculus_cup"])
        self.assertEqual(seen, [1, "minibench"])


class ResolutionCheckTest(unittest.TestCase):
    def test_only_due_questions_are_checked(self):
        now = datetime(2027, 1, 10, tzinfo=timezone.utc)
        due = postmortem._due_for_check
        self.assertFalse(due({"resolves_at": "2027-02-01T00:00:00+00:00"}, now))
        self.assertTrue(due({"resolves_at": "2027-01-01T00:00:00"}, now))  # naive counts as UTC
        self.assertFalse(due({"checked_at": (now - timedelta(hours=2)).isoformat()}, now))
        self.assertTrue(due({"checked_at": (now - timedelta(hours=13)).isoformat()}, now))
        self.assertTrue(due({}, now))


class CostTest(unittest.TestCase):
    def _usage(self, **extra):
        from types import SimpleNamespace
        return SimpleNamespace(model_extra=extra, prompt_tokens=1000, completion_tokens=1000)

    def test_byok_cost_includes_the_provider_bill(self):
        usage = self._usage(cost=0, is_byok=True, cost_details={"upstream_inference_cost": 0.012})
        self.assertAlmostEqual(llm_calls._cost_from_response("anthropic/claude-sonnet-5.5", usage), 0.012)

    def test_plain_cost_and_fallback(self):
        self.assertAlmostEqual(llm_calls._cost_from_response("x", self._usage(cost=0.003)), 0.003)
        # BYOK with no upstream figure: estimate from tokens rather than count it as free
        self.assertGreater(llm_calls._cost_from_response("anthropic/claude-sonnet-5.5", self._usage(cost=0, is_byok=True)), 0)


class JsonExtractionTest(unittest.TestCase):
    def test_extracts_last_fenced_object_and_tolerates_trailing_commas(self):
        text = 'thinking {"a": 1}\n```json\n{"b": [1, 2,],}\n```'
        self.assertEqual(llm_calls.extract_json(text), {"b": [1, 2]})
        self.assertEqual(llm_calls.extract_json('prefix {"x": {"y": 2}} suffix'), {"x": {"y": 2}})
        self.assertIsNone(llm_calls.extract_json("no json here"))


if __name__ == "__main__":
    unittest.main()
