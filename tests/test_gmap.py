import unittest

import numpy as np

import gmap


def binary_map(**overrides):
    m = {
        "nodes": [
            {"id": "support", "kind": "input", "dist": {"type": "probability", "p5": 0.3, "p95": 0.6}},
            {"id": "passes", "kind": "input", "dist": {"type": "bernoulli", "p": 0.7}},
            {"id": "noise", "kind": "input", "dist": {"type": "normal", "p5": -1, "p95": 1}},
            {"id": "p_yes", "kind": "formula", "formula": "support * passes"},
        ],
        "output": "p_yes",
    }
    m.update(overrides)
    return m


class DistributionTests(unittest.TestCase):
    def test_ranges_are_90_percent_intervals(self):
        for spec, lo, hi in [
            ({"type": "normal", "p5": 10, "p95": 20}, 10, 20),
            ({"type": "lognormal", "p5": 10, "p95": 200}, 10, 200),
            ({"type": "probability", "p5": 0.2, "p95": 0.5}, 0.2, 0.5),
            ({"type": "uniform", "low": 0, "high": 1}, 0.05, 0.95),
        ]:
            s = gmap.dist_summary(spec, n=200_000)
            self.assertAlmostEqual(s["p5"], lo, delta=abs(hi - lo) * 0.02, msg=spec)
            self.assertAlmostEqual(s["p95"], hi, delta=abs(hi - lo) * 0.02, msg=spec)

    def test_bernoulli_and_point(self):
        self.assertAlmostEqual(gmap.dist_summary({"type": "bernoulli", "p": 0.3}, n=100_000)["mean"], 0.3, delta=0.01)
        self.assertEqual(gmap.dist_summary({"type": "point", "value": 4})["p50"], 4)

    def test_mixture(self):
        spec = {"type": "mixture", "components": [
            {"weight": 3, "dist": {"type": "point", "value": 0}},
            {"weight": 1, "dist": {"type": "point", "value": 1}},
        ]}
        self.assertAlmostEqual(gmap.dist_summary(spec, n=100_000)["mean"], 0.25, delta=0.01)

    def test_invalid_distributions(self):
        bad = [
            {"type": "lognormal", "p5": 0, "p95": 3},
            {"type": "probability", "p5": 0.5, "p95": 1.2},
            {"type": "normal", "p5": 5, "p95": 1},
            {"type": "bernoulli", "p": 2},
            {"type": "weird"},
            {"type": "mixture", "components": [{"weight": 1, "dist": {"type": "mixture", "components": []}}]},
        ]
        for spec in bad:
            with self.assertRaises(gmap.MapError, msg=spec):
                gmap.validate_dist(spec)

    def test_round_trip_quantiles(self):
        for kind in ("normal", "lognormal", "probability", "uniform"):
            spec = gmap.dist_from_quantiles(kind, 0.2, 0.6, 0.4)
            s = gmap.dist_summary(spec, n=100_000)
            self.assertAlmostEqual(s["p5"], 0.2, delta=0.01, msg=kind)
            self.assertAlmostEqual(s["p95"], 0.6, delta=0.01, msg=kind)


class SimulationTests(unittest.TestCase):
    def test_binary_matches_expectation(self):
        r = gmap.simulate(binary_map(), "binary")
        expected = 0.7 * r.samples["support"].mean()
        self.assertAlmostEqual(gmap.binary_probability(r), expected, delta=0.01)

    def test_same_seed_same_answer(self):
        a = gmap.simulate(binary_map(), "binary")
        b = gmap.simulate(binary_map(), "binary")
        self.assertEqual(gmap.binary_probability(a), gmap.binary_probability(b))

    def test_changing_one_input_keeps_other_draws(self):
        a = gmap.simulate(binary_map(), "binary")
        changed = gmap.with_values(binary_map(), {"support": {"type": "probability", "p5": 0.1, "p95": 0.2}})
        b = gmap.simulate(changed, "binary")
        np.testing.assert_array_equal(a.samples["noise"], b.samples["noise"])
        np.testing.assert_array_equal(a.samples["passes"], b.samples["passes"])

    def test_sensitivity_ranks_the_driver_first(self):
        r = gmap.simulate(binary_map(), "binary")
        ranked = sorted(r.sensitivity, key=r.sensitivity.get, reverse=True)
        self.assertEqual(ranked[0], "passes")
        self.assertLess(r.sensitivity["noise"], 0.01)

    def test_correlation(self):
        m = {
            "nodes": [
                {"id": "a", "kind": "input", "dist": {"type": "normal", "p5": 0, "p95": 1}},
                {"id": "b", "kind": "input", "dist": {"type": "normal", "p5": 0, "p95": 1}},
                {"id": "s", "kind": "formula", "formula": "a + b"},
            ],
            "correlations": [{"a": "a", "b": "b", "rho": 0.7}],
            "output": "s",
        }
        r = gmap.simulate(m, "numeric")
        self.assertAlmostEqual(np.corrcoef(r.samples["a"], r.samples["b"])[0, 1], 0.7, delta=0.03)

    def test_inconsistent_correlations_still_run(self):
        m = {
            "nodes": [{"id": x, "kind": "input", "dist": {"type": "normal", "p5": 0, "p95": 1}} for x in "abc"]
            + [{"id": "s", "kind": "formula", "formula": "a + b + c"}],
            "correlations": [
                {"a": "a", "b": "b", "rho": 0.9}, {"a": "b", "b": "c", "rho": 0.9}, {"a": "a", "b": "c", "rho": -0.9},
            ],
            "output": "s",
        }
        gmap.simulate(m, "numeric")

    def test_formula_features(self):
        m = {
            "nodes": [
                {"id": "x", "kind": "input", "dist": {"type": "point", "value": 4}},
                {"id": "y", "kind": "formula", "formula": "where(x > 3, sqrt(x), 0) + max(1, 2, x) + clip(x, 0, 1) + (1 if x == 4 else 0)"},
            ],
            "output": "y",
        }
        r = gmap.simulate(m, "numeric")
        self.assertAlmostEqual(float(r.samples["y"][0]), 2 + 4 + 1 + 1)

    def test_rejects_unsafe_or_broken_maps(self):
        cases = [
            binary_map(output="missing"),
            {**binary_map(), "nodes": binary_map()["nodes"][:3] + [{"id": "p_yes", "kind": "formula", "formula": "__import__('os')"}]},
            {**binary_map(), "nodes": binary_map()["nodes"][:3] + [{"id": "p_yes", "kind": "formula", "formula": "support.real"}]},
            {**binary_map(), "nodes": binary_map()["nodes"][:3] + [{"id": "p_yes", "kind": "formula", "formula": "unknown + 1"}]},
            {"nodes": [{"id": "a", "kind": "formula", "formula": "b"}, {"id": "b", "kind": "formula", "formula": "a"}], "output": "a"},
            {"nodes": [{"id": "Bad Id", "kind": "input", "dist": {"type": "point", "value": 1}}], "output": "Bad Id"},
            {"nodes": [{"id": "x", "kind": "input", "dist": {"type": "normal", "p5": 0, "p95": 5}}], "output": "x"},  # binary out of [0,1]
            {"nodes": [{"id": "x", "kind": "input", "dist": {"type": "normal", "p5": -1, "p95": 1}},
                       {"id": "y", "kind": "formula", "formula": "log(x)"}], "output": "y"},  # mostly NaN
        ]
        for m in cases:
            with self.assertRaises(gmap.MapError, msg=str(m)[:120]):
                gmap.simulate(m, "binary")

    def test_multiple_choice(self):
        m = {
            "nodes": [
                {"id": "pa", "kind": "input", "dist": {"type": "probability", "p5": 0.4, "p95": 0.6}},
                {"id": "pb", "kind": "input", "dist": {"type": "probability", "p5": 0.2, "p95": 0.3}},
                {"id": "pc", "kind": "formula", "formula": "max(0.01, 1 - pa - pb)"},
            ],
            "outputs": {"A": "pa", "B": "pb", "C": "pc"},
        }
        r = gmap.simulate(m, "multiple_choice", ["A", "B", "C"])
        probs = gmap.option_probabilities(r, ["A", "B", "C"])
        self.assertAlmostEqual(sum(probs.values()), 1.0)
        self.assertGreater(probs["A"], probs["B"])
        with self.assertRaises(gmap.MapError):
            gmap.simulate(m, "multiple_choice", ["A", "B", "C", "D"])

    def test_percentiles_increase_and_respect_closed_bounds(self):
        values = np.concatenate([np.full(5000, 50.0), np.linspace(50, 400, 5000)])
        pcts = gmap.output_percentiles(values, 50, 300, open_lower=False, open_upper=False)
        vals = [v for _, v in pcts]
        self.assertTrue(all(b > a for a, b in zip(vals, vals[1:])))
        self.assertGreaterEqual(vals[0], 50)
        self.assertLessEqual(vals[-1], 300)


class ReferenceClassTest(unittest.TestCase):
    def _cases_map(self):
        return {
            "nodes": [
                {"id": "a", "kind": "input", "role": "data", "dist": {"type": "point", "value": 6.5}},
                {"id": "b", "kind": "input", "role": "data", "dist": {"type": "point", "value": 21}},
                {"id": "c", "kind": "input", "role": "data", "dist": {"type": "point", "value": 34}},
                {"id": "picked", "kind": "formula", "formula": "pick(a, b, c)"},
                {"id": "avg", "kind": "formula", "formula": "mean(a, b, c)"},
            ],
            "output": "picked",
        }

    def test_pick_keeps_the_spread_that_mean_hides(self):
        sim = gmap.simulate(self._cases_map(), "numeric")
        picked, avg = sim.samples["picked"], sim.samples["avg"]
        self.assertEqual(set(np.unique(picked)), {6.5, 21.0, 34.0})
        for v in (6.5, 21.0, 34.0):  # each case drawn about a third of the time
            self.assertAlmostEqual(float(np.mean(picked == v)), 1 / 3, delta=0.02)
        self.assertTrue(np.allclose(avg, (6.5 + 21 + 34) / 3))

    def test_pick_is_reproducible(self):
        a = gmap.simulate(self._cases_map(), "numeric").samples["picked"]
        b = gmap.simulate(self._cases_map(), "numeric").samples["picked"]
        self.assertTrue(np.array_equal(a, b))

    def test_bad_role_and_routes_are_rejected(self):
        m = self._cases_map()
        m["nodes"][0]["role"] = "guess"
        with self.assertRaises(gmap.MapError):
            gmap.validate_map(m, "numeric")
        m = self._cases_map()
        m["routes"] = ["picked", "nope"]
        with self.assertRaises(gmap.MapError):
            gmap.validate_map(m, "numeric")

    def test_sanity_warnings(self):
        m = {
            "nodes": [
                {"id": "civs", "label": "Civilisations", "kind": "input", "unit": "count",
                 "dist": {"type": "normal", "p5": -50, "p95": 400}},
                {"id": "p_a", "label": "P(A)", "kind": "input", "dist": {"type": "probability", "p5": 0.1, "p95": 0.2}},
                {"id": "p_b", "label": "P(B)", "kind": "input", "dist": {"type": "probability", "p5": 0.6, "p95": 0.7}},
                {"id": "p_yes", "label": "P(yes)", "kind": "formula", "formula": "(p_a + p_b) / 2"},
            ],
            "routes": ["p_a", "p_b"],
            "output": "p_yes",
        }
        sim = gmap.simulate(m, "binary")
        warnings = " ".join(gmap.sanity_warnings(m, sim, "binary"))
        self.assertIn("goes negative", warnings)
        self.assertIn("routes disagree", warnings)
        self.assertEqual(gmap.judgment_nodes(m)[0]["id"], "civs")

    def test_routes_built_from_the_same_evidence_are_flagged(self):
        m = {
            "nodes": [
                {"id": "rate", "kind": "input", "dist": {"type": "lognormal", "p5": 0.02, "p95": 0.06},
                 "past_cases": ["Andrew 1992", "Michael 2018"]},
                {"id": "adj", "kind": "input", "dist": {"type": "lognormal", "p5": 0.8, "p95": 1.2}},
                {"id": "p_a", "label": "P(A)", "kind": "formula", "formula": "1 - exp(-rate)"},
                {"id": "p_b", "label": "P(B)", "kind": "formula", "formula": "1 - exp(-rate * adj)"},
                {"id": "p_yes", "label": "P(yes)", "kind": "formula", "formula": "(p_a + p_b) / 2"},
            ],
            "routes": ["p_a", "p_b"],
            "output": "p_yes",
        }
        self.assertEqual(gmap.shared_route_evidence(m)[0], ["rate"])
        sim = gmap.simulate(m, "binary")
        self.assertIn("same evidence counted twice", " ".join(gmap.sanity_warnings(m, sim, "binary")))

    def test_chance_turns_a_probability_into_events(self):
        m = {"nodes": [
            {"id": "p", "kind": "input", "dist": {"type": "probability", "p5": 0.2, "p95": 0.4}},
            {"id": "days", "kind": "formula", "formula": "where(chance(p), 30, 200)"},
            {"id": "fixed", "kind": "formula", "formula": "chance(0.25)"}],
            "output": "days"}
        sim = gmap.simulate(m, "date")
        self.assertEqual(set(np.unique(sim.samples["days"])), {30.0, 200.0})
        self.assertAlmostEqual(float(np.mean(sim.samples["days"] == 30)), float(sim.samples["p"].mean()), delta=0.02)
        self.assertAlmostEqual(float(sim.samples["fixed"].mean()), 0.25, delta=0.02)

    def test_routes_resting_on_one_shared_case_are_flagged(self):
        m = {"nodes": [
            {"id": "base", "kind": "input", "dist": {"type": "probability", "p5": 0.01, "p95": 0.06},
             "past_cases": ["Ukraine martial law (current period)"]},
            {"id": "chain", "kind": "input", "dist": {"type": "probability", "p5": 0.02, "p95": 0.08},
             "past_cases": ["Ukraine martial law (current period)", "Ukraine martial law 2018"]},
            {"id": "p_yes", "label": "P(yes)", "kind": "formula", "formula": "(base + chain) / 2"}],
            "routes": ["base", "chain"], "output": "p_yes"}
        self.assertEqual(gmap.shared_route_evidence(m)[1], ["ukraine martial law (current period)"])

    def test_signed_changes_and_route_gaps_are_not_flagged(self):
        m = {"nodes": [
            {"id": "growth", "kind": "input", "unit": "change", "dist": {"type": "normal", "p5": -0.04, "p95": 0.1}},
            {"id": "a", "kind": "input", "unit": "usd", "dist": {"type": "normal", "p5": 90, "p95": 110}},
            {"id": "b", "kind": "formula", "unit": "usd", "formula": "a * (1 + growth)"},
            {"id": "gap", "kind": "formula", "unit": "usd", "formula": "b - a"}],
            "output": "b"}
        sim = gmap.simulate(m, "numeric")
        self.assertEqual(gmap.sanity_warnings(m, sim, "numeric"), [])

    def test_worked_example_is_a_valid_map(self):
        import examples
        sim = gmap.simulate(examples.EXAMPLE_MAP, "binary")
        self.assertEqual(gmap.sanity_warnings(examples.EXAMPLE_MAP, sim, "binary"), [])
        self.assertTrue(0.02 < gmap.binary_probability(sim) < 0.1)
        self.assertLessEqual(len(gmap.judgment_nodes(examples.EXAMPLE_MAP)), 12)


if __name__ == "__main__":
    unittest.main()
