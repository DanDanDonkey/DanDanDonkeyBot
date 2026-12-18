"""Guesstimate-style probability maps: nodes, Monte Carlo simulation and sensitivity.

A map is a small graph. Input nodes hold an assumption as a distribution (a 90% range,
a probability, a yes/no event). Formula nodes combine other nodes. The engine samples
every input, evaluates the formulas in order, and reads the forecast off an output node.

What this adds over Guesstimate:
- correlated inputs (a Gaussian copula), so two assumptions can move together without
  inventing a shared parent node
- mixtures, for "either this regime or that one" assumptions
- sensitivity: how much of the output's spread each input explains, which tells the
  debate which assumptions are worth arguing about
- data nodes (numbers taken from sources or past cases) kept apart from judgment nodes
  (estimates), so only judgments are debated
- pick(...) for reference classes: each sample draws one past case at random, so the
  spread between cases reaches the forecast (Guesstimate's "random pick" trick)
- routes: two branches that estimate the same thing (past cases vs mechanism), compared
- sanity checks: counts or durations that go negative, probabilities outside 0 to 1

The map format the models write is documented in MAP_FORMAT_GUIDE below.
"""
from __future__ import annotations

import ast
import math
import zlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np

N_SAMPLES = 20_000
Z_95 = 1.6448536269514722  # standard normal 95th percentile
MAX_ABS_RHO = 0.95

DIST_TYPES = {"point", "normal", "lognormal", "probability", "bernoulli", "uniform", "mixture"}

MAP_FORMAT_GUIDE = """
## Map format (JSON)

{
  "title": "short name for the map",
  "nodes": [
    {"id": "era_1990_landfalls", "label": "US Cat 5 landfalls, 1990-2025", "kind": "input",
     "role": "data", "dist": {"type": "point", "value": 2}, "unit": "count",
     "section": "Past cases", "group": "1990-2025",
     "source": "where the number comes from: a source like [S2] or a named past case"},
    {"id": "enso_mult", "label": "ENSO effect on 2027 Cat 5 count", "kind": "input",
     "role": "judgment", "dist": {"type": "lognormal", "p5": 0.6, "p95": 1.4}, "unit": "multiplier",
     "section": "Adjustments",
     "assumption": "what you are assuming, in one sentence",
     "evidence": "what supports it, citing sources like [S3]",
     "past_cases": ["names of reference cases from the list that inform this number"]},
    {"id": "p_yes", "label": "P(Yes)", "kind": "formula", "formula": "...", "unit": "probability",
     "section": "Result", "assumption": "why the formula combines its inputs this way"}
  ],
  "correlations": [{"a": "node_id", "b": "node_id", "rho": 0.4, "why": "..."}],
  "routes": ["p_base", "p_chain"],
  "output": "p_yes"
}

Node fields:
- "role" (inputs only): "data" for a number read from a source or a past case (a count,
  a duration, a measured value); "judgment" for an estimate. Data nodes need "source"
  and are not re-estimated by the other forecasters. A number you remember but cannot
  point to in the research brief or the past cases is a judgment, not data. A count you are unsure of can
  still be data with a range. Judgment nodes need "assumption", "evidence" and "past_cases".
- "section": the block of the map the node sits in, like "Past cases", "Route A: past
  cases", "Route B: mechanism", "Adjustments", "Result". "group": a column inside a
  section, such as one past case; nodes with the same group are drawn in one column.
- "unit": probability, count, years, days, per year, multiplier, change, USD, people, ...
  "multiplier" is a factor around 1 that scales something and is never negative;
  "change" is a signed growth rate or difference (-0.03 for a 3% fall), which can be.
  Counts, durations and prices can never be negative: use lognormal for them.
- "routes" (optional): two node ids that estimate the same quantity in different ways,
  usually from past cases and from the mechanism. The engine compares them.

Input distributions ("dist"). Ranges are 90% intervals: p5 and p95.
- {"type": "point", "value": 3}                     a known constant
- {"type": "normal", "p5": 10, "p95": 20}           any real quantity
- {"type": "lognormal", "p5": 10, "p95": 200}       positive quantity, right-skewed (p5 > 0)
- {"type": "probability", "p5": 0.2, "p95": 0.5}    an uncertain probability (0 < p5 <= p95 < 1)
- {"type": "bernoulli", "p": 0.3}                   a yes/no event, sampled as 1 or 0
- {"type": "uniform", "low": 0, "high": 1}          flat between two values
- {"type": "mixture", "components": [{"weight": 0.7, "dist": {...}}, {"weight": 0.3, "dist": {...}}]}

Formulas use node ids, numbers, + - * / ** and these functions:
min, max, exp, log, sqrt, abs, clip(x, lo, hi), where(cond, a, b), floor, ceil, round,
pick(a, b, c, ...), mean(a, b, c, ...) and chance(p).
- pick: each sample takes one of its arguments at random, with equal chance. Use it to
  combine past cases: the new case will behave like one of them, and we don't know which.
- mean: the average of the arguments. It hides the spread between cases, so use it only
  to show the comparison, not to feed the forecast.
- chance(p): 1 with probability p and 0 otherwise, drawn per sample. Use it to turn a
  probability node into an event, for example "where(chance(p_deal), days_if_deal,
  days_if_no_deal)". Do not build this from a uniform input yourself.
Comparisons (>, <, >=, <=, ==) give 1 or 0, "and"/"or"/"not" work on those,
and "a if cond else b" works too.

Dependence between assumptions: if A makes B more likely, either make B a formula of A
(for example "where(a, p_b_given_a, p_b_given_not_a)") or add a correlation between them.
Label conditional nodes clearly, like "P(B | A)".

Node ids: lowercase letters, digits and underscores, starting with a letter.
""".strip()

OUTPUT_RULES = {
    "binary": (
        'Set "output" to one node id. Its samples must lie between 0 and 1: either a '
        "probability or a yes/no event (1 = the question resolves Yes). The forecast is "
        "the average of its samples."
    ),
    "numeric": (
        'Set "output" to one node id whose samples are the quantity the question asks '
        "about, in the question's units. Never use a constant as a stand-in for "
        "'outside the range'; give those outcomes their own spread."
    ),
    "date": (
        'Set "output" to one node id whose samples are the number of DAYS AFTER TODAY '
        "when the event happens (today's date is given above). If the event may not "
        "happen within the question's range, still say when it would happen: give the "
        "later dates their own spread (for example a lognormal delay after the range "
        "ends). A constant such as 400 piles all of that probability onto one day."
    ),
    "multiple_choice": (
        'Instead of "output", set "outputs" to an object mapping EVERY option name '
        "exactly as written to a node id. Each node gives that option's probability "
        "(samples between 0 and 1). They are normalised to sum to 1."
    ),
}

_ALLOWED_FUNCS = {
    "exp": np.exp,
    "log": np.log,
    "sqrt": np.sqrt,
    "abs": np.abs,
    "floor": np.floor,
    "ceil": np.ceil,
    "round": np.round,
}
_RESERVED = set(_ALLOWED_FUNCS) | {"min", "max", "clip", "where", "pick", "mean", "chance", "and", "or", "not", "if", "else"}
ROLES = {"data", "judgment"}
# Units whose samples can never be negative. Inputs are checked against all of them.
# Formulas only against the units that are unambiguous: a formula in USD may be a
# difference between two routes, which is meant to go negative.
NONNEGATIVE_UNITS = {
    "count", "counts", "number", "years", "year", "days", "day", "months", "month", "weeks",
    "per year", "per month", "per day", "rate", "multiplier", "usd", "dollars", "people",
    "price", "probability", "share",
}
STRICT_NONNEGATIVE_UNITS = {
    "count", "counts", "number", "years", "year", "days", "day", "months", "month", "weeks",
    "people", "price",
}


class MapError(ValueError):
    """The map is malformed or cannot be simulated."""


# ---------------------------------------------------------------------------
# math helpers
# ---------------------------------------------------------------------------

def _erf(x: np.ndarray) -> np.ndarray:
    # Abramowitz and Stegun 7.1.26, max error 1.5e-7. Avoids a scipy dependency.
    sign = np.sign(x)
    x = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * x)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    return sign * (1.0 - poly * np.exp(-x * x))


def norm_cdf(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + _erf(z / math.sqrt(2.0)))


def _logit(p: float) -> float:
    return math.log(p / (1 - p))


def _average_ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    ranks[order] = np.arange(len(x), dtype=float)
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    if len(counts) < len(x):  # ties: give tied values their average rank
        sums = np.bincount(inverse, weights=ranks)
        ranks = sums[inverse] / counts[inverse]
    return ranks


def rank_correlation(a: np.ndarray, b: np.ndarray) -> float:
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return 0.0
    ra, rb = _average_ranks(a), _average_ranks(b)
    c = np.corrcoef(ra, rb)[0, 1]
    return 0.0 if np.isnan(c) else float(c)


# ---------------------------------------------------------------------------
# distributions
# ---------------------------------------------------------------------------

def _num(spec: dict, key: str) -> float:
    if key not in spec:
        raise MapError(f"distribution {spec.get('type')} needs '{key}'")
    try:
        value = float(spec[key])
    except (TypeError, ValueError):
        raise MapError(f"'{key}' must be a number, got {spec[key]!r}")
    if not math.isfinite(value):
        raise MapError(f"'{key}' must be finite")
    return value


def validate_dist(spec: Any, *, allow_mixture: bool = True) -> None:
    if not isinstance(spec, dict):
        raise MapError(f"dist must be an object, got {spec!r}")
    kind = spec.get("type")
    if kind not in DIST_TYPES:
        raise MapError(f"unknown dist type {kind!r}; use one of {sorted(DIST_TYPES)}")
    if kind == "point":
        _num(spec, "value")
    elif kind in ("normal", "lognormal", "probability"):
        lo, hi = _num(spec, "p5"), _num(spec, "p95")
        if hi < lo:
            raise MapError(f"{kind}: p95 ({hi}) is below p5 ({lo})")
        if kind == "lognormal" and lo <= 0:
            raise MapError("lognormal needs p5 > 0")
        if kind == "probability" and not (0 < lo <= hi < 1):
            raise MapError("probability needs 0 < p5 <= p95 < 1")
    elif kind == "bernoulli":
        p = _num(spec, "p")
        if not 0 <= p <= 1:
            raise MapError("bernoulli p must be between 0 and 1")
    elif kind == "uniform":
        if _num(spec, "high") < _num(spec, "low"):
            raise MapError("uniform: high is below low")
    elif kind == "mixture":
        if not allow_mixture:
            raise MapError("mixtures cannot be nested")
        comps = spec.get("components")
        if not isinstance(comps, list) or not comps:
            raise MapError("mixture needs a non-empty 'components' list")
        for comp in comps:
            if not isinstance(comp, dict):
                raise MapError("each mixture component needs 'weight' and 'dist'")
            if _num(comp, "weight") < 0:
                raise MapError("mixture weights must be >= 0")
            validate_dist(comp.get("dist"), allow_mixture=False)
        if sum(float(c["weight"]) for c in comps) <= 0:
            raise MapError("mixture weights must not all be 0")


def sample_dist(spec: dict, z: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Turn standard-normal draws z into samples of spec (z carries any correlation)."""
    kind = spec["type"]
    if kind == "point":
        return np.full(z.shape, float(spec["value"]))
    if kind == "normal":
        lo, hi = float(spec["p5"]), float(spec["p95"])
        return (lo + hi) / 2 + (hi - lo) / (2 * Z_95) * z
    if kind == "lognormal":
        lo, hi = math.log(float(spec["p5"])), math.log(float(spec["p95"]))
        return np.exp((lo + hi) / 2 + (hi - lo) / (2 * Z_95) * z)
    if kind == "probability":
        lo, hi = _logit(float(spec["p5"])), _logit(float(spec["p95"]))
        return 1 / (1 + np.exp(-((lo + hi) / 2 + (hi - lo) / (2 * Z_95) * z)))
    if kind == "bernoulli":
        return (norm_cdf(z) < float(spec["p"])).astype(float)
    if kind == "uniform":
        lo, hi = float(spec["low"]), float(spec["high"])
        return lo + (hi - lo) * norm_cdf(z)
    if kind == "mixture":
        comps = spec["components"]
        weights = np.array([float(c["weight"]) for c in comps])
        choice = rng.choice(len(comps), size=z.shape, p=weights / weights.sum())
        out = np.empty(z.shape)
        for i, comp in enumerate(comps):
            mask = choice == i
            out[mask] = sample_dist(comp["dist"], z[mask], rng)
        return out
    raise MapError(f"unknown dist type {kind!r}")


def dist_summary(spec: dict, n: int = 4000) -> dict:
    """p5, median, p95 and mean of a distribution, by sampling."""
    rng = np.random.default_rng(12345)
    s = sample_dist(spec, rng.standard_normal(n), rng)
    p5, p50, p95 = np.percentile(s, [5, 50, 95])
    return {"p5": float(p5), "p50": float(p50), "p95": float(p95), "mean": float(s.mean())}


def dist_from_quantiles(kind: str, p5: float, p95: float, mean: float) -> dict:
    """Rebuild a distribution of the given type from a 90% range (and mean, for events)."""
    if kind == "point":
        return {"type": "point", "value": (p5 + p95) / 2}
    if kind == "bernoulli":
        return {"type": "bernoulli", "p": min(1.0, max(0.0, mean))}
    if kind == "uniform":
        width = (p95 - p5) / 0.9
        return {"type": "uniform", "low": p5 - 0.05 * width, "high": p95 + 0.05 * width}
    if kind == "lognormal":
        return {"type": "lognormal", "p5": max(p5, 1e-12), "p95": max(p95, p5, 1e-12)}
    if kind == "probability":
        lo = min(max(p5, 1e-4), 1 - 1e-4)
        hi = min(max(p95, lo), 1 - 1e-4)
        return {"type": "probability", "p5": lo, "p95": hi}
    return {"type": "normal", "p5": p5, "p95": max(p95, p5)}


def describe_dist(spec: dict) -> str:
    kind = spec.get("type")
    if kind == "point":
        return _fmt(spec["value"])
    if kind in ("normal", "lognormal"):
        return f"{_fmt(spec['p5'])} to {_fmt(spec['p95'])}"
    if kind == "probability":
        return f"{float(spec['p5']) * 100:.0f}% to {float(spec['p95']) * 100:.0f}%"
    if kind == "bernoulli":
        return f"event, {float(spec['p']) * 100:.0f}% chance"
    if kind == "uniform":
        return f"flat {_fmt(spec['low'])} to {_fmt(spec['high'])}"
    if kind == "mixture":
        parts = [f"{float(c['weight']):.0%}: {describe_dist(c['dist'])}" for c in spec["components"]]
        return "mixture (" + "; ".join(parts) + ")"
    return str(spec)


def _fmt(x: Any) -> str:
    x = float(x)
    if x != 0 and (abs(x) >= 1e6 or abs(x) < 1e-3):
        return f"{x:.3g}"
    if abs(x) >= 100:
        return f"{x:,.0f}"
    return f"{x:.3g}"


# ---------------------------------------------------------------------------
# formulas
# ---------------------------------------------------------------------------

def formula_names(formula: str) -> set[str]:
    try:
        tree = ast.parse(formula, mode="eval")
    except SyntaxError as e:
        raise MapError(f"formula {formula!r} is not valid: {e.msg}")
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    calls = {
        n.func.id for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }
    return names - calls


def eval_formula(formula: str, env: dict[str, np.ndarray], rng: np.random.Generator | None = None) -> np.ndarray:
    tree = ast.parse(formula, mode="eval")
    return np.asarray(_eval(tree.body, env, rng if rng is not None else np.random.default_rng(0)), dtype=float)


def _truth(x):
    return np.asarray(x, dtype=float) != 0


def _eval(node: ast.AST, env: dict[str, np.ndarray], rng: np.random.Generator):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise MapError(f"formula uses unknown name {node.id!r}")
        return env[node.id]
    if isinstance(node, ast.BinOp):
        a, b = _eval(node.left, env, rng), _eval(node.right, env, rng)
        ops = {
            ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply,
            ast.Div: np.divide, ast.Pow: np.power, ast.Mod: np.mod,
        }
        op = ops.get(type(node.op))
        if op is None:
            raise MapError(f"operator {type(node.op).__name__} is not allowed")
        return op(a, b)
    if isinstance(node, ast.UnaryOp):
        v = _eval(node.operand, env, rng)
        if isinstance(node.op, ast.USub):
            return -np.asarray(v, dtype=float)
        if isinstance(node.op, ast.UAdd):
            return v
        if isinstance(node.op, ast.Not):
            return (~_truth(v)).astype(float)
        raise MapError("unary operator not allowed")
    if isinstance(node, ast.Compare):
        left = _eval(node.left, env, rng)
        result = None
        for op, comp in zip(node.ops, node.comparators):
            right = _eval(comp, env, rng)
            fn = {
                ast.Lt: np.less, ast.LtE: np.less_equal, ast.Gt: np.greater,
                ast.GtE: np.greater_equal, ast.Eq: np.equal, ast.NotEq: np.not_equal,
            }.get(type(op))
            if fn is None:
                raise MapError("comparison not allowed")
            part = fn(left, right)
            result = part if result is None else np.logical_and(result, part)
            left = right
        return np.asarray(result, dtype=float)
    if isinstance(node, ast.BoolOp):
        values = [_truth(_eval(v, env, rng)) for v in node.values]
        fn = np.logical_and if isinstance(node.op, ast.And) else np.logical_or
        out = values[0]
        for v in values[1:]:
            out = fn(out, v)
        return np.asarray(out, dtype=float)
    if isinstance(node, ast.IfExp):
        return np.where(_truth(_eval(node.test, env, rng)), _eval(node.body, env, rng), _eval(node.orelse, env, rng))
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.keywords:
            raise MapError("only simple function calls are allowed")
        name = node.func.id
        args = [_eval(a, env, rng) for a in node.args]
        if name in ("min", "max"):
            if len(args) < 2:
                raise MapError(f"{name} needs at least 2 arguments")
            fn = np.minimum if name == "min" else np.maximum
            out = args[0]
            for a in args[1:]:
                out = fn(out, a)
            return out
        if name == "clip":
            if len(args) != 3:
                raise MapError("clip needs 3 arguments: clip(x, lo, hi)")
            return np.clip(args[0], args[1], args[2])
        if name == "where":
            if len(args) != 3:
                raise MapError("where needs 3 arguments: where(cond, a, b)")
            return np.where(_truth(args[0]), args[1], args[2])
        if name == "chance":
            if len(args) != 1:
                raise MapError("chance takes 1 argument: chance(p)")
            p = np.clip(np.asarray(args[0], dtype=float), 0, 1)
            # a constant p still needs one draw per sample
            size = np.size(p) if np.ndim(p) else max((np.size(v) for v in env.values()), default=1)
            return (rng.random(size) < p).astype(float)
        if name in ("pick", "mean"):
            if len(args) < 2:
                raise MapError(f"{name} needs at least 2 arguments")
            size = max(np.size(a) for a in args)
            stack = np.vstack([np.broadcast_to(np.asarray(a, dtype=float), (size,)) for a in args])
            if name == "mean":
                return stack.mean(axis=0)
            choice = rng.integers(0, len(args), size=size)
            return stack[choice, np.arange(size)]
        if name in _ALLOWED_FUNCS:
            if len(args) != 1:
                raise MapError(f"{name} takes 1 argument")
            return _ALLOWED_FUNCS[name](args[0])
        raise MapError(f"function {name!r} is not allowed")
    raise MapError(f"{type(node).__name__} is not allowed in formulas")


# ---------------------------------------------------------------------------
# map validation and simulation
# ---------------------------------------------------------------------------

@dataclass
class SimResult:
    samples: dict[str, np.ndarray]
    order: list[str]
    output_values: np.ndarray | None = None  # binary / numeric / date
    option_probs: dict[str, float] = field(default_factory=dict)  # multiple choice
    sensitivity: dict[str, float] = field(default_factory=dict)  # input id -> r squared

    def node_stats(self, node_id: str) -> dict:
        s = self.samples[node_id]
        p5, p25, p50, p75, p95 = np.percentile(s, [5, 25, 50, 75, 95])
        return {
            "mean": float(s.mean()), "p5": float(p5), "p25": float(p25),
            "p50": float(p50), "p75": float(p75), "p95": float(p95),
        }


def _valid_id(node_id: Any) -> bool:
    return (
        isinstance(node_id, str)
        and node_id.isidentifier()
        and node_id[0].isalpha()
        and node_id not in _RESERVED
    )


def validate_map(m: Any, question_type: str, options: list[str] | None = None) -> list[str]:
    """Check structure and return node ids in evaluation order. Raises MapError."""
    if not isinstance(m, dict):
        raise MapError("map must be a JSON object")
    nodes = m.get("nodes")
    if not isinstance(nodes, list) or not nodes:
        raise MapError("map needs a non-empty 'nodes' list")
    by_id: dict[str, dict] = {}
    for n in nodes:
        if not isinstance(n, dict):
            raise MapError("each node must be an object")
        nid = n.get("id")
        if not _valid_id(nid):
            raise MapError(f"bad node id {nid!r}: use lowercase letters, digits, underscores")
        if nid in by_id:
            raise MapError(f"duplicate node id {nid!r}")
        kind = n.get("kind")
        if kind == "input":
            validate_dist(n.get("dist"))
            if n.get("role", "judgment") not in ROLES:
                raise MapError(f"input {nid!r} role must be 'data' or 'judgment'")
        elif kind == "formula":
            if not isinstance(n.get("formula"), str) or not n["formula"].strip():
                raise MapError(f"formula node {nid!r} needs a 'formula'")
        else:
            raise MapError(f"node {nid!r} kind must be 'input' or 'formula'")
        by_id[nid] = n

    deps = {
        nid: (formula_names(n["formula"]) if n["kind"] == "formula" else set())
        for nid, n in by_id.items()
    }
    for nid, used in deps.items():
        unknown = used - set(by_id)
        if unknown:
            raise MapError(f"node {nid!r} uses unknown node(s) {sorted(unknown)}")

    order: list[str] = []
    state: dict[str, int] = {}

    def visit(nid: str, path: list[str]) -> None:
        if state.get(nid) == 2:
            return
        if state.get(nid) == 1:
            raise MapError(f"cycle in formulas: {' -> '.join(path + [nid])}")
        state[nid] = 1
        for dep in sorted(deps[nid]):
            visit(dep, path + [nid])
        state[nid] = 2
        order.append(nid)

    for nid in by_id:
        visit(nid, [])

    for c in m.get("correlations") or []:
        if not isinstance(c, dict):
            raise MapError("each correlation needs a, b and rho")
        for key in ("a", "b"):
            if by_id.get(c.get(key), {}).get("kind") != "input":
                raise MapError(f"correlation endpoint {c.get(key)!r} must be an input node")
        if c["a"] == c["b"]:
            raise MapError("a correlation needs two different nodes")
        rho = _num(c, "rho")
        if not -1 <= rho <= 1:
            raise MapError("rho must be between -1 and 1")

    routes = m.get("routes")
    if routes is not None:
        if not isinstance(routes, list) or len(routes) != 2 or any(r not in by_id for r in routes):
            raise MapError("'routes' must list two node ids that estimate the same quantity")

    if question_type == "multiple_choice":
        outputs = m.get("outputs")
        if not isinstance(outputs, dict) or not outputs:
            raise MapError("multiple choice maps need an 'outputs' object (option -> node id)")
        if options is not None:
            missing = [o for o in options if o not in outputs]
            if missing:
                raise MapError(f"'outputs' is missing options: {missing}")
        for opt, nid in outputs.items():
            if nid not in by_id:
                raise MapError(f"output for option {opt!r} is unknown node {nid!r}")
    else:
        if m.get("output") not in by_id:
            raise MapError(f"'output' must name a node, got {m.get('output')!r}")
    return order


def _correlated_normals(
    input_ids: list[str], correlations: list[dict], n: int, rng: np.random.Generator
) -> dict[str, np.ndarray]:
    k = len(input_ids)
    z = rng.standard_normal((k, n))
    if correlations and k > 1:
        index = {nid: i for i, nid in enumerate(input_ids)}
        corr = np.eye(k)
        for c in correlations:
            i, j = index[c["a"]], index[c["b"]]
            rho = max(-MAX_ABS_RHO, min(MAX_ABS_RHO, float(c["rho"])))
            corr[i, j] = corr[j, i] = rho
        # Correlations stated pairwise may not fit together; use the nearest valid matrix.
        vals, vecs = np.linalg.eigh(corr)
        corr = vecs @ np.diag(np.clip(vals, 1e-6, None)) @ vecs.T
        d = np.sqrt(np.diag(corr))
        corr = corr / np.outer(d, d)
        z = np.linalg.cholesky(corr) @ z
    return {nid: z[i] for i, nid in enumerate(input_ids)}


def simulate(
    m: dict,
    question_type: str,
    options: list[str] | None = None,
    n: int = N_SAMPLES,
    seed: int = 7,
    with_sensitivity: bool = True,
) -> SimResult:
    """Run the map. The same map and seed always give the same samples."""
    order = validate_map(m, question_type, options)
    by_id = {node["id"]: node for node in m["nodes"]}
    # Inputs are drawn in a fixed (sorted) order, so changing one input's distribution
    # leaves the random draws for every other input unchanged.
    input_ids = sorted(nid for nid in order if by_id[nid]["kind"] == "input")
    rng = np.random.default_rng(seed)
    zs = _correlated_normals(input_ids, m.get("correlations") or [], n, rng)
    mix_rng = np.random.default_rng(seed + 1)

    samples: dict[str, np.ndarray] = {}
    for nid in order:
        node = by_id[nid]
        if node["kind"] == "input":
            values = sample_dist(node["dist"], zs[nid], mix_rng)
        else:
            node_rng = np.random.default_rng([seed, zlib.crc32(nid.encode())])
            with np.errstate(all="ignore"):
                values = eval_formula(node["formula"], samples, node_rng)
            values = np.broadcast_to(values, (n,)).astype(float)
        bad = ~np.isfinite(values)
        if bad.mean() > 0.01:
            raise MapError(
                f"node {nid!r} gives invalid numbers (like dividing by zero or log of a "
                f"negative) in {bad.mean():.0%} of samples"
            )
        if bad.any():
            values = np.where(bad, np.nanmedian(np.where(bad, np.nan, values)), values)
        samples[nid] = values

    result = SimResult(samples=samples, order=order)
    if question_type == "multiple_choice":
        raw = {}
        for opt, nid in m["outputs"].items():
            v = samples[nid]
            if v.min() < -1e-9:
                raise MapError(f"option {opt!r} node gives negative values")
            raw[opt] = float(np.clip(v, 0, None).mean())
        total = sum(raw.values())
        if total <= 0:
            raise MapError("all option probabilities are zero")
        result.option_probs = {opt: p / total for opt, p in raw.items()}
        targets = [samples[nid] for nid in m["outputs"].values()]
    else:
        out = samples[m["output"]]
        if question_type == "binary" and (out.min() < -1e-9 or out.max() > 1 + 1e-9):
            raise MapError("binary output node must give values between 0 and 1")
        result.output_values = out
        targets = [out]

    if with_sensitivity:
        for nid in input_ids:
            x = samples[nid]
            r2 = max(rank_correlation(x, t) ** 2 for t in targets)
            result.sensitivity[nid] = round(r2, 4)
    return result


# ---------------------------------------------------------------------------
# reading forecasts off a simulation
# ---------------------------------------------------------------------------

def binary_probability(result: SimResult) -> float:
    p = float(np.clip(result.output_values, 0, 1).mean())
    return min(0.99, max(0.01, p))


FORECAST_PERCENTILES = [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]


def output_percentiles(values: np.ndarray, lower: float | None = None, upper: float | None = None,
                       open_lower: bool = True, open_upper: bool = True) -> list[tuple[float, float]]:
    """Percentiles of the output, nudged so they strictly increase and respect closed bounds."""
    v = np.asarray(values, dtype=float)
    if lower is not None and not open_lower:
        v = np.maximum(v, lower)
    if upper is not None and not open_upper:
        v = np.minimum(v, upper)
    qs = [float(q) for q in np.percentile(v, [p * 100 for p in FORECAST_PERCENTILES])]
    span = (upper - lower) if (lower is not None and upper is not None) else (float(np.ptp(v)) or 1.0)
    eps = abs(span) * 1e-4 or 1e-6
    # Keep values strictly inside closed bounds and strictly increasing. Past an open
    # bound only the amount of probability matters, and forecasting-tools rejects
    # values more than twice the range beyond it, so cap them at 1.5 ranges.
    lo_limit, hi_limit = -math.inf, math.inf
    if lower is not None:
        lo_limit = lower + eps if not open_lower else lower - 1.5 * abs(span)
    if upper is not None:
        hi_limit = upper - eps if not open_upper else upper + 1.5 * abs(span)
    qs = [min(max(q, lo_limit), hi_limit) for q in qs]
    qs[0] = max(qs[0], lo_limit)
    for i in range(1, len(qs)):
        qs[i] = max(qs[i], qs[i - 1] + eps)
    qs[-1] = min(qs[-1], hi_limit)
    for i in range(len(qs) - 2, -1, -1):
        qs[i] = min(qs[i], qs[i + 1] - eps)
    return list(zip(FORECAST_PERCENTILES, qs))


def option_probabilities(result: SimResult, options: list[str], floor: float = 0.005) -> dict[str, float]:
    probs = {o: max(floor, result.option_probs.get(o, 0.0)) for o in options}
    total = sum(probs.values())
    return {o: p / total for o, p in probs.items()}


def input_nodes(m: dict) -> list[dict]:
    return [n for n in m["nodes"] if n.get("kind") == "input"]


def with_values(m: dict, values: dict[str, dict]) -> dict:
    """Copy of the map with some input nodes' distributions replaced."""
    new = {**m, "nodes": []}
    for node in m["nodes"]:
        if node.get("kind") == "input" and node["id"] in values:
            node = {**node, "dist": values[node["id"]]}
        new["nodes"].append(node)
    return new


def is_judgment(node: dict) -> bool:
    return node.get("kind") == "input" and node.get("role", "judgment") != "data"


def judgment_nodes(m: dict) -> list[dict]:
    """Inputs the models estimate (and may debate). Data nodes come from sources."""
    return [n for n in m["nodes"] if is_judgment(n)]


def _is_probability_node(node: dict) -> bool:
    label = str(node.get("label") or "")
    return str(node.get("unit") or "").lower() in ("probability", "share") or label.startswith("P(")


def route_values(m: dict, result: SimResult, question_type: str) -> dict[str, float] | None:
    """Each route's headline number: mean for probabilities, median otherwise."""
    routes = m.get("routes")
    if not routes:
        return None
    if question_type in ("binary", "multiple_choice"):
        return {r: float(np.mean(result.samples[r])) for r in routes}
    return {r: float(np.median(result.samples[r])) for r in routes}


def ancestors(m: dict, node_id: str) -> set[str]:
    """Every node that feeds node_id, directly or through formulas."""
    by_id = {n["id"]: n for n in m["nodes"]}
    seen: set[str] = set()
    stack = [node_id]
    while stack:
        node = by_id.get(stack.pop())
        if node and node.get("kind") == "formula":
            for dep in formula_names(node["formula"]):
                if dep not in seen:
                    seen.add(dep)
                    stack.append(dep)
    return seen


def shared_route_evidence(m: dict) -> tuple[list[str], list[str]]:
    """Inputs and named past cases that feed both routes.

    Two routes only confirm each other if they rest on different evidence. Constants
    (point values such as the number of days left) don't count as shared evidence.
    """
    routes = m.get("routes")
    if not routes:
        return [], []
    by_id = {n["id"]: n for n in m["nodes"]}
    a, b = (ancestors(m, r) | {r} for r in routes)

    def evidence(ids: set[str]) -> tuple[set[str], set[str]]:
        inputs = {i for i in ids if by_id[i].get("kind") == "input" and by_id[i]["dist"].get("type") != "point"}
        cases = {str(c).strip().lower() for i in ids for c in by_id[i].get("past_cases") or []}
        return inputs, cases

    (ia, ca), (ib, cb) = evidence(a), evidence(b)
    shared_cases = ca & cb
    # A case or two in common is normal; flag when it is most of one route's evidence.
    if shared_cases and len(shared_cases) * 2 < min(len(ca), len(cb)):
        shared_cases = set()
    return sorted(ia & ib), sorted(shared_cases)


def sanity_warnings(m: dict, result: SimResult, question_type: str, route_gap: float = 0.15) -> list[str]:
    """Checks that need no model: impossible values and routes that disagree."""
    warnings = []
    for node in m["nodes"]:
        s = result.samples[node["id"]]
        name = f"{node.get('label') or node['id']} ({node['id']})"
        unit = str(node.get("unit") or "").lower()
        units = NONNEGATIVE_UNITS if node.get("kind") == "input" else STRICT_NONNEGATIVE_UNITS
        if unit in units and float(np.mean(s < 0)) > 0.01:
            warnings.append(
                f"{name} is measured in {unit} but goes negative in {np.mean(s < 0):.0%} of samples. "
                "Use a lognormal or clip it, or if it is a signed change, give it the unit 'change'."
            )
        if _is_probability_node(node) and (float(s.min()) < -1e-9 or float(s.max()) > 1 + 1e-9):
            warnings.append(f"{name} is a probability but takes values outside 0 to 1.")
    routes = m.get("routes")
    if routes:
        shared_inputs, shared_cases = shared_route_evidence(m)
        if shared_inputs or shared_cases:
            parts = []
            if shared_inputs:
                parts.append("inputs " + ", ".join(shared_inputs))
            if shared_cases:
                parts.append("past cases " + ", ".join(shared_cases))
            warnings.append(
                f"Both routes rest on the same {' and '.join(parts)}, so their agreement is partly "
                "the same evidence counted twice. Rebuild one route from different evidence, or "
                "say why the shared part is a plain fact both routes need."
            )
        a, b = routes
        sa, sb = result.samples[a], result.samples[b]
        if question_type in ("binary", "multiple_choice"):
            gap = abs(float(sa.mean()) - float(sb.mean()))
            if gap > route_gap:
                warnings.append(
                    f"The two routes disagree: {a} says {sa.mean() * 100:.0f}% and {b} says "
                    f"{sb.mean() * 100:.0f}%. Find out which route is wrong before averaging them."
                )
        else:
            a10, a90 = np.percentile(sa, [10, 90])
            b10, b90 = np.percentile(sb, [10, 90])
            ma, mb = float(np.median(sa)), float(np.median(sb))
            if not (b10 <= ma <= b90 or a10 <= mb <= a90):
                warnings.append(
                    f"The two routes disagree: {a} has median {_fmt(ma)} and {b} has median {_fmt(mb)}, "
                    "each outside the other's 80% range. Find out which route is wrong before averaging them."
                )
    return warnings
