"""The worked example map shown to MAP_MODEL when it drafts a map.

Models copy examples far more closely than they follow rules, so this map is written to
show every habit we want, in the layout of the best public Guesstimate models:

- past cases sit inside the map as data nodes, one column per case (here, per era), and
  are combined with pick(), so the spread between them reaches the forecast. The mean()
  node next to it shows how much narrower an average would look.
- two routes estimate the same probability from different evidence (the landfall record,
  and the storms that approached the US and how many held their strength), with a gap
  node and a weighted result
- judgment nodes say which data they lean on and why they move away from it
- small samples get an honest noise term instead of a falsely precise rate

The figures are illustrative. They show the format and the reasoning; a real map takes
its numbers from the research brief and the past cases for its own question.
"""
from __future__ import annotations

import json

EXAMPLE_QUESTION = (
    "Will a hurricane make landfall in the contiguous United States at Category 5 "
    "intensity during the 2027 Atlantic season? (Forecast made in December 2026.)"
)

_ERAS = [
    # group, first year, landfalls, years, which storms
    ("1924-2025", "1924", 4, 102, "Labor Day 1935, Camille 1969, Andrew 1992, Michael 2018"),
    ("1950-2025", "1950", 3, 76, "Camille 1969, Andrew 1992, Michael 2018"),
    ("1990-2025", "1990", 2, 36, "Andrew 1992, Michael 2018"),
]


def _era_nodes() -> list[dict]:
    nodes = []
    for group, first, landfalls, years, storms in _ERAS:
        nodes += [
            {"id": f"landfalls_{first}", "label": f"US Cat 5 landfalls, {group}", "kind": "input",
             "role": "data", "dist": {"type": "point", "value": landfalls}, "unit": "count",
             "section": "Past cases: US Cat 5 landfalls by era", "group": group,
             "source": f"Past cases: {storms}"},
            {"id": f"years_{first}", "label": f"Seasons, {group}", "kind": "input",
             "role": "data", "dist": {"type": "point", "value": years}, "unit": "years",
             "section": "Past cases: US Cat 5 landfalls by era", "group": group,
             "source": "count of seasons in the era"},
            {"id": f"rate_{first}", "label": f"Landfalls per season, {group}", "kind": "formula",
             "formula": f"landfalls_{first} / years_{first}", "unit": "per year",
             "section": "Past cases: US Cat 5 landfalls by era", "group": group,
             "assumption": "observed rate in this era"},
        ]
    return nodes


EXAMPLE_MAP: dict = {
    "title": "US Category 5 landfall in 2027",
    "nodes": _era_nodes() + [
        # Route A: what the past cases say on their own
        {"id": "rate_pick", "label": "Landfall rate: random pick of era", "kind": "formula",
         "formula": "pick(rate_1924, rate_1950, rate_1990)", "unit": "per year",
         "section": "Route A: past cases",
         "assumption": "2027 behaves like one of these eras and we can't tell which, so each "
                       "sample draws one era's rate"},
        {"id": "rate_avg", "label": "Landfall rate: average of eras (comparison only)", "kind": "formula",
         "formula": "mean(rate_1924, rate_1950, rate_1990)", "unit": "per year",
         "section": "Route A: past cases",
         "assumption": "shown to compare with the random pick; averaging hides the spread, so it "
                       "does not feed the forecast"},
        {"id": "small_sample_noise", "label": "Small-sample error in the observed rate", "kind": "input",
         "role": "judgment", "dist": {"type": "lognormal", "p5": 0.5, "p95": 1.8}, "unit": "multiplier",
         "section": "Route A: past cases",
         "assumption": "Each era's rate rests on 2 to 4 storms, so the true rate could be half "
                       "or nearly double what was observed",
         "evidence": "Poisson counts of 2 to 4 events have 90% ranges spanning roughly a factor "
                     "of 4; this range is narrower because the three eras agree",
         "past_cases": ["Labor Day 1935", "Camille 1969", "Andrew 1992", "Michael 2018"]},
        {"id": "p_base", "label": "P(at least one landfall) from past cases", "kind": "formula",
         "formula": "1 - exp(-rate_pick * small_sample_noise)", "unit": "probability",
         "section": "Route A: past cases",
         "assumption": "landfalls arrive independently through the season (Poisson), so "
                       "P(at least one) = 1 - exp(-rate)"},
        # Route B: a different set of storms. Of the Cat 5s that went on to hit the US
        # at any strength, how many were still Cat 5 when they came ashore?
        {"id": "cat5_hit_us_2000", "label": "Atlantic Cat 5s that later hit the US at any strength, 2000-2025",
         "kind": "input", "role": "data", "dist": {"type": "lognormal", "p5": 10, "p95": 12}, "unit": "count",
         "section": "Route B: mechanism",
         "source": "[S3] Isabel 2003, Ivan 2004, Katrina 2005, Rita 2005, Wilma 2005, Matthew 2016, "
                   "Irma 2017, Michael 2018, Dorian 2019, Beryl 2024, Milton 2024; the range allows "
                   "for borderline cases"},
        {"id": "seasons_2000", "label": "Seasons, 2000-2025", "kind": "input",
         "role": "data", "dist": {"type": "point", "value": 26}, "unit": "years",
         "section": "Route B: mechanism", "source": "count of seasons"},
        {"id": "approach_rate", "label": "US-bound Cat 5s per season", "kind": "formula",
         "formula": "cat5_hit_us_2000 / seasons_2000", "unit": "per year",
         "section": "Route B: mechanism",
         "assumption": "the satellite era sees every Cat 5, so this count is complete"},
        {"id": "hold_share", "label": "Share still Cat 5 at US landfall", "kind": "input",
         "role": "judgment", "dist": {"type": "probability", "p5": 0.03, "p95": 0.25},
         "unit": "probability", "section": "Route B: mechanism",
         "assumption": "Most Cat 5s weaken before reaching the US coast; roughly 1 in 10 holds on",
         "evidence": "Only Michael 2018 of the 11 held Category 5 to landfall; Katrina, Rita, Wilma "
                     "and Milton all came ashore at Category 3 [S3]. One of eleven is a small "
                     "sample, so the range is wide",
         "past_cases": ["Katrina 2005", "Rita 2005", "Wilma 2005", "Michael 2018", "Milton 2024"]},
        {"id": "p_chain", "label": "P(at least one landfall) from the mechanism", "kind": "formula",
         "formula": "1 - exp(-approach_rate * trend_mult * enso_mult * hold_share)",
         "unit": "probability", "section": "Route B: mechanism",
         "assumption": "expected Cat 5 landfalls = US-bound Cat 5s x share that hold Cat 5; "
                       "Poisson arrivals"},
        # Adjustments for the season being forecast
        {"id": "trend_mult", "label": "Cat 5 frequency trend vs the 2000-2025 average", "kind": "input",
         "role": "judgment", "dist": {"type": "lognormal", "p5": 0.8, "p95": 1.35}, "unit": "multiplier",
         "section": "Adjustments for 2027",
         "assumption": "Warmer seas make Cat 5 storms somewhat more frequent than the 2000-2025 average",
         "evidence": "Rapid intensification has become more common [S1]; 2024 and 2025 each "
                     "produced several Cat 5s [S3]. Short records, so the range allows no trend. "
                     "Applied to route B only: route A's eras already span the record",
         "past_cases": []},
        {"id": "enso_mult", "label": "Effect of the 2027 ENSO state", "kind": "input",
         "role": "judgment", "dist": {"type": "lognormal", "p5": 0.6, "p95": 1.4}, "unit": "multiplier",
         "section": "Adjustments for 2027",
         "assumption": "El Nino suppresses Atlantic hurricanes and La Nina boosts them; the 2027 "
                       "state is unknown in December, so the range is wide and centred near 1",
         "evidence": "ENSO forecasts made before spring have little skill for the next autumn [S2]",
         "past_cases": []},
        # Result
        {"id": "route_gap", "label": "Route gap (mechanism minus past cases)", "kind": "formula",
         "formula": "p_chain - p_base", "unit": "points", "section": "Result",
         "assumption": "a large gap means one route is missing something"},
        {"id": "route_weight", "label": "Weight on the mechanism route", "kind": "input",
         "role": "judgment", "dist": {"type": "probability", "p5": 0.35, "p95": 0.75},
         "unit": "probability", "section": "Result",
         "assumption": "The mechanism route rests on 11 well-observed storms and adjusts for "
                       "2027; the landfall record rests on 4 storms over a century of uneven "
                       "records. Lean slightly toward the mechanism",
         "evidence": "Route B's storm count is complete since satellites; route A's early eras are not",
         "past_cases": []},
        {"id": "p_yes", "label": "P(US Cat 5 landfall in 2027)", "kind": "formula",
         "formula": "route_weight * p_chain + (1 - route_weight) * p_base",
         "unit": "probability", "section": "Result",
         "assumption": "weighted average of the two routes"},
    ],
    "correlations": [
        {"a": "trend_mult", "b": "small_sample_noise", "rho": 0.3,
         "why": "if Cat 5s really are becoming more common, the recent landfall rate is also "
                "more likely to be above the observed one"},
    ],
    "routes": ["p_base", "p_chain"],
    "output": "p_yes",
}

EXAMPLE_NOTES = """
Why it is built this way:
- The past cases are data nodes in their own section, one column per era. pick() draws
  one era per sample, so if the eras disagreed, the forecast would show it. The mean()
  node is there only to show how much narrower an average looks.
- The two routes rest on DIFFERENT evidence. Route A counts the 4 storms that hit the US
  at Category 5 over a century. Route B counts the 11 Category 5s since 2000 that went on
  to hit the US at any strength, and asks how many held on. Only Michael appears in both.
  That is what makes their agreement worth something: both land near 4.5%, and they
  could easily have landed far apart. Two routes built from the same four landfalls
  would agree automatically and prove nothing.
- Each route was built from its own evidence. Neither was adjusted to match the other.
  If they had disagreed, the next step would be to find which one is wrong, not to
  average them. A second route with no evidence of its own is worse than one route.
- Every judgment node says which data it leans on and why it moves away from it.
- A rate from a handful of events is uncertain, so small_sample_noise and hold_share
  have wide ranges. A map built from narrow guesses looks precise and is wrong.
- Detail goes where it changes the answer. There is no node for, say, the number of
  named storms, because it would not move the forecast.
""".strip()


def example_block() -> str:
    """The worked example as it appears in the draft prompt."""
    return (
        "## Worked example (a different question; figures are illustrative)\n"
        f"Question: {EXAMPLE_QUESTION}\n\n"
        "```json\n" + json.dumps(EXAMPLE_MAP, indent=1) + "\n```\n\n" + EXAMPLE_NOTES
    )
