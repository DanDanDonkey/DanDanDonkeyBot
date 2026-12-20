# DanDanDonkeyBot

LLM forecasting bot for the [Metaculus AI Forecasting Tournament](https://www.metaculus.com/aib/).

For every question the bot builds a **probability map**, in the style of
[Guesstimate](https://www.getguesstimate.com/): a grid of data and judgments, each with a range
and a source, combined by formulas and simulated 20,000 times. Past cases sit inside the map as
data, one column per case, and are combined with a random pick so the spread between them reaches
the forecast. Where it can, the map estimates the answer by two routes (past cases and mechanism)
and shows the gap. Claude and GPT argue about the judgments that matter most, and
the map is checked against past cases from Wikipedia before it is posted. Research comes from
**AskNews** and **web search** (the search model's own built-in search, through OpenRouter). If
both come back empty, the question is skipped so no money goes on a blind forecast, and the
next tournament run tries it again.

```
main.py          CLI (live / tournament / metaculus_cup / test_questions / postmortem)
bot.py           ForecastBot adapter: research, then a map for every question type
research.py      AskNews + web search, summarised into a brief with numbered sources
cases.py         Past cases and base rates from Wikipedia
mapping.py       The pipeline: draft, critique, merge and drill-down, values, debate, calibration
gmap.py          The map engine: distributions, formulas, pick(), correlations, simulation, checks
examples.py      The worked example map shown to the drafting model
viewer.py        One HTML page per forecast showing the map (template: viewer_template.html)
postmortem.py    Track record, resolution refresh, model-written postmortems and lessons
llm_calls.py     Models, OpenRouter calls, cost tracking and the spending cap
run_health.py    Flags forecasts made without research or with fewer than 2 models
tests/           Engine tests and an end-to-end run with scripted model replies
```

## How a forecast is made

```mermaid
flowchart TD
    Q["Open question"] --> R["Research<br/>AskNews + web search, in parallel<br/>skip the question if both empty"]
    R --> B["Brief with numbered sources<br/>helper model"]
    B --> C["Past cases from Wikipedia<br/>helper model picks reference classes"]
    C --> D["Draft map, following a worked example<br/>past cases as data, two routes<br/>Claude Sonnet 5.5"]
    D --> K["Structure critique<br/>GPT-6.2 Sol"]
    K --> M["Merge accepted critiques, and<br/>break the most influential<br/>judgments into parts"]
    M --> V["Each of the 3 models<br/>values every judgment<br/>data nodes keep their source"]
    V --> X["Combine: median of the<br/>models' 90% ranges, per assumption"]
    X --> S{"Disagreement that<br/>moves the forecast?"}
    S -- yes --> DB["Debate those assumptions<br/>each model reads the others and revises"]
    S -- no --> CAL
    DB --> CAL["Calibration<br/>judgments vs their past cases,<br/>map vs plain base rate,<br/>engine checks: negative counts,<br/>routes that disagree"]
    CAL --> F{"Any flags?"}
    F -- yes --> RV["Revise or justify<br/>Claude Sonnet 5.5"]
    F -- no --> SIM
    RV --> SIM["Simulate 20,000 times"]
    SIM --> P["Post forecast + map summary"]
    SIM --> H["Save map page<br/>reports/maps/"]
```

### What a map looks like

The drafting model sees one worked example (`examples.py`): "Will a hurricane make landfall in the
US at Category 5 in 2027?" It has 23 nodes, 5 of them judgments:

- **Past cases**: three eras of US Category 5 landfalls (1924, 1950 and 1990 to 2025), one column
  each: landfalls, seasons, rate. `pick()` draws one era per sample; a `mean()` node beside it
  shows how much narrower an average would look.
- **Route A (past cases)**: the picked rate, widened for small samples, gives 4.5%.
- **Route B (mechanism)**: a different set of storms. Of the 11 Category 5s since 2000 that went
  on to hit the US at any strength, only Michael was still Category 5 at landfall. That rate,
  adjusted for the warming trend and the unknown ENSO state, also gives 4.5%.
- **Result**: the gap between routes and a weighted answer of 4.5%.

Two routes only confirm each other if they rest on different evidence. The engine flags routes
that share inputs or past cases (`shared_route_evidence`), and the critics are asked to look for
it.

The layout copies the public Guesstimate models, the Syrian refugee returns model in particular:
sections run down the left, past cases are columns, and the two routes sit side by side.

The same map works for every question type. The output node is a probability for yes/no
questions, a quantity for numeric questions, days after today for date questions, and one node
per option for multiple choice.

## How the bot learns between runs

```mermaid
flowchart LR
    L["Forecast logged<br/>with its map"] --> W["Question resolves"]
    W --> SC["Scored<br/>Brier, or where the outcome<br/>fell in the range"]
    SC --> PM["Postmortem<br/>Claude Sonnet 5.5 rereads the map:<br/>which assumption was wrong?"]
    PM --> LS["One-line lesson"]
    LS --> NX["Added to every<br/>new map's prompt"]
```

The forecast log, maps, postmortems and lessons are kept between GitHub Actions runs as the
`bot-memory` artifact.

## Where each box lives

Names, not line numbers, so this table stays right as the code moves.

| Box | File | Function or constant |
|---|---|---|
| Research | `research.py` | `fetch_asknews`, `fetch_web`, `run_research`, `_BRIEF_TASK` |
| Past cases | `cases.py` | `find_past_cases`, `_CLASSES_TASK`, `_CASES_TASK` |
| Map format the models write | `gmap.py` | `MAP_FORMAT_GUIDE`, `OUTPUT_RULES` |
| Worked example | `examples.py` | `EXAMPLE_MAP`, `EXAMPLE_NOTES` |
| Draft, critique, merge | `mapping.py` | `_DRAFT_TASK`, `_CRITIQUE_TASK`, `_MERGE_TASK`, `apply_changes`, `_valid_map_from` |
| Drill-down (inside the merge) | `mapping.py` | `drill_targets`, `_DRILL_BLOCK`, `DRILL_NODES`, `DRILL_MIN_SENSITIVITY` |
| Each model's values | `mapping.py` | `collect_values`, `_VALUES_TASK` |
| Combine | `mapping.py` | `combine`, `combine_node` |
| When to debate | `mapping.py` | `find_contested`, `DEBATE_SPREAD_*`, `TOP_NODES`, `MIN_SENSITIVITY` |
| Debate | `mapping.py` | `debate`, `_DEBATE_TASK` |
| Calibration | `mapping.py` | `calibrate`, `calibration_flags`, `_CALIBRATION_TASK`, `BASE_RATE_GAP_BINARY` |
| Engine checks | `gmap.py` | `sanity_warnings`, `NONNEGATIVE_UNITS`, `route_values` |
| Simulation, sensitivity | `gmap.py` | `simulate`, `rank_correlation` |
| Forecast from the map | `gmap.py` | `binary_probability`, `output_percentiles`, `option_probabilities` |
| Comment posted to Metaculus | `mapping.py` | `reasoning_markdown` |
| Map page | `viewer.py`, `viewer_template.html` | `_layout`, `render_html`, `save_map` |
| Scores and postmortems | `postmortem.py` | `refresh_resolutions`, `score`, `review_resolved`, `recent_lessons` |
| Models | `llm_calls.py` | `MAP_MODEL`, `CRITIC_MODELS`, `DEBATE_MODELS`, `HELPER_MODEL`, `MODEL_SETTINGS` |
| Spending cap | `llm_calls.py` | `RUN_BUDGET_USD`, `QUESTION_BUDGET_USD`, `check_budget` |

## Setup

```bash
poetry install
cp .env.template .env
```

Repository secrets (Settings, Secrets and variables, Actions):

- `METACULUS_TOKEN`: from https://www.metaculus.com/aib
- `OPENROUTER_API_KEY`: all the map, debate and helper models
- `PERPLEXITY_API_KEY` (optional, paid by you): use Perplexity for web search instead of the
  search model's native search on the OpenRouter key
- `ASKNEWS_CLIENT_ID` and `ASKNEWS_SECRET` (or `ASKNEWS_CLIENT_SECRET`), or `ASKNEWS_API_KEY`

Optional repository variables: `RUN_BUDGET_USD` (default 5) and `QUESTION_BUDGET_USD` (default 1.5).
A run stops starting new model calls once it passes its cap; questions it didn't reach are picked
up by the next run.

## Run

```bash
poetry run python main.py --mode test_questions   # one question of each type, no publishing
poetry run python main.py --mode live             # check all three every 10 min for 320 min
poetry run python main.py                         # one pass: seasonal tournament + MiniBench
poetry run python main.py --mode metaculus_cup    # one pass: Metaculus Cup
poetry run python main.py --mode postmortem       # refresh resolutions, write postmortems
poetry run python -m unittest discover -s tests -t .
```

The live workflow runs `--mode live`: one run stays up for about 5.5 hours and checks the
seasonal tournament, MiniBench and the Metaculus Cup (practice for bots) for new questions every
10 minutes, forecasting each question once. Seasonal questions are open for only about 3 hours,
and GitHub often starts scheduled runs hours late, so a run that reaches its deadline starts
the next one itself, and the 20-minute schedule is only a backstop (for example after a run
that spent its budget or crashed); while a run is going, the next one waits. Each check first reads the credit left on the
OpenRouter key and stops below a floor: $40 for the Cup (`CUP_CREDIT_FLOOR_USD`) and $5 for the
tournaments (`TOURNAMENT_CREDIT_FLOOR_USD`), so the prize tournaments keep first call on the credit. Resolutions are looked up only for
questions past their scheduled resolution time, so runs don't slow down as the log grows.

`--mode test_questions` picks one open binary, numeric, multiple choice and date question from the
bot-testing area, forecasts without publishing, and fails if any forecast had no research or fewer than 2 models answering. Every run writes `reports/summary.md` (with links to each map page),
`reports/track_record.md`, and the map pages in `reports/maps/`. Download them from the run's
artifacts and open the `.html` files in a browser.

## Models and cost

Mid-tier models from two labs, a cheap helper for routine steps. The Metaculus OpenRouter key
allows only OpenAI, Anthropic and Google, and Gemini on it hit a free-tier limit of 20 requests a
day, so Gemini is left out.

| Role | Model |
|---|---|
| Draft, merge and drill-down, calibration revision, postmortems | Claude Sonnet 5.5 |
| Structure critique | GPT-6.2 Sol |
| Values and debate (judgment nodes only) | Claude Sonnet 5.5, GPT-6.2 Sol |
| Web search (native), research brief, past cases, calibration check | Claude Haiku 5.5 |

Test runs measured $0.12 to $0.17 per question for the models; native web search adds a few
cents. Most of it is the draft map (Sonnet writes up to 40 nodes) and the two models valuing every
judgment. Web search must stay on the native engine: OpenRouter's Exa engine is not covered by
the Metaculus credits. Each run logs the credit left on the key. The merge replies
with changed nodes only, to keep its output short. Each forecast's real cost is in its comment, its map
page and `reports/summary.md`. The OpenRouter key is limited to the OpenAI, Anthropic and Google
AI Studio providers, so pick models those providers serve. Check an ID with
`curl https://openrouter.ai/api/v1/models/<id>/endpoints`.

Tournament IDs come from `forecasting-tools` (`MetaculusClient.CURRENT_*`), so bump that package
each season to follow the current tournaments.
