# DanDanDonkeyBot

LLM forecasting bot for the [Metaculus AI Forecasting Tournament](https://www.metaculus.com/aib/). Research is **GDELT headlines + a GPT-4o background brief** (the brief comes from the model's own knowledge; it has no live web search). Forecasts are a **3-model OpenRouter debate**, then **calibeating** (log-odds extremization with α adapted from past Brier scores, plus a community blend).

```
main.py          CLI (tournament / metaculus_cup / test_questions / postmortem)
bot.py           ForecastBot adapter
research.py      GDELT + GPT-4o brief (+ Metaculus community prior when visible)
run_health.py    Flags forecasts made without research or with fewer than 2 models
ensemble.py      Phase 1 forecasts + Phase 2 debate + aggregation
llm_calls.py     Model registry and reused OpenRouter clients
postmortem.py    Brier tracker, resolution refresh, adaptive α
```

## How a run works

Each scheduled run (every 20 minutes) does this. The dotted arrows are the feedback loop: binary
forecasts are logged, and once 5 of them resolve, the logged forecasts choose α for later runs.

```mermaid
flowchart TD
    A["Restore Brier tracker<br/>saved by the last run"] --> B["Refresh resolutions<br/>from Metaculus"]
    B --> C["Pick α<br/>1.2 until 5 binaries resolve"]
    C --> D["Fetch open questions<br/>AI tournament + MiniBench"]
    D --> E{"Already<br/>forecast?"}
    E -- yes --> Z["Skip"]
    E -- no --> R["Research brief<br/>• GDELT headlines<br/>• GPT-4o background, memory only, no web<br/>• community prediction, if Metaculus shows it"]
    R --> T{"Question<br/>type?"}
    T -- binary --> BIN["Debate ensemble<br/>see next diagram"]
    T -- multiple choice --> MC["3 models answer once<br/>average each option"]
    T -- numeric / date --> NUM["3 models answer once<br/>average each percentile"]
    BIN & MC & NUM --> P["Post forecast + reasoning<br/>to Metaculus"]
    BIN -.-> L["Log to reports/postmortem.jsonl"]
    L -.-> S["Save Brier tracker<br/>restored at the start of the next run"]
```

Binary questions get the full treatment:

```mermaid
flowchart TD
    P["Binary prompt + research brief"] --> M1["GPT-4o"] & M2["Claude Sonnet 4.6"] & M3["Gemini 4 Hydrogen"]
    M1 & M2 & M3 --> X["Read each 'Probability: ZZ%'<br/>drop models that gave none"]
    X --> Q{"2 or more<br/>answers?"}
    Q -- yes --> D["Phase 2 debate<br/>each model reads all answers and revises"]
    Q -- no --> AGG
    D --> AGG["Average in log-odds, multiply by α<br/>pushes the result away from 50%"]
    AGG --> BL["Blend with community<br/>40% weight, 55% on economics questions<br/>skipped when community is hidden"]
    BL --> F["Final probability<br/>clipped to 1% to 99%"]
```

### Where each box lives

Names, not line numbers, so this table stays right as the code moves.

| Box | File | Function or constant |
|---|---|---|
| Schedule, restore and save tracker | `.github/workflows/run_bot_on_tournament.yaml` | `cron`, `brier-tracker` steps |
| Refresh resolutions | `postmortem.py` | `refresh_resolutions` |
| Pick α | `postmortem.py` | `choose_adaptive_alpha`, `_MIN_RESOLVED_FOR_ADAPTIVE`, `_ALPHA_GRID` |
| Which tournaments | `main.py` | the `if run_mode == ...` branches |
| Research | `research.py` | `run_research`, `fetch_gdelt_articles`, `fetch_web_research`, `_RESEARCH_PROMPT` |
| Research model | `llm_calls.py` | `RESEARCH_MODEL` |
| Binary prompt | `bot.py` | `_run_forecast_on_binary`; answer format in `ensemble.py` `_BINARY_STRUCTURE` |
| The 3 models | `llm_calls.py` | `ENSEMBLE_MODELS`, `MODEL_SETTINGS` |
| Debate | `ensemble.py` | `_run_debate_round`, `_PHASE2_DEBATE_STRUCTURE` |
| Log-odds average and α | `ensemble.py` | `extremize_log_odds`; default α is `EXTREMIZATION_ALPHA` in `llm_calls.py` |
| Community blend | `ensemble.py` | `community_anchored_blend`, `get_community_weight`, `ECON_KEYWORDS` |
| Multiple choice | `bot.py` | `_run_forecast_on_multiple_choice` |
| Numeric and date | `bot.py` | `_run_forecast_on_numeric`, `_run_forecast_on_date`; `ensemble.py` `average_percentile_maps` |
| Log to tracker | `postmortem.py` | `log_prediction`, called from `bot.py` `_log_binary` |
| Health check | `run_health.py` | `MIN_MODELS`; Test Bot fails on empty research or fewer than 2 models |

## Setup

```bash
poetry install
cp .env.template .env   # set METACULUS_TOKEN and OPENROUTER_API_KEY
```

Required env vars:

- `METACULUS_TOKEN` — from https://www.metaculus.com/aib
- `OPENROUTER_API_KEY` — covers GPT-4o research and the three forecast models (OpenAI, Anthropic, Google)

## Run

```bash
poetry run python main.py --mode test_questions   # no publish
poetry run python main.py                         # AI tournament + minibench
poetry run python main.py --mode metaculus_cup
poetry run python main.py --mode postmortem
poetry run python -m unittest test_calibration.py
```

`--mode test_questions` does not publish, and exits with an error if any forecast had an empty research brief or fewer than 2 usable model answers. Tournament mode skips questions already forecasted. Each run restores the Brier tracker (`reports/postmortem.jsonl`), refreshes Metaculus resolutions, and writes `reports/brier_tracker.md`. GitHub Actions persist that JSONL as the `brier-tracker` artifact so α can adapt across tournament jobs.

Adaptive α stays at **1.2** until **5** binary questions have resolved, then picks the value in `[0.8, 1.8]` that would have minimized historical Brier.

## Models

Swap IDs in `llm_calls.py`. Per-model request settings (Gemini runs at low reasoning effort with a 300s timeout) live in `MODEL_SETTINGS` there.

- Research: `openrouter/openai/gpt-4o`
- Ensemble: GPT-4o, Claude Sonnet 4.6, Gemini 4 Hydrogen

The OpenRouter key is limited to the OpenAI, Anthropic and Google AI Studio providers, so pick models those providers serve. Check an ID with `curl https://openrouter.ai/api/v1/models/<id>/endpoints`.

Tournament IDs come from `forecasting-tools` (`MetaculusClient.CURRENT_*`), so bump that package each season to follow the current tournaments.
