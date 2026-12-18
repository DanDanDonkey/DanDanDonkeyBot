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

## Setup

```bash
poetry install
cp .env.template .env   # set METACULUS_TOKEN and OPENROUTER_API_KEY
```

Required env vars:

- `METACULUS_TOKEN` — from https://www.metaculus.com/aib
- `OPENROUTER_API_KEY` — covers Gemini research and the three forecast models (OpenAI, Anthropic, Google)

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
