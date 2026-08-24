# DanDanDonkeyBot

LLM forecasting bot for the [Metaculus AI Forecasting Tournament](https://www.metaculus.com/aib/). Research is **GDELT headlines + Gemini**; forecasts are a **3-model OpenRouter ensemble**.

```
main.py          CLI (tournament / metaculus_cup / test_questions / postmortem)
bot.py           ForecastBot adapter
research.py      GDELT + Gemini (+ Metaculus community prior)
ensemble.py      3-model parallel forecast + log-odds aggregation
llm_calls.py     Model registry and reused OpenRouter clients
postmortem.py    JSONL prediction log + Brier stats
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
```

Tournament mode skips questions already forecasted. GitHub Actions (`.github/workflows/`) run the same commands on a schedule.

## Models

Swap IDs in `llm_calls.py`:

- Research: `openrouter/google/gemini-2.5-flash`
- Ensemble: GPT-4o, Claude Sonnet 4.6, Gemini 2.5 Flash
