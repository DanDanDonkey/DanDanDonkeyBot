import logging
import os
from typing import Optional

from forecasting_tools import GeneralLlm

logger = logging.getLogger(__name__)

###############################################################################
# CONSTANTS
###############################################################################

EXTREMIZATION_ALPHA = 1.2
COMMUNITY_WEIGHT_DEFAULT = 0.40
COMMUNITY_WEIGHT_ECON = 0.55

MAX_TOKENS_RESEARCH = 1500
MAX_TOKENS_FORECAST = 3000

_EXTERNAL_DATA_CAP = 6000
_GDELT_CAP = 1500
_SONAR_CAP = 4000

###############################################################################
# MODEL REGISTRY
###############################################################################

RESEARCH_MODEL = "openrouter/openai/gpt-4o"
PARSER_MODEL = "openrouter/openai/gpt-4o"

ENSEMBLE_MODELS = {
    "GPT-4o": "openrouter/openai/gpt-4o",
    "Claude-Sonnet": "openrouter/anthropic/claude-sonnet-4.6",
    "Gemini": "openrouter/google/gemini-4-hydrogen",
}

# Per-model request settings. Gemini 4 Hydrogen is a reasoning model: at its default
# effort it used the whole 180s timeout without answering, so ask for low effort
# (OpenRouter's "reasoning" request field) and allow it longer.
MODEL_SETTINGS: dict[str, dict] = {
    "openrouter/google/gemini-4-hydrogen": {
        "timeout": 300,
        "extra_body": {"reasoning": {"effort": "low"}},
    },
}

_llm_cache: dict[str, GeneralLlm] = {}


def require_openrouter_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is required. Copy .env.template to .env and set it."
        )
    return key


def get_cached_llm(
    model_id: str,
    temperature: float = 0.3,
    timeout: int = 180,
    max_tokens: int = MAX_TOKENS_FORECAST,
    allowed_tries: int = 2,
) -> GeneralLlm:
    require_openrouter_key()
    settings = dict(MODEL_SETTINGS.get(model_id, {}))
    timeout = max(timeout, settings.pop("timeout", timeout))
    cache_key = f"{model_id}|{temperature}|{timeout}|{max_tokens}|{allowed_tries}"
    llm = _llm_cache.get(cache_key)
    if llm is None:
        llm = GeneralLlm(
            model=model_id,
            temperature=temperature,
            timeout=timeout,
            allowed_tries=allowed_tries,
            max_tokens=max_tokens,
            **settings,
        )
        _llm_cache[cache_key] = llm
    return llm


def get_researcher_llm() -> GeneralLlm:
    return get_cached_llm(
        RESEARCH_MODEL,
        temperature=0.2,
        timeout=120,
        max_tokens=MAX_TOKENS_RESEARCH,
    )


def get_parser_llm() -> GeneralLlm:
    return get_cached_llm(
        PARSER_MODEL,
        temperature=0.1,
        timeout=120,
        max_tokens=MAX_TOKENS_FORECAST,
    )


def get_default_forecast_llm() -> GeneralLlm:
    return get_cached_llm(ENSEMBLE_MODELS["Claude-Sonnet"])


async def call_model(
    model_id: str,
    prompt: str,
    temperature: float = 0.3,
    max_tokens: int = MAX_TOKENS_FORECAST,
) -> str:
    try:
        llm = get_cached_llm(model_id, temperature=temperature, max_tokens=max_tokens)
        return await llm.invoke(prompt)
    except Exception as e:
        logger.warning(f"Model {model_id} failed: {e}")
        return ""
