"""Model registry, OpenRouter calls, cost tracking and the spending cap.

Every model call goes through `chat`, which:
- puts the shared context (question, research, past cases, map) first so providers can
  cache it, and marks it for Anthropic's cache explicitly
- records what each call cost, as reported by OpenRouter
- refuses to start a call once the run or the current question is over budget
"""
from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import os
import re
from dataclasses import dataclass, field

from forecasting_tools import GeneralLlm

logger = logging.getLogger(__name__)

###############################################################################
# MODELS (mid-tier models from two labs, a cheap helper for routine steps)
#
# The Metaculus OpenRouter key allows only OpenAI, Anthropic and Google, and its Google
# route hit a free-tier limit of 20 requests a day, so Gemini is left out.
###############################################################################

# Drafts the map, merges critiques, answers calibration flags, writes postmortems.
MAP_MODEL = "anthropic/claude-sonnet-5.5"
# Critique the drafted map's structure.
CRITIC_MODELS = {
    "GPT-6.2 Sol": "openai/gpt-6.2-sol",
}
# Each fills in its own values for the shared map, then debates contested nodes.
DEBATE_MODELS = {
    "Claude Sonnet 5.5": MAP_MODEL,
    "GPT-6.2 Sol": "openai/gpt-6.2-sol",
}
# Routine reading and formatting: research brief, Wikipedia cases, calibration checks.
HELPER_MODEL = "anthropic/claude-haiku-5.5"
# First try at fixing a map that failed validation (usually one bad formula or id).
REPAIR_MODEL = HELPER_MODEL
# Web search: this model with its provider's own (native) search, through OpenRouter.
# Metaculus's credits cover native search but not OpenRouter's Exa engine.
SEARCH_MODEL = HELPER_MODEL
# Perplexity, used instead only if PERPLEXITY_API_KEY is set (a personal, paid key).
PERPLEXITY_MODEL = "sonar"

# Per-model request settings.
MODEL_SETTINGS: dict[str, dict] = {
    "anthropic/claude-sonnet-5.5": {"reasoning": {"effort": "medium"}},
    "openai/gpt-6.2-sol": {"reasoning": {"effort": "medium"}},
}

# Used only when a response carries no cost: $ per million tokens (input, output).
FALLBACK_PRICES = {
    "anthropic/claude-sonnet-5.5": (2.0, 10.0),
    "openai/gpt-6.2-sol": (2.0, 10.0),
    "anthropic/claude-haiku-5.5": (0.1, 0.5),
    "sonar": (1.0, 1.0),
}

def log_key_credit() -> dict | None:
    """Log what is left on the OpenRouter key (for a Metaculus key, the donated credit)."""
    import httpx

    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        return None
    try:
        resp = httpx.get(
            "https://openrouter.ai/api/v1/key",
            headers={"Authorization": f"Bearer {key}"},
            timeout=20,
        )
        data = resp.json().get("data") or {}
    except Exception as e:
        logger.warning(f"Could not read the OpenRouter key's credit: {e}")
        return None
    limit, left = data.get("limit"), data.get("limit_remaining")
    if isinstance(limit, (int, float)) and isinstance(left, (int, float)):
        logger.info(f"OpenRouter key credit: ${left:.2f} left of ${limit:.2f}")
    else:
        logger.info(f"OpenRouter key has no credit limit; used ${float(data.get('usage') or 0):.2f} so far")
    return data


###############################################################################
# BUDGET
###############################################################################

RUN_BUDGET_USD = float(os.environ.get("RUN_BUDGET_USD") or 5)
QUESTION_BUDGET_USD = float(os.environ.get("QUESTION_BUDGET_USD") or 1.5)


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class CostTracker:
    label: str
    limit: float
    spent: float = 0.0
    calls: int = 0
    by_step: dict[str, float] = field(default_factory=dict)

    def add(self, step: str, amount: float) -> None:
        self.spent += amount
        self.calls += 1
        self.by_step[step] = self.by_step.get(step, 0.0) + amount

    def check(self) -> None:
        if self.spent >= self.limit:
            raise BudgetExceeded(
                f"{self.label} spent ${self.spent:.2f}, over its ${self.limit:.2f} cap"
            )


RUN_COSTS = CostTracker("this run", RUN_BUDGET_USD)
_question_costs: contextvars.ContextVar[CostTracker | None] = contextvars.ContextVar(
    "question_costs", default=None
)


def start_question_budget(label: str) -> CostTracker:
    """Track one question's spending. Call inside the task that forecasts it."""
    tracker = CostTracker(label, QUESTION_BUDGET_USD)
    _question_costs.set(tracker)
    return tracker


def current_question_costs() -> CostTracker | None:
    return _question_costs.get()


def check_budget() -> None:
    RUN_COSTS.check()
    q = _question_costs.get()
    if q is not None:
        q.check()


def record_cost(step: str, amount: float) -> None:
    RUN_COSTS.add(step, amount)
    q = _question_costs.get()
    if q is not None:
        q.add(step, amount)


###############################################################################
# CLIENTS
###############################################################################

def require_openrouter_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is required. Copy .env.template to .env and set it."
        )
    return key


_client = None


def _openrouter():
    global _client
    if _client is None:
        from openai import AsyncOpenAI

        _client = AsyncOpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=require_openrouter_key(),
            max_retries=1,
        )
    return _client


def get_cached_llm(model_id: str, temperature: float = 0.3) -> GeneralLlm:
    """A forecasting-tools LLM, only for ForecastBot internals that insist on one."""
    return GeneralLlm(model=f"openrouter/{model_id}", temperature=temperature, timeout=180)


###############################################################################
# CALLS
###############################################################################

@dataclass
class LlmResult:
    text: str
    model: str
    cost: float


def _cost_from_response(model: str, usage) -> float:
    """What the call cost, wherever it is billed.

    With a provider key added to OpenRouter (BYOK), OpenRouter's "cost" is only its
    own fee, often 0; the provider bills the rest to that key, and OpenRouter reports
    it as cost_details.upstream_inference_cost. Both count against the budget.
    """
    if usage is None:
        return 0.0
    extra = getattr(usage, "model_extra", None) or {}
    cost = extra.get("cost")
    details = extra.get("cost_details") or {}
    upstream = details.get("upstream_inference_cost") if isinstance(details, dict) else None
    if extra.get("is_byok"):
        if isinstance(upstream, (int, float)):
            return float(cost or 0) + float(upstream)
    elif isinstance(cost, (int, float)):
        return float(cost)
    price_in, price_out = FALLBACK_PRICES.get(model, (2.0, 10.0))
    return (
        (getattr(usage, "prompt_tokens", 0) or 0) * price_in
        + (getattr(usage, "completion_tokens", 0) or 0) * price_out
    ) / 1e6


def build_messages(model: str, shared: str, task: str, system: str | None = None) -> list[dict]:
    """Shared context first (cacheable), then the task-specific instructions."""
    content: list[dict] = []
    if shared:
        shared_part: dict = {"type": "text", "text": shared}
        if model.startswith("anthropic/") and len(shared) > 4000:
            shared_part["cache_control"] = {"type": "ephemeral"}
        content.append(shared_part)
    content.append({"type": "text", "text": task})
    messages: list[dict] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": content})
    return messages


async def chat(
    model: str,
    task: str,
    *,
    shared: str = "",
    step: str,
    system: str | None = None,
    max_tokens: int = 4000,
    temperature: float = 0.3,
    attempts: int = 2,
) -> LlmResult:
    """One OpenRouter call. Raises BudgetExceeded; returns empty text if the model fails."""
    settings = MODEL_SETTINGS.get(model, {})
    timeout = settings.get("timeout", 180)
    extra_body: dict = {"usage": {"include": True}}
    if "reasoning" in settings:
        extra_body["reasoning"] = settings["reasoning"]
    messages = build_messages(model, shared, task, system)
    empty_from_length = False

    for attempt in range(attempts):
        check_budget()
        if attempt and empty_from_length:
            max_tokens *= 2  # the model spent its whole allowance reasoning; give it room
        try:
            resp = await asyncio.wait_for(
                _openrouter().chat.completions.create(
                    model=model,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    extra_body=extra_body,
                ),
                timeout=timeout,
            )
        except Exception as e:
            logger.warning(f"{step}: {model} failed (attempt {attempt + 1}): {e}")
            await asyncio.sleep(2 * (attempt + 1))
            continue
        cost = _cost_from_response(model, resp.usage)
        record_cost(step, cost)
        text = (resp.choices[0].message.content or "") if resp.choices else ""
        if text.strip():
            return LlmResult(text=text, model=model, cost=cost)
        finish = resp.choices[0].finish_reason if resp.choices else None
        empty_from_length = finish == "length"
        logger.warning(f"{step}: {model} returned no text (attempt {attempt + 1}, finish reason {finish})")
    return LlmResult(text="", model=model, cost=0.0)


###############################################################################
# JSON FROM MODEL OUTPUT
###############################################################################

_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def extract_json(text: str) -> dict | None:
    """The last JSON object in a reply: a ```json block if there is one, else the outer braces."""
    if not text:
        return None
    candidates = _FENCE.findall(text)
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.insert(0, text[start : end + 1])
    for raw in reversed(candidates):
        for attempt in (raw, re.sub(r",\s*([}\]])", r"\1", raw)):  # tolerate trailing commas
            try:
                value = json.loads(attempt)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                return value
    return None


async def chat_json(
    model: str, task: str, *, shared: str = "", step: str, **kwargs
) -> tuple[dict | None, LlmResult]:
    """Call a model and parse a JSON object from its reply; ask once more if parsing fails."""
    result = await chat(model, task, shared=shared, step=step, **kwargs)
    data = extract_json(result.text)
    if data is None and result.text.strip():
        retry_task = (
            task
            + "\n\nYour previous reply could not be parsed as JSON. Reply again with only "
            "one valid JSON object in a ```json block."
        )
        result = await chat(model, retry_task, shared=shared, step=f"{step} (retry)", **kwargs)
        data = extract_json(result.text)
    return data, result
