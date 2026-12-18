"""Research: AskNews (news) and Perplexity (web search with citations), then a brief.

Both sources run in parallel. The helper model turns their output into one brief with
numbered sources [S1], [S2], ... that the map's evidence fields can cite. The brief
gives facts and dates only, never a probability.
"""
from __future__ import annotations

import asyncio
import logging
import os
from datetime import datetime

from forecasting_tools import MetaculusQuestion, clean_indents

import run_health
from llm_calls import (
    FALLBACK_PRICES,
    HELPER_MODEL,
    PERPLEXITY_MODEL,
    PERPLEXITY_OPENROUTER_MODEL,
    _cost_from_response,
    _openrouter,
    chat,
    check_budget,
    record_cost,
)

logger = logging.getLogger(__name__)

_ASKNEWS_CAP = 12_000
_PERPLEXITY_CAP = 8_000
# The AskNews free tier allows about one call every 10 seconds, and each search makes
# two calls, so questions take turns.
_asknews_lock = asyncio.Lock()


def _asknews_env() -> bool:
    """Accept either secret name; forecasting-tools reads ASKNEWS_SECRET."""
    if not os.environ.get("ASKNEWS_SECRET") and os.environ.get("ASKNEWS_CLIENT_SECRET"):
        os.environ["ASKNEWS_SECRET"] = os.environ["ASKNEWS_CLIENT_SECRET"]
    has_oauth = os.environ.get("ASKNEWS_CLIENT_ID") and os.environ.get("ASKNEWS_SECRET")
    return bool(has_oauth or os.environ.get("ASKNEWS_API_KEY"))


async def fetch_asknews(question: MetaculusQuestion) -> str:
    if not _asknews_env():
        logger.warning("AskNews keys not set; skipping AskNews")
        return ""
    from forecasting_tools import AskNewsSearcher

    try:
        async with _asknews_lock:
            text = await AskNewsSearcher().get_formatted_news_async(question.question_text)
        return text[:_ASKNEWS_CAP]
    except Exception as e:
        logger.warning(f"AskNews failed: {e}")
        return ""


_PERPLEXITY_PROMPT = """
I am forecasting this question and need the facts, not a forecast.

Question: {question}
Resolution criteria: {criteria}
Today: {today}

Find:
1. The most recent developments, with dates.
2. Hard numbers and their current values (polls, prices, counts, deadlines).
3. Similar past cases and how they turned out (base rates).
4. Scheduled events before the resolution date that could decide it.

Give dates for everything. Do not give a probability.
"""


def _citations(resp) -> list[str]:
    """Source URLs, as Perplexity returns them directly or as OpenRouter relays them."""
    extra = getattr(resp, "model_extra", None) or {}
    urls = extra.get("citations") or [
        r.get("url") for r in (extra.get("search_results") or []) if isinstance(r, dict)
    ]
    if not urls and resp.choices:
        message_extra = getattr(resp.choices[0].message, "model_extra", None) or {}
        for a in message_extra.get("annotations") or []:
            if isinstance(a, dict) and a.get("type") == "url_citation":
                urls.append((a.get("url_citation") or {}).get("url"))
    return [u for u in urls if u]


async def _perplexity_via_openrouter(prompt: str) -> str:
    """Perplexity Sonar through OpenRouter, for when there is no direct Perplexity key."""
    check_budget()
    try:
        resp = await asyncio.wait_for(
            _openrouter().chat.completions.create(
                model=PERPLEXITY_OPENROUTER_MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=2000,
                extra_body={"usage": {"include": True}},
            ),
            timeout=120,
        )
    except Exception as e:
        logger.warning(
            f"Perplexity via OpenRouter failed: {e}. If OpenRouter refused the provider, "
            "allow Perplexity in the OpenRouter key's provider settings."
        )
        return ""
    record_cost("research: perplexity", _cost_from_response(PERPLEXITY_OPENROUTER_MODEL, resp.usage))
    text = (resp.choices[0].message.content or "") if resp.choices else ""
    urls = _citations(resp)
    if text and urls:
        text += "\n\nCitations:\n" + "\n".join(f"[{i}] {url}" for i, url in enumerate(urls, 1))
    return text[:_PERPLEXITY_CAP]


async def fetch_perplexity(question: MetaculusQuestion) -> str:
    """Perplexity with its own key if there is one, otherwise through OpenRouter."""
    prompt = _PERPLEXITY_PROMPT.format(
        question=question.question_text,
        criteria=question.resolution_criteria or "",
        today=datetime.now().strftime("%Y-%m-%d"),
    )
    key = os.environ.get("PERPLEXITY_API_KEY", "").strip()
    if not key:
        return await _perplexity_via_openrouter(prompt)
    from openai import AsyncOpenAI

    check_budget()
    try:
        client = AsyncOpenAI(base_url="https://api.perplexity.ai", api_key=key, max_retries=1)
        resp = await asyncio.wait_for(
            client.chat.completions.create(
                model=PERPLEXITY_MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=2000,
            ),
            timeout=120,
        )
    except Exception as e:
        logger.warning(f"Perplexity failed: {e}")
        return ""

    usage = resp.usage
    extra = (getattr(usage, "model_extra", None) or {}) if usage else {}
    cost_info = extra.get("cost")
    if isinstance(cost_info, dict) and isinstance(cost_info.get("total_cost"), (int, float)):
        cost = float(cost_info["total_cost"])
    else:
        price_in, price_out = FALLBACK_PRICES["sonar"]
        tokens_in = getattr(usage, "prompt_tokens", 0) or 0
        tokens_out = getattr(usage, "completion_tokens", 0) or 0
        cost = (tokens_in * price_in + tokens_out * price_out) / 1e6 + 0.008  # + request fee
    record_cost("research: perplexity", cost)

    text = resp.choices[0].message.content or ""
    citations = _citations(resp)
    if citations:
        text += "\n\nCitations:\n" + "\n".join(f"[{i}] {url}" for i, url in enumerate(citations, 1))
    return text[:_PERPLEXITY_CAP]


_BRIEF_TASK = """
Write a research brief for a forecaster from the material above.

Rules:
- Facts only, each with its date. No probabilities or predictions.
- Number every source you use as [S1], [S2], ... and list them at the end with title,
  outlet or site, date and URL.
- Put the most decision-relevant facts first.
- Note where sources disagree or where information looks stale.

Sections:
### Latest developments
### Key numbers
### Past cases and base rates
### Upcoming events before resolution
### Sources
"""


async def run_research(question: MetaculusQuestion) -> str:
    asknews, perplexity = await asyncio.gather(
        fetch_asknews(question), fetch_perplexity(question)
    )
    run_health.record_research(
        question.page_url, asknews=bool(asknews), perplexity=bool(perplexity)
    )
    if not asknews and not perplexity:
        return "(No research retrieved: AskNews and Perplexity both returned nothing.)"

    material = clean_indents(
        f"""
        ## Question
        {question.question_text}

        ## Resolution criteria
        {question.resolution_criteria or ""}

        Today: {datetime.now().strftime("%Y-%m-%d")}
        """
    )
    material += f"\n\n## AskNews articles\n{asknews or '(none)'}\n\n## Perplexity search\n{perplexity or '(none)'}\n"
    result = await chat(HELPER_MODEL, _BRIEF_TASK, shared=material, step="research: brief", max_tokens=2500)
    if result.text.strip():
        return result.text
    # If the helper fails, hand over the raw material rather than nothing.
    return material[:12_000]
