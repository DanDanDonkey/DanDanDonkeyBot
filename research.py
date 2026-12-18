"""Research: AskNews (news) and web search with citations, then a brief.

Web search is the search model's own (native) search through OpenRouter, paid from the
OpenRouter credits; with PERPLEXITY_API_KEY set it is Perplexity instead. Both sources
run in parallel. If both come back empty, GDELT's free news index is the
fallback: headlines with dates and links, no article text. If that is empty too, the
question is skipped (NoResearch) so no model money is spent forecasting blind; the
tournament run picks it up again next time. The helper model turns their output into one brief with
numbered sources [S1], [S2], ... that the map's evidence fields can cite. The brief
gives facts and dates only, never a probability.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from datetime import datetime

import httpx

from forecasting_tools import MetaculusQuestion, clean_indents

import run_health
from llm_calls import (
    FALLBACK_PRICES,
    HELPER_MODEL,
    PERPLEXITY_MODEL,
    SEARCH_MODEL,
    _cost_from_response,
    _openrouter,
    chat,
    chat_json,
    check_budget,
    record_cost,
)

logger = logging.getLogger(__name__)

_ASKNEWS_CAP = 12_000
_WEB_CAP = 8_000
# The AskNews free tier allows about one call every 10 seconds, and each search makes
# two calls, so questions take turns.
_asknews_lock = asyncio.Lock()


class NoResearch(RuntimeError):
    """Every source came back empty: skip the question rather than forecast blind."""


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


_SEARCH_PROMPT = """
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
    """Source URLs, as Perplexity returns them directly or as OpenRouter relays them.

    The openai SDK parses OpenRouter's url_citation annotations into a typed
    `message.annotations` field (objects, not dicts), so read both shapes.
    """
    extra = getattr(resp, "model_extra", None) or {}
    urls = list(extra.get("citations") or [
        r.get("url") for r in (extra.get("search_results") or []) if isinstance(r, dict)
    ])
    if not urls and resp.choices:
        message = resp.choices[0].message
        annotations = getattr(message, "annotations", None) or (
            (getattr(message, "model_extra", None) or {}).get("annotations") or []
        )
        for a in annotations:
            if isinstance(a, dict):
                kind, cite = a.get("type"), a.get("url_citation") or {}
                url = cite.get("url") if isinstance(cite, dict) else None
            else:
                kind, cite = getattr(a, "type", None), getattr(a, "url_citation", None)
                url = getattr(cite, "url", None)
            if kind == "url_citation" and url:
                urls.append(url)
    return [u for u in urls if u]


async def _native_web_search(prompt: str) -> str:
    """The search model with its provider's built-in web search, through OpenRouter.

    engine "native" never falls back to Exa, which the Metaculus credits don't cover;
    without native search the model answers unsearched, and an answer with no
    citations is dropped.
    """
    check_budget()
    try:
        resp = await asyncio.wait_for(
            _openrouter().chat.completions.create(
                model=SEARCH_MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=3000,
                extra_body={
                    "plugins": [{"id": "web", "engine": "native"}],
                    "usage": {"include": True},
                },
            ),
            timeout=180,
        )
    except Exception as e:
        logger.warning(f"Web search via OpenRouter failed: {e}")
        return ""
    cost = _cost_from_response(SEARCH_MODEL, resp.usage)
    record_cost("research: web search", cost)
    text = (resp.choices[0].message.content or "") if resp.choices else ""
    urls = list(dict.fromkeys(_citations(resp)))
    tool_use = ((getattr(resp.usage, "model_extra", None) or {}).get("server_tool_use") or {}) if resp.usage else {}
    searches = tool_use.get("web_search_requests") if isinstance(tool_use, dict) else None
    logger.info(f"Web search: {searches if searches is not None else '?'} searches, {len(urls)} sources, ${cost:.3f}")
    if not urls:
        logger.warning("Web search returned no citations; treating it as no research")
        return ""
    text += "\n\nCitations:\n" + "\n".join(f"[{i}] {url}" for i, url in enumerate(urls, 1))
    return text[:_WEB_CAP]


async def fetch_web(question: MetaculusQuestion) -> str:
    """Perplexity with a personal key if there is one, otherwise native web search."""
    prompt = _SEARCH_PROMPT.format(
        question=question.question_text,
        criteria=question.resolution_criteria or "",
        today=datetime.now().strftime("%Y-%m-%d"),
    )
    key = os.environ.get("PERPLEXITY_API_KEY", "").strip()
    if not key:
        return await _native_web_search(prompt)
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
    return text[:_WEB_CAP]


###############################################################################
# GDELT (free fallback)
###############################################################################

_GDELT_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
_GDELT_MAX_ARTICLES = 30
# GDELT asks for at most one request every 5 seconds from a client.
_GDELT_GAP_S = 5.5
_gdelt_lock = asyncio.Lock()
_STOPWORDS = set(
    "a an and are as at be before by did do does for from has have how if in into is it "
    "its more next of on or than that the their there this to under until what when where "
    "which who will with within would after between during least most over per any".split()
)

_GDELT_QUERY_TASK = """
Write search queries for the GDELT news index to find recent news on this question.

Question: {question}

GDELT matches articles that contain every keyword in a query. Each query has 2 to 4
keywords; a multi-word name goes in double quotes, e.g. "Federal Reserve". No words
shorter than 3 letters, no operators other than quotes. The first query is the most
specific, the second broader.

Reply with JSON only: {{"queries": ["...", "..."]}}
"""


def _fallback_queries(text: str) -> list[str]:
    """Keyword queries without a model: the longest content words of the question."""
    words = [w for w in re.findall(r"[A-Za-z][A-Za-z0-9'-]{2,}", text) if w.lower() not in _STOPWORDS]
    seen: list[str] = []
    for w in words:
        if w.lower() not in (s.lower() for s in seen):
            seen.append(w)
    longest = sorted(seen, key=len, reverse=True)
    return [q for q in (" ".join(longest[:3]), " ".join(longest[:2])) if q]


async def _gdelt_queries(question: MetaculusQuestion) -> list[str]:
    data, _ = await chat_json(
        HELPER_MODEL,
        _GDELT_QUERY_TASK.format(question=question.question_text),
        step="research: gdelt query",
        max_tokens=300,
    )
    queries = [q.strip() for q in (data or {}).get("queries", []) if isinstance(q, str) and q.strip()]
    return queries[:2] or _fallback_queries(question.question_text)


async def _gdelt_search(client: httpx.AsyncClient, query: str) -> list[dict]:
    params = {
        "query": f"{query} sourcelang:english",
        "mode": "ArtList",
        "format": "json",
        "maxrecords": "50",
        "timespan": "3months",
        "sort": "DateDesc",
    }
    async with _gdelt_lock:
        try:
            resp = await client.get(_GDELT_URL, params=params)
        finally:
            await asyncio.sleep(_GDELT_GAP_S)
    # GDELT answers errors (bad query, rate limit) as plain text with status 200.
    try:
        data = json.loads(resp.text)
    except json.JSONDecodeError:
        logger.warning(f"GDELT refused {query!r}: {resp.text.strip()[:200]}")
        return []
    return [a for a in data.get("articles") or [] if a.get("url") and a.get("title")]


def _format_gdelt(articles: list[dict]) -> str:
    lines = []
    for a in articles[:_GDELT_MAX_ARTICLES]:
        seen = a.get("seendate", "")
        date = f"{seen[:4]}-{seen[4:6]}-{seen[6:8]}" if len(seen) >= 8 else "date unknown"
        lines.append(f"- {date} | {a.get('domain', '')} | {a['title'].strip()} | {a['url']}")
    return "\n".join(lines)


async def fetch_gdelt(question: MetaculusQuestion) -> str:
    """Recent headlines from GDELT. Free and keyless, but titles only, no article text."""
    try:
        queries = await _gdelt_queries(question)
        articles: dict[str, dict] = {}
        async with httpx.AsyncClient(timeout=30) as client:
            for query in queries:
                for a in await _gdelt_search(client, query):
                    articles.setdefault(a["url"], a)
                if len(articles) >= _GDELT_MAX_ARTICLES:
                    break
    except Exception as e:
        logger.warning(f"GDELT failed: {e}")
        return ""
    if not articles:
        logger.warning(f"GDELT found no articles for {queries}")
        return ""
    ordered = sorted(articles.values(), key=lambda a: a.get("seendate", ""), reverse=True)
    return f"Queries: {'; '.join(queries)}\n" + _format_gdelt(ordered)


async def probe_gdelt() -> int:
    """How many articles one fixed query returns, so a test run shows GDELT still answers."""
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            return len(await _gdelt_search(client, '"Federal Reserve" interest'))
    except Exception as e:
        logger.warning(f"GDELT probe failed: {e}")
        return 0


_BRIEF_TASK = """
Write a research brief for a forecaster from the material above.

Rules:
- Facts only, each with its date. No probabilities or predictions.
- Number every source you use as [S1], [S2], ... and list them at the end with title,
  outlet or site, date and URL.
- Put the most decision-relevant facts first.
- Note where sources disagree or where information looks stale.
- GDELT gives headlines only: report what a headline says, not what the article might add.

Sections:
### Latest developments
### Key numbers
### Past cases and base rates
### Upcoming events before resolution
### Sources
"""


async def run_research(question: MetaculusQuestion) -> str:
    asknews, web = await asyncio.gather(fetch_asknews(question), fetch_web(question))
    gdelt = "" if (asknews or web) else await fetch_gdelt(question)
    run_health.record_research(
        question.page_url, asknews=bool(asknews), web=bool(web), gdelt=bool(gdelt)
    )
    if not (asknews or web or gdelt):
        raise NoResearch(
            "AskNews, web search and GDELT all returned nothing; skipped so no model "
            "money is spent forecasting blind"
        )

    material = clean_indents(
        f"""
        ## Question
        {question.question_text}

        ## Resolution criteria
        {question.resolution_criteria or ""}

        Today: {datetime.now().strftime("%Y-%m-%d")}
        """
    )
    material += f"\n\n## AskNews articles\n{asknews or '(none)'}\n\n## Web search\n{web or '(none)'}\n"
    if gdelt:
        material += f"\n## GDELT headlines (fallback: titles only)\n{gdelt}\n"
    result = await chat(HELPER_MODEL, _BRIEF_TASK, shared=material, step="research: brief", max_tokens=2500)
    if result.text.strip():
        return result.text
    # If the helper fails, hand over the raw material rather than nothing.
    return material[:12_000]
