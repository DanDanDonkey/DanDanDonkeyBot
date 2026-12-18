"""Past cases from Wikipedia, so every assumption in a map can be matched to history.

1. The helper model names up to three reference classes and a Wikipedia search for each.
2. We fetch the top articles' text from the Wikipedia API (free, no key).
3. The helper pulls out concrete past cases with their outcomes and dates.

The cases feed the map (each input node lists the cases behind its number) and the
calibration check (does each assumption fit its cases, and does the map's answer fit
the plain base rate?).
"""
from __future__ import annotations

import asyncio
import logging

import requests
from forecasting_tools import MetaculusQuestion

from llm_calls import HELPER_MODEL, chat_json

logger = logging.getLogger(__name__)

WIKI_API = "https://en.wikipedia.org/w/api.php"
# Wikimedia asks automated clients to identify themselves.
USER_AGENT = "DanDanDonkeyBot/1.0 (forecasting bot; https://github.com/DanDanDonkey/DanDanDonkeyBot)"
_ARTICLES_PER_SEARCH = 2
_CHARS_PER_ARTICLE = 6000
MAX_CASES = 15


def _wiki_get(params: dict) -> dict:
    resp = requests.get(
        WIKI_API,
        params={**params, "format": "json", "formatversion": 2},
        headers={"User-Agent": USER_AGENT},
        timeout=20,
    )
    resp.raise_for_status()
    return resp.json()


def wiki_search(query: str, limit: int = _ARTICLES_PER_SEARCH) -> list[str]:
    data = _wiki_get({"action": "query", "list": "search", "srsearch": query, "srlimit": limit})
    return [hit["title"] for hit in data.get("query", {}).get("search", [])]


def wiki_extract(title: str, chars: int = _CHARS_PER_ARTICLE) -> str:
    data = _wiki_get({
        "action": "query", "prop": "extracts", "titles": title,
        "explaintext": 1, "exchars": chars, "redirects": 1,
    })
    pages = data.get("query", {}).get("pages", [])
    return pages[0].get("extract", "") if pages else ""


def _fetch_articles(searches: list[str]) -> list[tuple[str, str]]:
    seen: set[str] = set()
    articles = []
    for query in searches:
        try:
            titles = wiki_search(query)
        except Exception as e:
            logger.warning(f"Wikipedia search failed for {query!r}: {e}")
            continue
        for title in titles:
            if title in seen:
                continue
            seen.add(title)
            try:
                text = wiki_extract(title)
            except Exception as e:
                logger.warning(f"Wikipedia extract failed for {title!r}: {e}")
                continue
            if text:
                articles.append((title, text))
    return articles


_CLASSES_TASK = """
Name up to 3 reference classes for this question: groups of similar past events whose
outcomes tell us something about this one. For each, give a Wikipedia search query
likely to find an article that LISTS such past events (a "List of ..." article, a
history section, an election or event series).

Reply with JSON only:
```json
{"reference_classes": [{"name": "...", "why": "...", "search": "..."}]}
```
"""

_CASES_TASK = """
From the Wikipedia text above, extract up to {max_cases} concrete past cases that belong
to the reference classes. Only use cases the text actually describes; do not invent any.

For each case give its outcome in terms that matter for the question (did it happen,
how long did it take, how big was it). If the text gives enough to compute a simple base
rate for a reference class (for example "4 of 11 similar bills passed"), include it.

Reply with JSON only:
```json
{{"cases": [{{"name": "...", "year": "...", "reference_class": "...", "outcome": "...",
            "value": null, "source": "Wikipedia: <article title>"}}],
  "base_rates": [{{"reference_class": "...", "rate": "...", "basis": "..."}}]}}
```
"value" is a number when the outcome is a quantity, otherwise null.
"""


def _question_block(question: MetaculusQuestion, brief: str) -> str:
    return (
        f"## Question\n{question.question_text}\n\n"
        f"## Resolution criteria\n{question.resolution_criteria or ''}\n\n"
        f"## Research brief\n{brief[:6000]}\n"
    )


async def find_past_cases(question: MetaculusQuestion, brief: str) -> dict:
    """Returns {"reference_classes": [...], "cases": [...], "base_rates": [...]}."""
    empty = {"reference_classes": [], "cases": [], "base_rates": []}
    shared = _question_block(question, brief)
    classes, _ = await chat_json(HELPER_MODEL, _CLASSES_TASK, shared=shared, step="cases: classes", max_tokens=800)
    ref_classes = (classes or {}).get("reference_classes") or []
    searches = [c.get("search") for c in ref_classes if isinstance(c, dict) and c.get("search")][:3]
    if not searches:
        return empty

    articles = await asyncio.to_thread(_fetch_articles, searches)
    if not articles:
        return {**empty, "reference_classes": ref_classes}

    text = "\n\n".join(f"### Wikipedia: {title}\n{body}" for title, body in articles)
    shared_cases = shared + "\n## Reference classes\n" + "\n".join(
        f"- {c.get('name')}: {c.get('why', '')}" for c in ref_classes if isinstance(c, dict)
    ) + f"\n\n## Wikipedia text\n{text}\n"
    data, _ = await chat_json(
        HELPER_MODEL,
        _CASES_TASK.format(max_cases=MAX_CASES),
        shared=shared_cases,
        step="cases: extract",
        max_tokens=2500,
    )
    data = data or {}
    cases = [c for c in (data.get("cases") or []) if isinstance(c, dict)][:MAX_CASES]
    base_rates = [b for b in (data.get("base_rates") or []) if isinstance(b, dict)]
    logger.info(f"Past cases for {question.page_url}: {len(cases)} cases from {len(articles)} articles")
    return {"reference_classes": ref_classes, "cases": cases, "base_rates": base_rates}


def format_cases(past: dict) -> str:
    cases = past.get("cases") or []
    if not cases:
        return "(No past cases found on Wikipedia.)"
    lines = []
    for c in cases:
        value = f", value {c['value']}" if c.get("value") is not None else ""
        lines.append(
            f"- {c.get('name', '?')} ({c.get('year', '?')}; {c.get('reference_class', '')}): "
            f"{c.get('outcome', '')}{value} [{c.get('source', 'Wikipedia')}]"
        )
    for b in past.get("base_rates") or []:
        lines.append(f"- Base rate, {b.get('reference_class', '')}: {b.get('rate', '')} ({b.get('basis', '')})")
    return "\n".join(lines)
