import asyncio
import logging
import threading
import time
from typing import Optional

import requests
from forecasting_tools import GeneralLlm, MetaculusQuestion, clean_indents

import run_health
from llm_calls import (
    _EXTERNAL_DATA_CAP,
    _GDELT_CAP,
    _SONAR_CAP,
    get_researcher_llm,
)

logger = logging.getLogger(__name__)

_GDELT_MIN_INTERVAL = 5.2
_gdelt_lock = threading.Lock()
_gdelt_last_call = 0.0

_RESEARCH_PROMPT = """
You are a research assistant to a superforecaster. You have no live web access, so rely on
what you know and say clearly when your knowledge may be out of date. Write a concise research
brief covering BOTH the outside view and inside view.

## Question
{question_text}

## Resolution Criteria
{resolution_criteria}

{fine_print}

## Your Task
Produce a brief with EXACTLY these sections:

### OUTSIDE VIEW (Base rates & reference classes)
- Historical base rate for events like this
- Reference class this question belongs to
- Analogous past situations

### INSIDE VIEW (Specific current evidence)
- Recent developments affecting this question
- Key causal factors driving the outcome
- Upcoming events or deadlines that matter

### KEY UNCERTAINTIES
- 2-3 biggest unknowns that could swing the outcome
- Where outside view and inside view disagree

### SYNTHESIS
- Brief overall assessment integrating both views
- Do NOT give a probability

Be concise. Name sources where you know them.
"""


def extract_community_float(question: MetaculusQuestion) -> Optional[float]:
    # forecasting-tools names this field community_prediction_at_access_time.
    # It is None when Metaculus hides the community forecast (e.g. bot-only tournaments).
    cp = getattr(question, "community_prediction_at_access_time", None)
    return float(cp) if isinstance(cp, (int, float)) else None


def fetch_metaculus_community(question: MetaculusQuestion) -> str:
    cp = extract_community_float(question)
    if cp is not None:
        return f"**Metaculus Community Prediction:** {cp * 100:.1f}%"
    return ""


def fetch_gdelt_articles(query_text: str, max_articles: int = 8) -> str:
    global _gdelt_last_call
    try:
        clean_query = query_text[:80].replace('"', "").replace("'", "")
        params = {
            "query": clean_query,
            "mode": "ArtList",
            "maxrecords": str(max_articles),
            "format": "json",
            "sort": "DateDesc",
        }
        resp = None
        with _gdelt_lock:
            wait = _GDELT_MIN_INTERVAL - (time.monotonic() - _gdelt_last_call)
            if wait > 0:
                time.sleep(wait)
            for attempt in range(2):
                resp = requests.get(
                    "https://api.gdeltproject.org/api/v2/doc/doc",
                    params=params,
                    timeout=15,
                )
                _gdelt_last_call = time.monotonic()
                if resp.status_code != 429:
                    break
                logger.warning("GDELT rate-limited; retrying after 5s")
                time.sleep(_GDELT_MIN_INTERVAL)
        if resp is None or resp.status_code != 200:
            if resp is not None:
                logger.warning(f"GDELT HTTP {resp.status_code}")
            return ""
        content_type = resp.headers.get("Content-Type", "")
        if "json" not in content_type and "javascript" not in content_type:
            return ""
        articles = resp.json().get("articles", [])
        if not articles:
            return ""
        lines = []
        for article in articles[:max_articles]:
            title = article.get("title", "No title")
            source = article.get("domain", "Unknown")
            date = article.get("seendate", "Unknown")[:10]
            lines.append(f"  - {title} ({source}, {date})")
        return "**Recent News (GDELT):**\n" + "\n".join(lines)
    except Exception as e:
        logger.warning(f"GDELT fetch failed: {e}")
        return ""


async def fetch_web_research(question: MetaculusQuestion, researcher_llm: GeneralLlm) -> str:
    prompt = clean_indents(
        _RESEARCH_PROMPT.format(
            question_text=question.question_text,
            resolution_criteria=question.resolution_criteria or "",
            fine_print=question.fine_print or "",
        )
    )
    try:
        result = await researcher_llm.invoke(prompt)
        return f"**Background (model knowledge, no live web search):**\n{result}" if result else ""
    except Exception as e:
        logger.warning(f"Web research fetch failed: {e}")
        return ""


async def run_research(
    question: MetaculusQuestion,
    researcher_llm: GeneralLlm | None = None,
) -> str:
    researcher = researcher_llm or get_researcher_llm()

    gdelt_raw, web_raw = await asyncio.gather(
        asyncio.to_thread(fetch_gdelt_articles, question.question_text),
        fetch_web_research(question, researcher),
        return_exceptions=True,
    )

    if isinstance(gdelt_raw, Exception):
        logger.warning(f"GDELT task failed: {gdelt_raw}")
        gdelt_raw = ""
    if isinstance(web_raw, Exception):
        logger.warning(f"Web research task failed: {web_raw}")
        web_raw = ""

    gdelt_data = (gdelt_raw or "")[:_GDELT_CAP]
    web_data = (web_raw or "")[:_SONAR_CAP]
    community = fetch_metaculus_community(question)

    parts = [part for part in (community, gdelt_data, web_data) if part]
    brief = "\n\n".join(parts) if parts else "(No research retrieved.)"
    if len(brief) > _EXTERNAL_DATA_CAP:
        brief = brief[:_EXTERNAL_DATA_CAP] + "\n[...truncated for length]"

    logger.info(
        f"Research for {question.page_url}: {len(brief)} chars "
        f"(gdelt={bool(gdelt_data)}, web={bool(web_data)}, community={bool(community)})"
    )
    run_health.record_research(
        question.page_url, brief=bool(web_data), gdelt=bool(gdelt_data)
    )
    return brief
