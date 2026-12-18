"""Record whether each forecast had what it needed, so a degraded run can't look healthy.

Most fetchers and model calls catch their own errors and return "" so one failure
doesn't stop a tournament run. That also hides failures: a live test once published
a forecast with no research and one of three models timed out, and still passed.
Research and the map pipeline record here; main.py reports the problems and fails the
test mode when there are any.
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

MIN_MODELS = 2

_problems: list[str] = []
_warnings: list[str] = []


def reset() -> None:
    _problems.clear()
    _warnings.clear()


def record_research(url: str, *, asknews: bool, perplexity: bool, gdelt: bool = False) -> None:
    if not (asknews or perplexity or gdelt):
        _problems.append(f"{url}: no research (AskNews, Perplexity and GDELT all empty); skipped")
    elif gdelt:
        _problems.append(f"{url}: AskNews and Perplexity both empty; GDELT headlines only")
    elif not asknews:
        _warnings.append(f"{url}: no AskNews articles")
    elif not perplexity:
        _warnings.append(f"{url}: no Perplexity results")


def record_gdelt_probe(articles: int) -> None:
    if not articles:
        _warnings.append("GDELT fallback returned nothing for its test query")
    else:
        logger.info(f"GDELT fallback answered: {articles} articles for its test query")


def record_models(url: str, answered: int, total: int) -> None:
    if answered < MIN_MODELS:
        _problems.append(f"{url}: only {answered}/{total} models gave a usable forecast")
    elif answered < total:
        _warnings.append(f"{url}: {answered}/{total} models gave a usable forecast")


def problems() -> list[str]:
    return list(_problems)


def warnings() -> list[str]:
    return list(_warnings)


def log_summary() -> None:
    for w in _warnings:
        logger.warning(f"Health: {w}")
    for p in _problems:
        logger.error(f"Health: {p}")
    if not _problems and not _warnings:
        logger.info("Health: every forecast had research and all models answered")
