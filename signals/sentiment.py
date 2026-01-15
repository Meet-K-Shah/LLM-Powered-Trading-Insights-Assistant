import json
import logging
import re
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Dict, List

import requests

from utils import atomic_write_json, match_tickers_in_text

logger = logging.getLogger("sentiment_signals")

NEWS_JSON_FILE_NAME = "news_headlines.json"

SENTIMENT_CACHE: Dict[str, dict] = {}
CACHE_LOCK = Lock()

_HTTP_SESSION = requests.Session()

_POSITIVE_PATTERN = re.compile(
    r"\b(?:rises?|beats?|strong|gains?|upgrades?|success|achieves?|surges?|rally|rallies|record|profit|growth|bullish)\b",
    re.IGNORECASE,
)
_NEGATIVE_PATTERN = re.compile(
    r"\b(?:falls?|misses?|weak|losses?|downgrades?|struggles?|cuts?|drops?|plunges?|slumps?|decline|lawsuit|bearish)\b",
    re.IGNORECASE,
)


def analyze_sentiment(title: str) -> float:
    """Word-boundary financial sentiment score from a headline."""
    if not title:
        return 0.0
    pos = len(_POSITIVE_PATTERN.findall(title))
    neg = len(_NEGATIVE_PATTERN.findall(title))
    return float(pos - neg)


def _score_articles_into_cache(articles: list[dict], tickers: List[str]) -> Dict[str, dict]:
    """Score articles per matched ticker and update the thread-safe cache."""
    new_cache: Dict[str, dict] = {}
    now_iso = datetime.now().isoformat()

    for article in articles:
        title = article.get("title") or ""
        matched_tickers = match_tickers_in_text(title, tickers)
        if not matched_tickers:
            continue

        score = analyze_sentiment(title)
        for target_ticker in matched_tickers:
            entry = new_cache.setdefault(
                target_ticker,
                {"total_score": 0.0, "count": 0, "last_updated": now_iso},
            )
            entry["total_score"] += score
            entry["count"] += 1

    for entry in new_cache.values():
        entry["average_score"] = (
            entry["total_score"] / entry["count"] if entry["count"] > 0 else 0.0
        )

    with CACHE_LOCK:
        SENTIMENT_CACHE.clear()
        SENTIMENT_CACHE.update(new_cache)

    return new_cache


def load_cached_news_sentiment(tickers: List[str], data_dir: str) -> None:
    """Populate SENTIMENT_CACHE from existing news_headlines.json on startup/fallback."""
    news_json_file = Path(data_dir) / NEWS_JSON_FILE_NAME
    if not news_json_file.exists() or news_json_file.stat().st_size == 0:
        return
    try:
        with open(news_json_file, "r", encoding="utf-8") as f:
            articles = json.load(f)
        if isinstance(articles, list) and articles:
            loaded = _score_articles_into_cache(articles, tickers)
            logger.info(
                f"Sentiment: Hydrated cache from disk for {len(loaded)} tickers ({len(articles)} articles)."
            )
    except Exception as e:
        logger.warning(f"Sentiment: Could not hydrate cache from {news_json_file}: {e}")


def fetch_news_and_analyze(tickers: List[str], api_url: str, api_key: str, data_dir: str):
    """
    Fetches financially-relevant news headlines, saves them atomically,
    and updates the sentiment cache. Falls back to cached disk headlines on failure.
    """
    news_json_file = Path(data_dir) / NEWS_JSON_FILE_NAME

    if not api_key or api_key == "YOUR_NEWS_API_KEY":
        logger.warning("Sentiment: Skipping fetch. NEWS_API_KEY not configured. Please update .env.")
        load_cached_news_sentiment(tickers, data_dir)
        return

    financial_keywords = (
        "(stock OR earnings OR finance OR market OR analyst OR dividend OR shares OR equity OR financial)"
    )
    ticker_query = f"({' OR '.join(t.lstrip('^') for t in tickers)})"
    smart_query = f"{ticker_query} AND {financial_keywords}"

    headers = {"X-Api-Key": api_key}
    params = {
        "q": smart_query,
        "language": "en",
        "sortBy": "publishedAt",
        "pageSize": 100,
    }

    logger.info(f"Sentiment: Fetching relevant financial news with query: {smart_query}...")

    try:
        response = _HTTP_SESSION.get(api_url, headers=headers, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()

        if data.get("status") == "error":
            logger.error(f"Sentiment API Error: {data.get('message')}")
            load_cached_news_sentiment(tickers, data_dir)
            return

        articles = data.get("articles", [])
        if articles:
            if atomic_write_json(articles, news_json_file, indent=2):
                logger.info(f"Sentiment: Successfully saved {len(articles)} headlines to {news_json_file}")
            new_cache = _score_articles_into_cache(articles, tickers)
            logger.info(f"Sentiment: Successfully processed news for {len(new_cache)} tickers.")
        else:
            logger.info("Sentiment: No relevant financial news found in this cycle.")

    except requests.exceptions.RequestException as e:
        logger.error(f"Sentiment API Call failed: {e}")
        load_cached_news_sentiment(tickers, data_dir)


def compute_signals(ticker: str) -> tuple[list[str], dict]:
    """Generates alerts based on the latest data in SENTIMENT_CACHE."""
    alerts: list[str] = []
    indicators: dict = {}

    with CACHE_LOCK:
        data = SENTIMENT_CACHE.get(ticker)

    if data and data["count"] > 0:
        score = data["average_score"]
        if score > 0.5:
            alerts.append(f"Strong Positive News: Average sentiment score ({score:.2f}).")
        elif score < -0.5:
            alerts.append(
                f"Strong Negative News: Average sentiment score ({score:.2f}). Caution advised."
            )
        elif data["count"] >= 5:
            alerts.append(f"High News Volume: {data['count']} recent headlines detected.")

    return alerts, indicators
