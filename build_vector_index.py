#!/usr/bin/env python3
"""
build_vector_index.py — Optimized RAG Indexer

Optimizations:
- Caches SentenceTransformer model in memory across rebuild cycles.
- Fingerprints source files (CSVs, news_headlines.json, live_alerts.json) to skip
  redundant rebuilds when no new data has arrived.
- Uses vectorized/itertuples chunk generation instead of slow df.iterrows().
- Balances MAX_CHUNKS evenly across all tickers (keeping newest 30m bars) and
  always preserves Daily summaries, News headlines, and Live Alert/Indicator snapshots.
- Uses normalized embeddings with FAISS IndexFlatIP (cosine similarity) and atomic swaps.
"""

import json
import logging
import os
import signal
import threading
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import pandas_ta as ta
import torch  # Import torch before faiss on macOS to prevent libomp SIGSEGV
import faiss
from sentence_transformers import SentenceTransformer

from config import cfg
from utils import (
    EASTERN_TZ,
    atomic_write_json,
    load_embedding_model,
    load_unified_csv,
    match_tickers_in_text,
    resample_ohlcv,
)

DATA_DIR = Path(cfg.DATA_DIR)
TICKERS = cfg.TICKERS
CONTEXT_TICKERS = cfg.CONTEXT_TICKERS
ALL_RAG_TICKERS = cfg.ALL_FETCH_TICKERS

EMBEDDING_MODEL_NAME = cfg.EMBEDDING_MODEL_NAME
MAX_CHUNKS = cfg.RAG_MAX_CHUNKS
CHECK_INTERVAL_SECONDS = cfg.RAG_CHECK_INTERVAL

INDEX_FILE = DATA_DIR / "stock_index.faiss"
TEXTS_FILE = DATA_DIR / "stock_texts.json"
INDEX_FILE_TMP = DATA_DIR / "stock_index.faiss.tmp"
NEWS_JSON_FILE = DATA_DIR / "news_headlines.json"
ALERTS_JSON_FILE = DATA_DIR / "live_alerts.json"

logging.basicConfig(
    level=getattr(logging, cfg.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(threadName)s | %(message)s",
)
logger = logging.getLogger("build_vector_index")

STOP_EVENT = threading.Event()
_MODEL_CACHE: SentenceTransformer | None = None


def _shutdown(signum, frame):
    logger.info("Shutdown signal received, stopping RAG indexer...")
    STOP_EVENT.set()


def _get_embedding_model() -> SentenceTransformer | None:
    """Load SentenceTransformer once and reuse across rebuilds."""
    global _MODEL_CACHE
    if _MODEL_CACHE is None:
        try:
            logger.info(f"RAG: Loading embedding model '{EMBEDDING_MODEL_NAME}'...")
            _MODEL_CACHE = load_embedding_model(EMBEDDING_MODEL_NAME)
        except Exception as e:
            logger.error(
                f"RAG: Failed to load SentenceTransformer model '{EMBEDDING_MODEL_NAME}': {e}"
            )
            return None
    return _MODEL_CACHE


def _get_sources_fingerprint() -> tuple:
    """Return a tuple of (path, mtime_ns, size) for all RAG source files."""
    watched: list[Path] = [DATA_DIR / f"{t}.csv" for t in ALL_RAG_TICKERS]
    watched.extend([NEWS_JSON_FILE, ALERTS_JSON_FILE])
    fp = []
    for p in watched:
        try:
            st = p.stat()
            fp.append((p.name, st.st_mtime_ns, st.st_size))
        except FileNotFoundError:
            fp.append((p.name, 0, 0))
    return tuple(fp)


def load_news_chunks() -> list[str]:
    """Load news headlines and bind them to matching tickers using symbol + company aliases."""
    texts: list[str] = []
    if not NEWS_JSON_FILE.exists() or NEWS_JSON_FILE.stat().st_size == 0:
        return texts

    try:
        with open(NEWS_JSON_FILE, "r", encoding="utf-8") as f:
            articles = json.load(f)
    except Exception as e:
        logger.warning(f"RAG: Could not read {NEWS_JSON_FILE}: {e}")
        return texts

    if not isinstance(articles, list):
        return texts

    for article in articles:
        title = article.get("title") or ""
        if not title:
            continue
        source = (article.get("source") or {}).get("name", "Unknown")
        published_at = article.get("publishedAt", "unknown time")
        matched = match_tickers_in_text(title, ALL_RAG_TICKERS)
        if matched:
            ticker_label = ", ".join(matched)
            texts.append(
                f"Fact for {ticker_label} (News Headline from {source} at {published_at}): \"{title}\""
            )

    logger.info(f"RAG: Loaded and formatted {len(texts)} news headline chunks.")
    return texts


def load_live_alert_chunks() -> list[str]:
    """Build current 5-minute & multi-factor alert summary chunks from live_alerts.json."""
    if not ALERTS_JSON_FILE.exists() or ALERTS_JSON_FILE.stat().st_size == 0:
        return []

    try:
        with open(ALERTS_JSON_FILE, "r", encoding="utf-8") as f:
            all_alerts = json.load(f)
    except Exception as e:
        logger.warning(f"RAG: Could not read {ALERTS_JSON_FILE}: {e}")
        return []

    chunks: list[str] = []
    for ticker, payload in all_alerts.items():
        if not isinstance(payload, dict):
            continue
        updated_at = payload.get("updated_at", "recent")
        live_ind = payload.get("live_indicators") or {}
        hist_ind = payload.get("historical_indicators") or {}
        live_alerts = payload.get("live") or []
        hist_alerts = payload.get("historical") or []

        parts = [f"Live Snapshot for {ticker} (5-Minute RTH & 30-Minute Alerts, updated {updated_at}):"]

        close_val = live_ind.get("Close") or hist_ind.get("Close")
        if close_val is not None:
            parts.append(f"Latest Close: ${close_val:.2f}.")

        ind_bits = []
        for label, key, fmt in (
            ("RSI(14)", "RSI_14", ".1f"),
            ("MACD Hist", "MACDh_12_26_9", ".3f"),
            ("BB Width%", "BBB_20_2.0", ".2f"),
            ("VWAP", "VWAP", ".2f"),
        ):
            val = live_ind.get(key)
            if val is None:
                val = hist_ind.get(key)
            if val is not None:
                ind_bits.append(f"{label}={format(val, fmt)}")
        if ind_bits:
            parts.append("Indicators: " + ", ".join(ind_bits) + ".")

        if live_alerts:
            parts.append("Live 5-Min Signals: " + "; ".join(live_alerts) + ".")
        if hist_alerts:
            parts.append("Historical 30-Min Signals: " + "; ".join(hist_alerts) + ".")

        chunks.append(" ".join(parts))

    return chunks


def _format_smart_chunk(
    ts: pd.Timestamp,
    close_val: float,
    vol_val: float | None,
    ma5: float | None,
    ma20: float | None,
    rsi14: float | None,
    ticker: str,
    period_name: str,
) -> str:
    local_ts = ts.tz_convert(EASTERN_TZ)
    time_str = (
        local_ts.strftime("%Y-%m-%d")
        if period_name.startswith("Daily")
        else local_ts.strftime("%Y-%m-%d %H:%M ET")
    )

    volume_str = (
        f"The total volume was {int(vol_val):,}"
        if vol_val is not None and not np.isnan(vol_val) and vol_val > 0
        else "Volume data is not applicable or zero."
    )

    fact_text = (
        f"Fact for {ticker} ({period_name} data for {time_str}): "
        f"The closing price was ${close_val:.2f}. {volume_str}"
    )

    analysis_text = ""
    hook_text = ""

    ta_available = (
        ma5 is not None
        and ma20 is not None
        and rsi14 is not None
        and not (np.isnan(ma5) or np.isnan(ma20) or np.isnan(rsi14))
    )

    if ticker != "^VIX" and ta_available:
        if ma5 > ma20:
            trend_analysis = (
                "it was in a bullish (upward) trend, as the short-term "
                "5-period average was above the 20-period average."
            )
            trend_hook = "This is often a positive sign for short-term price action."
        else:
            trend_analysis = (
                "it was in a bearish (downward) trend, as the short-term "
                "5-period average was below the 20-period average."
            )
            trend_hook = "This is often a negative sign for short-term price action."

        if rsi14 > 70:
            momentum_analysis = f"Momentum was in overbought territory (RSI {rsi14:.0f})."
            momentum_hook = (
                "This can suggest the stock is 'overheated' and might be due for a pullback."
            )
        elif rsi14 < 30:
            momentum_analysis = f"Momentum was in oversold territory (RSI {rsi14:.0f})."
            momentum_hook = (
                "This can suggest the stock is 'running cold' and might be due for a bounce."
            )
        else:
            momentum_analysis = f"Momentum was neutral (RSI {rsi14:.0f})."
            momentum_hook = ""

        analysis_text = f"Analysis: {trend_analysis} {momentum_analysis}"
        hook_combined = f"{trend_hook} {momentum_hook}".strip()
        if hook_combined:
            hook_text = (
                f"Insight/Hook: {hook_combined} "
                "Would you like me to explain what this combination of trend and momentum means for the stock?"
            )
    elif ticker == "^VIX":
        analysis_text = (
            "Analysis: VIX analysis focuses on volatility and risk sentiment, not standard price trends."
        )
        hook_text = (
            "Insight/Hook: The VIX level is critical for overall market risk assessment. "
            "Would you like to know what the current VIX level implies for market stability?"
        )
    elif ticker not in TICKERS:
        analysis_text = (
            "Analysis: This is market index data, used for contextual analysis of primary stocks."
        )

    return f"{fact_text}\n{analysis_text}\n{hook_text}".strip()


def analyze_and_get_chunks(df: pd.DataFrame, ticker: str, period_name: str) -> list[str]:
    """Compute technicals and generate smart chunks via fast array iteration."""
    if df is None or df.empty or "Close" not in df.columns:
        return []

    work = df.dropna(subset=["Close"]).copy()
    if work.empty:
        return []

    if len(work) >= 21 and ticker != "^VIX":
        try:
            work["MA_5"] = work.ta.sma(length=5, close="Close")
            work["MA_20"] = work.ta.sma(length=20, close="Close")
            work["RSI_14"] = work.ta.rsi(length=14, close="Close")
        except Exception as e:
            logger.error(f"Error calculating TA for {ticker}: {e}")

    is_context = ticker in CONTEXT_TICKERS
    has_vol = "Volume" in work.columns
    has_ta = all(c in work.columns for c in ("MA_5", "MA_20", "RSI_14"))

    idx_vals = work.index
    close_vals = work["Close"].to_numpy(dtype=float)
    vol_vals = work["Volume"].to_numpy(dtype=float) if has_vol else np.full(len(work), np.nan)
    ma5_vals = work["MA_5"].to_numpy(dtype=float) if has_ta else np.full(len(work), np.nan)
    ma20_vals = work["MA_20"].to_numpy(dtype=float) if has_ta else np.full(len(work), np.nan)
    rsi_vals = work["RSI_14"].to_numpy(dtype=float) if has_ta else np.full(len(work), np.nan)

    chunks: list[str] = []
    for i in range(len(work)):
        vol = vol_vals[i]
        if is_context or np.isnan(vol) or vol > 0:
            chunks.append(
                _format_smart_chunk(
                    idx_vals[i],
                    close_vals[i],
                    vol,
                    ma5_vals[i],
                    ma20_vals[i],
                    rsi_vals[i],
                    ticker,
                    period_name,
                )
            )
    return chunks


def build_index() -> bool:
    """Build and atomically swap FAISS index + text chunks. Returns True on success."""
    logger.info("RAG: Starting RAG index build with 'Smart Chunks'...")

    priority_chunks: list[str] = []
    priority_chunks.extend(load_live_alert_chunks())
    priority_chunks.extend(load_news_chunks())

    daily_chunks_all: list[str] = []
    per_ticker_30m: dict[str, list[str]] = {}

    for ticker in ALL_RAG_TICKERS:
        df_unified = load_unified_csv(ticker, DATA_DIR)
        if df_unified.empty:
            continue

        hist_30min_df = resample_ohlcv(df_unified, "30min")
        if not hist_30min_df.empty:
            per_ticker_30m[ticker] = analyze_and_get_chunks(
                hist_30min_df, ticker, "30-Minute (Historical)"
            )

        hist_daily_df = resample_ohlcv(df_unified, "D")
        if not hist_daily_df.empty:
            daily_chunks_all.extend(
                analyze_and_get_chunks(hist_daily_df, ticker, "Daily (Historical)")
            )

    priority_chunks.extend(daily_chunks_all)

    # Balance remaining MAX_CHUNKS budget evenly across tickers, keeping the newest bars
    all_text_chunks = list(priority_chunks)
    if MAX_CHUNKS is None or MAX_CHUNKS <= 0:
        for t in ALL_RAG_TICKERS:
            all_text_chunks.extend(per_ticker_30m.get(t, []))
    else:
        remaining = max(0, MAX_CHUNKS - len(all_text_chunks))
        active_tickers = [t for t in ALL_RAG_TICKERS if per_ticker_30m.get(t)]
        if active_tickers and remaining > 0:
            per_ticker_cap = max(1, remaining // len(active_tickers))
            extra = remaining - per_ticker_cap * len(active_tickers)
            for idx, t in enumerate(active_tickers):
                take = per_ticker_cap + (1 if idx < extra else 0)
                all_text_chunks.extend(per_ticker_30m[t][-take:])
        if len(all_text_chunks) > MAX_CHUNKS:
            all_text_chunks = all_text_chunks[:MAX_CHUNKS]

    if not all_text_chunks:
        logger.warning("RAG: No data found to index. Skipping index build until data is available.")
        return False

    model = _get_embedding_model()
    if model is None:
        return False

    logger.info(f"RAG: Creating {len(all_text_chunks)} normalized 'smart' embeddings...")
    embeddings = model.encode(
        all_text_chunks,
        batch_size=64,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    vectors = np.asarray(embeddings, dtype="float32")

    dimension = vectors.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(vectors)

    try:
        faiss.write_index(index, str(INDEX_FILE_TMP))
        if not atomic_write_json(all_text_chunks, TEXTS_FILE, indent=None):
            raise RuntimeError("Failed to write stock_texts.json atomically")
        os.replace(INDEX_FILE_TMP, INDEX_FILE)
        logger.info(f"RAG: Successfully built and saved 'smart' index with {len(all_text_chunks)} chunks.")
        return True
    except Exception as e:
        logger.error(f"RAG: Failed to save index or text files atomically: {e}")
        if INDEX_FILE_TMP.exists():
            try:
                os.remove(INDEX_FILE_TMP)
            except OSError as oe:
                logger.error(f"RAG: Error cleaning up temp file: {oe}")
        return False


def run_forever():
    """Main loop: rebuilds immediately on startup and whenever source files change."""
    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    logger.info(
        f"Starting RAG indexer loop (checking for data changes every {CHECK_INTERVAL_SECONDS}s)..."
    )

    last_fingerprint = None
    while not STOP_EVENT.is_set():
        current_fp = _get_sources_fingerprint()
        index_exists = INDEX_FILE.exists() and TEXTS_FILE.exists()

        if not index_exists or current_fp != last_fingerprint:
            try:
                if build_index():
                    last_fingerprint = current_fp
            except Exception as e:
                logger.error(f"Error in build_index loop: {e}")
        else:
            logger.debug("RAG: No source data changes detected; skipping rebuild.")

        STOP_EVENT.wait(timeout=CHECK_INTERVAL_SECONDS)

    logger.info("RAG indexer stopped.")


if __name__ == "__main__":
    run_forever()
