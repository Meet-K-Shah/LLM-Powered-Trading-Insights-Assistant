"""
utils.py

Shared utilities for data loading/saving, RTH filtering, ticker matching,
JSON sanitization, and Ollama LLM communication.
"""

import json
import logging
import math
import os
import re
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from config import cfg

logger = logging.getLogger("utils")

EASTERN_TZ = ZoneInfo("America/New_York")
BASE_OHLCV_COLS = ("Open", "High", "Low", "Close", "Volume")

# Company name / index aliases for accurate news & chat ticker matching
TICKER_ALIASES: dict[str, list[str]] = {
    "AAPL": ["AAPL", "Apple"],
    "AMZN": ["AMZN", "Amazon"],
    "GOOGL": ["GOOGL", "GOOG", "Google", "Alphabet"],
    "MSFT": ["MSFT", "Microsoft"],
    "TSLA": ["TSLA", "Tesla"],
    "NVDA": ["NVDA", "Nvidia"],
    "META": ["META", "Meta", "Facebook"],
    "SPY": ["SPY", "S&P 500", "S&P500"],
    "QQQ": ["QQQ", "Nasdaq", "NASDAQ"],
    "^VIX": ["VIX", "volatility index"],
}

_TICKER_PATTERNS: dict[str, re.Pattern[str]] = {}


def _get_ticker_pattern(ticker: str) -> re.Pattern[str]:
    pat = _TICKER_PATTERNS.get(ticker)
    if pat is None:
        aliases = TICKER_ALIASES.get(ticker, [ticker.lstrip("^")])
        escaped = [re.escape(a) for a in aliases]
        pat = re.compile(r"\b(?:" + "|".join(escaped) + r")\b", re.IGNORECASE)
        _TICKER_PATTERNS[ticker] = pat
    return pat


def match_tickers_in_text(text: str, tickers: list[str]) -> list[str]:
    """Return all tickers from `tickers` whose symbol or alias appears in `text`."""
    if not text:
        return []
    matched = []
    for ticker in tickers:
        if _get_ticker_pattern(ticker).search(text):
            matched.append(ticker)
    return matched


class LLMInterface:
    """Thread-safe Ollama HTTP client with persistent connection pooling."""

    def __init__(
        self,
        model_name: str = cfg.OLLAMA_MODEL_NAME,
        url: str = cfg.OLLAMA_API_URL,
        timeout: int = cfg.OLLAMA_TIMEOUT,
    ):
        self.model_name = model_name
        self.url = url
        self.timeout = timeout
        self._session = requests.Session()

    def generate(self, prompt: str, timeout: int | None = None) -> str:
        try:
            effective_timeout = timeout or self.timeout
            payload = {
                "model": self.model_name,
                "prompt": prompt,
                "stream": False,
            }
            resp = self._session.post(self.url, json=payload, timeout=effective_timeout)
            resp.raise_for_status()
            data = resp.json()
            for key in ("response", "completion", "output", "text"):
                if key in data:
                    return str(data.get(key) or "").strip()
            return json.dumps(data)
        except Exception as e:
            logger.error(f"Ollama Error: {e}")
            return f"[Ollama Exception] {e}"


def filter_rth(df: pd.DataFrame) -> pd.DataFrame:
    """Filter a UTC-indexed DataFrame to US Regular Trading Hours (09:30-16:00 ET)."""
    if df is None or df.empty:
        return pd.DataFrame() if df is None else df
    local_idx = df.index.tz_convert(EASTERN_TZ)
    return df.iloc[local_idx.indexer_between_time("09:30", "16:00")]


def resample_ohlcv(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Resample OHLCV DataFrame to the given pandas frequency (e.g. '30min', 'D')."""
    if df is None or df.empty:
        return pd.DataFrame()
    agg_map = {
        col: agg
        for col, agg in (
            ("Open", "first"),
            ("High", "max"),
            ("Low", "min"),
            ("Close", "last"),
            ("Volume", "sum"),
        )
        if col in df.columns
    }
    if "Close" not in agg_map:
        return pd.DataFrame()
    return df.resample(rule).agg(agg_map).dropna(subset=["Close"])


def normalize_ohlcv_columns(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """
    Normalize a DataFrame so it has clean UTC DatetimeIndex and canonical
    Open, High, Low, Close, Volume float columns without duplicated ticker suffixes.
    Handles legacy MultiIndex and `<Col>_<Ticker>` CSVs seamlessly.
    """
    if df is None or df.empty:
        return pd.DataFrame()

    df = df.copy()

    if isinstance(df.columns, pd.MultiIndex):
        all_upper = {t.upper() for t in cfg.ALL_FETCH_TICKERS} | {ticker.upper()}
        new_cols = []
        for col_level1, col_level2 in df.columns:
            c1 = str(col_level1) if col_level1 is not None else ""
            c2 = str(col_level2) if col_level2 is not None else ""
            if c2.upper() in all_upper:
                new_cols.append(c1)
            elif c1.upper() in all_upper:
                new_cols.append(c2)
            elif not c2:
                new_cols.append(c1)
            else:
                new_cols.append(f"{c1}_{c2}")
        df.columns = new_cols

    # Deduplicate columns before mapping
    df = df.loc[:, ~df.columns.duplicated()]

    # Standardize capitalization on base columns (e.g. close -> Close)
    col_rename = {}
    for c in df.columns:
        cap = str(c).capitalize()
        if cap in BASE_OHLCV_COLS and c != cap and cap not in df.columns:
            col_rename[c] = cap
    if col_rename:
        df = df.rename(columns=col_rename)

    # Restore base columns from suffixed legacy columns if needed
    for base in BASE_OHLCV_COLS:
        suff = f"{base}_{ticker}"
        if base not in df.columns and suff in df.columns:
            df[base] = df[suff]

    keep_cols = [c for c in BASE_OHLCV_COLS if c in df.columns]
    if not keep_cols:
        return pd.DataFrame()

    df = df[keep_cols].copy()
    for c in keep_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    if "Volume" not in df.columns:
        df["Volume"] = 0.0
    else:
        df["Volume"] = df["Volume"].fillna(0.0)

    df.index = pd.to_datetime(df.index, utc=True, errors="coerce")
    df = df[df.index.notna()]
    if "Close" in df.columns:
        df = df.dropna(subset=["Close"])

    df.index.name = "Datetime"
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


def load_unified_csv(ticker: str, data_dir: str | Path = cfg.DATA_DIR) -> pd.DataFrame:
    """Load unified `<TICKER>.csv` with canonical UTC index and OHLCV columns."""
    path = Path(data_dir) / f"{ticker}.csv"
    if not path.exists():
        return pd.DataFrame()
    try:
        df = pd.read_csv(path, index_col=0)
        return normalize_ohlcv_columns(df, ticker)
    except Exception as e:
        logger.warning(f"Failed to read unified CSV {path}: {e}")
        return pd.DataFrame()


def save_unified_csv(
    df: pd.DataFrame, ticker: str, data_dir: str | Path = cfg.DATA_DIR
) -> None:
    """Save unified `<TICKER>.csv` atomically with canonical OHLCV columns."""
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)
    path = data_path / f"{ticker}.csv"
    path_tmp = data_path / f"{ticker}.csv.tmp"

    df_to_save = normalize_ohlcv_columns(df, ticker)
    if df_to_save.empty:
        return

    try:
        df_to_save.to_csv(path_tmp)
        os.replace(path_tmp, path)
        logger.info(f"Saved unified CSV for {ticker} ({len(df_to_save)} rows total)")
    except Exception as e:
        logger.warning(f"Failed to save unified CSV for {ticker}: {e}")
        if path_tmp.exists():
            try:
                os.remove(path_tmp)
            except OSError as oe:
                logger.error(f"Failed to clean up {path_tmp}: {oe}")


def sanitize_for_json(obj: Any) -> Any:
    """Recursively convert numpy scalars and replace NaN/Inf with None for strict JSON."""
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    if hasattr(obj, "item") and callable(obj.item):
        obj = obj.item()
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    return obj


def atomic_write_json(data: Any, path: str | Path, indent: int | None = 2) -> bool:
    """Atomically write JSON with NaN/Inf sanitized out."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    clean_data = sanitize_for_json(data)
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(clean_data, f, indent=indent, allow_nan=False)
        os.replace(tmp_path, target)
        return True
    except Exception as e:
        logger.error(f"Failed to save JSON file {target}: {e}")
        if tmp_path.exists():
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        return False


def load_embedding_model(model_name: str):
    """
    Load SentenceTransformer trying local cache first (instant, zero network retries),
    falling back to Hub download only if not cached locally.
    """
    from sentence_transformers import SentenceTransformer

    try:
        return SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        logger.info(f"Embedding model '{model_name}' not in local cache; fetching from Hub...")
        return SentenceTransformer(model_name)
