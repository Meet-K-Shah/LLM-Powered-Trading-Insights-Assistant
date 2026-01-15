#!/usr/bin/env python3

"""
phase2_pipeline.py — Phase 2 live stock pipeline (Optimized)

Features:
- Unified CSV storage with canonical OHLCV schema and atomic writes.
- Single bulk yfinance API call per cycle with adaptive backfill period (1d vs 5d).
- Adaptive cooldown on API/rate-limit failure.
- Timezone-aware RTH filtering (US/Eastern 09:30-16:00) handling EST/EDT cleanly.
- Respects NEWS_REFRESH_INTERVAL to stay within NewsAPI rate limits.
- Shared pre-fetched market context (SPY, ^VIX) across tickers per cycle.
"""

import logging
import signal
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests.exceptions
import yfinance as yf

from config import cfg
import signals.calendar as calendar
import signals.market_context as market_context
import signals.sentiment as sentiment
import signals.technical as technical
import signals.volume as volume
from utils import (
    EASTERN_TZ,
    LLMInterface,
    atomic_write_json,
    filter_rth,
    load_unified_csv,
    normalize_ohlcv_columns,
    resample_ohlcv,
    save_unified_csv,
)

DATA_DIR_PATH = Path(cfg.DATA_DIR)
DATA_DIR_PATH.mkdir(parents=True, exist_ok=True)
ALERTS_JSON_FILE = DATA_DIR_PATH / "live_alerts.json"

logging.basicConfig(
    level=getattr(logging, cfg.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(threadName)s | %(message)s",
)
logger = logging.getLogger("phase2_pipeline")

STOP_EVENT = threading.Event()
NEXT_WAIT_TIME = cfg.REFRESH_INTERVAL
LIVE_INTERVAL = cfg.LIVE_INTERVAL
llm = LLMInterface()

_LAST_NEWS_FETCH_MONO: float = 0.0


def _shutdown(signum, frame):
    logger.info("Shutdown signal received, stopping pipeline...")
    STOP_EVENT.set()


class LiveTracker:
    def __init__(self):
        self.all_tickers = cfg.ALL_FETCH_TICKERS
        self._unified_buffers: dict[str, pd.DataFrame] = {t: pd.DataFrame() for t in self.all_tickers}
        self.lock = threading.Lock()
        self.load_all_buffers()

    def load_all_buffers(self):
        """Loads unified CSV files into memory buffers on startup."""
        logger.info("Loading existing unified data into memory buffers...")
        with self.lock:
            for t in self.all_tickers:
                self._unified_buffers[t] = load_unified_csv(t, DATA_DIR_PATH)

    def get_last_timestamp(self, ticker: str) -> datetime | None:
        with self.lock:
            df = self._unified_buffers.get(ticker)
            if df is not None and not df.empty:
                return df.index.max()
        return None

    def get_unified_buffer(self, ticker: str) -> pd.DataFrame:
        """Returns a copy of the unified DataFrame for a ticker."""
        with self.lock:
            buf = self._unified_buffers.get(ticker)
            return buf.copy() if buf is not None else pd.DataFrame()

    def _choose_fetch_period(self, now_utc: datetime) -> str:
        """Use 5d when any buffer is missing or >18h stale; otherwise 1d."""
        stale_cutoff = now_utc - timedelta(hours=18)
        with self.lock:
            for t in self.all_tickers:
                df = self._unified_buffers.get(t)
                if df is None or df.empty:
                    return "5d"
                max_ts = df.index.max()
                if pd.isna(max_ts) or max_ts < stale_cutoff:
                    return "5d"
        return "1d"

    def update_live_buffers(self):
        """
        Fetches missing intraday bars for ALL tickers in a single bulk API call
        and atomically updates unified CSVs only for tickers with new bars.
        """
        end_date = datetime.now(timezone.utc)
        period = self._choose_fetch_period(end_date)
        logger.info(
            f"Starting SINGLE API CALL ({period}, {LIVE_INTERVAL}) update for {len(self.all_tickers)} tickers..."
        )

        try:
            df_bulk = yf.download(
                self.all_tickers,
                period=period,
                interval=LIVE_INTERVAL,
                progress=False,
                group_by="ticker",
            )
        except requests.exceptions.RequestException as e:
            logger.error(f"FATAL API RATE LIMIT FAILURE during single live fetch: {e}")
            raise
        except Exception as e:
            logger.error(f"General error during single live fetch: {e}")
            raise

        if df_bulk is None or df_bulk.empty:
            logger.warning("No live data returned (market may be closed or data volume too low).")
            return

        cutoff = end_date - timedelta(days=cfg.CSV_RETENTION_DAYS)

        with self.lock:
            for t in self.all_tickers:
                if isinstance(df_bulk.columns, pd.MultiIndex):
                    if t in df_bulk.columns.get_level_values(0):
                        df_new = df_bulk[t].copy()
                    elif t in df_bulk.columns.get_level_values(1):
                        df_new = df_bulk.xs(t, level=1, axis=1).copy()
                    else:
                        continue
                elif len(self.all_tickers) == 1:
                    df_new = df_bulk.copy()
                else:
                    continue

                df_new = normalize_ohlcv_columns(df_new, t)
                if df_new.empty:
                    continue

                df_existing = self._unified_buffers.get(t, pd.DataFrame())
                last_ts = df_existing.index.max() if not df_existing.empty else None

                if last_ts is not None and pd.notna(last_ts):
                    df_new = df_new[df_new.index > last_ts]

                if df_new.empty:
                    logger.debug(f"Unified data for {t} is already up to date.")
                    continue

                df_combined = pd.concat([df_existing, df_new]) if not df_existing.empty else df_new
                df_combined = df_combined[~df_combined.index.duplicated(keep="last")].sort_index()
                df_combined = df_combined[df_combined.index >= cutoff]

                self._unified_buffers[t] = df_combined
                save_unified_csv(df_combined, t, DATA_DIR_PATH)

        logger.info("Completed unified data fetch and save.")


class AlertEngine:
    def __init__(self, cfg, live_tracker: LiveTracker):
        self.cfg = cfg
        self.live_tracker = live_tracker

    def get_context_dataframes(self, resample_rule: str | None = None, rth_only: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Pre-fetch and optionally RTH-filter / resample SPY and ^VIX once per batch."""
        spy_df = self.live_tracker.get_unified_buffer("SPY")
        vix_df = self.live_tracker.get_unified_buffer("^VIX")

        if rth_only:
            spy_df = filter_rth(spy_df)
            vix_df = filter_rth(vix_df)
        elif resample_rule:
            spy_df = resample_ohlcv(spy_df, resample_rule)
            vix_df = resample_ohlcv(vix_df, resample_rule)

        return spy_df, vix_df

    def evaluate_live_alerts(
        self,
        ticker: str,
        spy_df: pd.DataFrame | None = None,
        vix_df: pd.DataFrame | None = None,
    ) -> tuple[list[str], dict]:
        df = self.live_tracker.get_unified_buffer(ticker)
        if df.empty or len(df) < 21:
            return [], {}

        df_rth = filter_rth(df)
        if df_rth.empty or len(df_rth) < 21:
            logger.debug(f"Not enough RTH data for {ticker} to run live alerts.")
            return [], {}

        all_alerts: list[str] = []
        all_indicators: dict = {}

        for fn in (
            lambda: technical.compute_signals(df_rth, ticker),
            lambda: volume.compute_signals(df_rth, ticker),
            lambda: calendar.compute_signals(df_rth, ticker),
            lambda: market_context.compute_signals(
                df_rth,
                ticker,
                self.live_tracker,
                "get_unified_buffer",
                spy_df=spy_df,
                vix_df=vix_df,
            ),
            lambda: sentiment.compute_signals(ticker),
        ):
            try:
                alerts, indicators = fn()
                all_alerts.extend(alerts)
                all_indicators.update(indicators)
            except Exception as e:
                logger.error(f"Error computing live signal for {ticker}: {e}")

        return all_alerts, all_indicators

    def evaluate_historical_alerts(
        self,
        ticker: str,
        spy_df: pd.DataFrame | None = None,
        vix_df: pd.DataFrame | None = None,
    ) -> tuple[list[str], dict]:
        df_unified = self.live_tracker.get_unified_buffer(ticker)
        if df_unified.empty or len(df_unified) < 21:
            return [], {}

        df = resample_ohlcv(df_unified, "30min")
        if df.empty or len(df) < 21:
            logger.debug(f"Not enough resampled 30-min data for {ticker} to run historical alerts.")
            return [], {}

        all_alerts: list[str] = []
        all_indicators: dict = {}

        for fn in (
            lambda: technical.compute_signals(df, ticker),
            lambda: volume.compute_signals(df, ticker),
            lambda: calendar.compute_signals(df, ticker),
            lambda: market_context.compute_signals(
                df,
                ticker,
                self.live_tracker,
                "get_unified_buffer",
                spy_df=spy_df,
                vix_df=vix_df,
            ),
        ):
            try:
                alerts, indicators = fn()
                all_alerts.extend(alerts)
                all_indicators.update(indicators)
            except Exception as e:
                logger.error(f"Error computing historical signal for {ticker}: {e}")

        return all_alerts, all_indicators


live_tracker: LiveTracker | None = None
alert_engine: AlertEngine | None = None


def news_fetcher_task(force: bool = False):
    """Fetches news headlines respecting cfg.NEWS_REFRESH_INTERVAL."""
    global _LAST_NEWS_FETCH_MONO
    now_mono = time.monotonic()
    elapsed = now_mono - _LAST_NEWS_FETCH_MONO

    if not force and _LAST_NEWS_FETCH_MONO > 0 and elapsed < cfg.NEWS_REFRESH_INTERVAL:
        logger.debug(
            f"Sentiment: Skipping fetch ({elapsed:.0f}s < NEWS_REFRESH_INTERVAL {cfg.NEWS_REFRESH_INTERVAL}s)."
        )
        return

    logger.info("Sentiment: Starting news/sentiment fetch...")
    try:
        sentiment.fetch_news_and_analyze(
            cfg.TICKERS,
            cfg.NEWS_API_URL,
            cfg.NEWS_API_KEY,
            cfg.DATA_DIR,
        )
        _LAST_NEWS_FETCH_MONO = time.monotonic()
        logger.info("Sentiment: News fetch complete.")
    except Exception as e:
        logger.error(f"Error in news_fetcher_task: {e}")


def _evaluate_and_save_all_alerts(include_live: bool = True) -> None:
    if alert_engine is None:
        logger.error("AlertEngine not initialized.")
        return

    live_spy, live_vix = (
        alert_engine.get_context_dataframes(rth_only=True)
        if include_live
        else (pd.DataFrame(), pd.DataFrame())
    )
    hist_spy, hist_vix = alert_engine.get_context_dataframes(resample_rule="30min")

    updated_et = datetime.now(EASTERN_TZ).strftime("%H:%M:%S ET")
    all_alerts: dict = {}

    for t in cfg.TICKERS:
        if STOP_EVENT.is_set():
            break

        if include_live:
            live_alerts, live_indicators = alert_engine.evaluate_live_alerts(
                t, spy_df=live_spy, vix_df=live_vix
            )
        else:
            live_alerts, live_indicators = [], {}

        hist_alerts, hist_indicators = alert_engine.evaluate_historical_alerts(
            t, spy_df=hist_spy, vix_df=hist_vix
        )

        all_alerts[t] = {
            "live": live_alerts,
            "live_indicators": live_indicators,
            "historical": hist_alerts,
            "historical_indicators": hist_indicators,
            "updated_at": updated_et,
        }

        if live_alerts:
            logger.info(f"{t} Modular Live Alerts: {live_alerts}")

    if not STOP_EVENT.is_set() and all_alerts:
        if atomic_write_json(all_alerts, ALERTS_JSON_FILE, indent=2):
            logger.info(f"Saved alerts for {len(all_alerts)} tickers to {ALERTS_JSON_FILE}")


def process_initial_alerts_and_rag():
    """Populate live_alerts.json immediately on startup from existing historical/RTH data."""
    logger.info("Running initial alert processing for dashboard...")
    _evaluate_and_save_all_alerts(include_live=True)


def process_cycle(run_count: int):
    global NEXT_WAIT_TIME

    logger.info(f"Starting new cycle (Run #{run_count})... Next wait: {NEXT_WAIT_TIME}s")

    # 1. News (throttled by NEWS_REFRESH_INTERVAL)
    news_fetcher_task()

    # 2. Live data
    live_fetch_succeeded = True
    try:
        live_tracker.update_live_buffers()
    except requests.exceptions.RequestException as e:
        logger.error(f"FATAL API RATE LIMIT FAILURE during single live fetch. Aborting cycle: {e}")
        live_fetch_succeeded = False
    except Exception as e:
        logger.error(f"Unexpected error during single live fetch. Aborting cycle: {e}")
        live_fetch_succeeded = False

    # 3. Cooldown logic
    if not live_fetch_succeeded:
        if NEXT_WAIT_TIME != cfg.EMERGENCY_COOLDOWN:
            logger.critical(
                f"RATE LIMIT DETECTED. Setting NEXT_WAIT_TIME to EMERGENCY_COOLDOWN ({cfg.EMERGENCY_COOLDOWN}s)."
            )
            NEXT_WAIT_TIME = cfg.EMERGENCY_COOLDOWN
        return

    if NEXT_WAIT_TIME != cfg.REFRESH_INTERVAL:
        logger.info("Live fetch SUCCESS. Resetting NEXT_WAIT_TIME to normal interval.")
        NEXT_WAIT_TIME = cfg.REFRESH_INTERVAL

    # 4. Alerts
    _evaluate_and_save_all_alerts(include_live=True)
    logger.info(f"Completed cycle. Next run in {NEXT_WAIT_TIME}s.")


def run_forever():
    global live_tracker, alert_engine

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    logger.info("Initializing LiveTracker and AlertEngine...")
    live_tracker = LiveTracker()
    alert_engine = AlertEngine(cfg, live_tracker)

    logger.info("Running initial data backfill on startup...")
    try:
        sentiment.load_cached_news_sentiment(cfg.TICKERS, cfg.DATA_DIR)
        news_fetcher_task(force=True)
        process_initial_alerts_and_rag()
    except Exception as e:
        logger.exception(f"Error in initial data fetch: {e}")

    logger.info(f"Starting Phase 2 pipeline loop (updating every {cfg.REFRESH_INTERVAL}s)...")

    run_count = 1
    while not STOP_EVENT.is_set():
        try:
            process_cycle(run_count)
        except Exception as e:
            logger.exception(f"Error in process cycle: {e}")

        run_count += 1
        if STOP_EVENT.is_set():
            break

        wait_time = NEXT_WAIT_TIME
        logger.info(f"Waiting for {wait_time}s until next live ({LIVE_INTERVAL}) fetch...")
        STOP_EVENT.wait(timeout=wait_time)

    logger.info("Pipeline stopped")


if __name__ == "__main__":
    run_forever()
