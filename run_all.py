#!/usr/bin/env python3
"""
run_all.py

Master launcher for Live Stock Agent Phase 2 (Optimized).

Features:
- Best-effort initial backfill for missing <TICKER>.csv files using clean canonical OHLCV schema.
- Skips unnecessary startup cooldown when historical CSVs already exist.
- Launches Dashboard, Live Pipeline, and RAG Vector Indexer as managed subprocesses.
- Handles SIGINT / SIGTERM cleanly to terminate all child processes.
"""

import logging
import signal
import subprocess
import sys
import threading
import warnings
from pathlib import Path
from typing import List

import yfinance as yf

from config import Config, cfg
from utils import normalize_ohlcv_columns, save_unified_csv

warnings.filterwarnings("ignore", category=FutureWarning)

logging.basicConfig(
    level=getattr(logging, cfg.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(threadName)s | %(message)s",
)
logger = logging.getLogger("run_all")

STOP_EVENT = threading.Event()
threads: List[threading.Thread] = []


def shutdown_handler(signum, frame):
    logger.info(f"Signal {signum} received. Initiating graceful shutdown...")
    STOP_EVENT.set()


signal.signal(signal.SIGINT, shutdown_handler)
signal.signal(signal.SIGTERM, shutdown_handler)


def fetch_and_save_initial_data(ticker: str, config: Config, data_dir: Path) -> bool:
    """
    Fetch initial intraday data for a single missing ticker and save it to <TICKER>.csv.
    Returns True if data was saved.
    """
    retention_days = min(max(int(getattr(config, "CSV_RETENTION_DAYS", 30)), 1), 59)
    interval = getattr(config, "HIST_INTERVAL", "5m")

    logger.info(f"[Setup] Fetching {retention_days}-DAY, {interval} data for TICKER: {ticker}...")

    try:
        df_ticker = yf.download(
            ticker,
            period=f"{retention_days}d",
            interval=interval,
            progress=False,
            group_by="ticker",
        )

        if df_ticker is None or df_ticker.empty:
            logger.warning(f"[Setup] No initial data returned for {ticker}")
            return False

        df_clean = normalize_ohlcv_columns(df_ticker, ticker)
        if df_clean.empty:
            logger.warning(f"[Setup] No usable data found for {ticker} after cleaning.")
            return False

        save_unified_csv(df_clean, ticker, data_dir)
        logger.info(
            f"[Setup] Successfully saved {ticker}.csv ({len(df_clean)} rows) at {interval} interval."
        )
        return True

    except Exception as e:
        logger.error(f"[Setup] Failed to fetch initial data for {ticker}: {e}")
        return False


def run_initial_data_fetch() -> bool:
    """
    Best-effort setup: fetch historical data for missing tickers.
    Returns True if any network fetch was attempted.
    """
    logger.info("=" * 50)
    logger.info("SETUP: Checking and downloading historical data (best effort)...")

    data_dir = Path(cfg.DATA_DIR)
    data_dir.mkdir(parents=True, exist_ok=True)

    all_tickers = cfg.ALL_FETCH_TICKERS
    missing_tickers = [t for t in all_tickers if not (data_dir / f"{t}.csv").exists()]

    if not missing_tickers:
        logger.info("Historical data available for all configured tickers.")
        logger.info("=" * 50)
        return False

    missing_after_fetch = []
    delay = max(0, cfg.INITIAL_FETCH_DELAY)

    for i, ticker in enumerate(missing_tickers):
        if STOP_EVENT.is_set():
            return True

        logger.info(f"[Setup] No data file for {ticker}. Fetching initial data...")
        fetch_and_save_initial_data(ticker, cfg, data_dir)

        if not (data_dir / f"{ticker}.csv").exists():
            logger.warning(f"[Setup] Still no data file for {ticker} after fetch.")
            missing_after_fetch.append(ticker)

        if i < len(missing_tickers) - 1 and delay > 0:
            logger.info(f"Waiting {delay}s before next ticker...")
            if STOP_EVENT.wait(timeout=delay):
                return True

    if missing_after_fetch:
        logger.warning(
            f"Some tickers are missing historical data and will not have charts initially: {missing_after_fetch}"
        )
    else:
        logger.info("Historical data available for all configured tickers.")

    logger.info("=" * 50)
    return True


def run_script(script_path: Path) -> None:
    """Run a Python script in a subprocess until STOP_EVENT is triggered."""
    try:
        logger.info(f"Starting {script_path.name} ...")
        proc = subprocess.Popen([sys.executable, str(script_path)])
        logger.info(f"{script_path.name} running with PID {proc.pid}")

        while not STOP_EVENT.is_set():
            retcode = proc.poll()
            if retcode is not None:
                logger.warning(f"{script_path.name} exited with code {retcode}")
                break
            STOP_EVENT.wait(timeout=1)

        if proc.poll() is None:
            logger.info(f"Terminating {script_path.name} ...")
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                logger.warning(f"Force killing {script_path.name} ...")
                proc.kill()

    except Exception as e:
        logger.exception(f"Error running {script_path.name}: {e}")


def start_thread(script_path: Path) -> threading.Thread:
    t = threading.Thread(
        target=run_script,
        args=(script_path,),
        daemon=True,
        name=f"{script_path.name}_Thread",
    )
    t.start()
    threads.append(t)
    return t


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent
    logger.info(f"Project root: {project_root}")

    try:
        did_fetch = run_initial_data_fetch()
    except Exception as e:
        logger.error(f"FATAL: Initial data fetch failed: {e}")
        sys.exit(1)

    if STOP_EVENT.is_set():
        logger.info("Shutdown requested during setup. Exiting.")
        sys.exit(0)

    # Launch Dashboard immediately
    dashboard_script = project_root / "live_dashboard.py"
    if dashboard_script.exists():
        logger.info("Launching Dashboard UI...")
        start_thread(dashboard_script)
        STOP_EVENT.wait(timeout=2)
    else:
        logger.error(f"Script not found: {dashboard_script}")

    # Only pause briefly if initial backfill just hit Yahoo Finance
    if did_fetch and cfg.STARTUP_COOLDOWN > 0 and not STOP_EVENT.is_set():
        logger.info(
            f"Dashboard is LIVE. Waiting {cfg.STARTUP_COOLDOWN}s before starting Pipeline & RAG..."
        )
        STOP_EVENT.wait(timeout=cfg.STARTUP_COOLDOWN)

    backend_scripts = [
        project_root / "phase2_pipeline.py",
        project_root / "build_vector_index.py",
    ]

    logger.info("Launching Backend Services (Live Pipeline & RAG)...")
    for script in backend_scripts:
        if script.exists():
            start_thread(script)
            STOP_EVENT.wait(timeout=1)
        else:
            logger.error(f"Script not found: {script}")

    try:
        while not STOP_EVENT.is_set():
            STOP_EVENT.wait(timeout=1)
    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt detected, shutting down...")
        STOP_EVENT.set()

    logger.info("Waiting for threads to exit...")
    for t in threads:
        t.join(timeout=6)

    logger.info("All services stopped. Exiting cleanly.")
