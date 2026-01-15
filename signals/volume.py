#!/usr/bin/env python3
import logging
import numpy as np
import pandas as pd

from utils import EASTERN_TZ, sanitize_for_json

logger = logging.getLogger("volume_signals")

VOLUME_SPIKE_FACTOR = 2.5  # 2.5x average volume is considered a spike


def compute_signals(df: pd.DataFrame, ticker: str) -> tuple[list[str], dict]:
    """
    Generates alerts based on volume patterns (Spikes, VWAP, Divergence).

    Returns:
        1. alerts (list[str]): Human-readable alert strings.
        2. indicators (dict): Latest raw indicator values (VWAP, Close).
    """
    alerts: list[str] = []
    indicators: dict = {}

    if df is None or len(df) < 10 or "Close" not in df.columns or "Volume" not in df.columns:
        return alerts, indicators

    work = df[["Close", "Volume"]].copy()

    # Reset VWAP per US Eastern trading date
    trading_dates = work.index.tz_convert(EASTERN_TZ).date
    pv = work["Close"] * work["Volume"]
    cum_pv = pv.groupby(trading_dates).cumsum()
    cum_v = work["Volume"].groupby(trading_dates).cumsum().replace(0, np.nan)
    work["VWAP"] = cum_pv / cum_v
    work["Vol_Avg_10"] = work["Volume"].rolling(window=10).mean()

    latest = work.iloc[-1]
    volume = latest["Volume"]
    vol_avg = latest["Vol_Avg_10"]

    # 1. Volume Spike Detection
    if pd.notna(vol_avg) and pd.notna(volume) and vol_avg > 0 and volume > vol_avg * VOLUME_SPIKE_FACTOR:
        alerts.append(
            f"Volume Spike: {volume / vol_avg:.1f}x 10-period average. Potential event detected."
        )

    # 2. VWAP Relation
    vwap = latest["VWAP"]
    close_price = latest["Close"]
    if pd.notna(vwap) and pd.notna(close_price):
        if close_price > vwap:
            alerts.append("Price Above VWAP: Suggests strong intraday buying pressure.")
        elif close_price < vwap:
            alerts.append("Price Below VWAP: Suggests weakness or intraday selling pressure.")

    # 3. Price-Volume Divergence (Trend Exhaustion)
    if len(work) >= 2:
        prev = work.iloc[-2]
        if pd.notna(prev["Close"]) and pd.notna(prev["Volume"]) and prev["Volume"] > 0:
            price_up = close_price > prev["Close"]
            volume_down = volume < prev["Volume"] * 0.5
            if price_up and volume_down:
                alerts.append("Weak Volume on Uptrend: Potential trend exhaustion/reversal risk.")

    if pd.notna(vwap):
        indicators["VWAP"] = vwap
    if pd.notna(close_price):
        indicators["Close"] = close_price

    return alerts, sanitize_for_json(indicators)
