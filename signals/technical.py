import logging
import pandas as pd
import pandas_ta as ta

from utils import sanitize_for_json

logger = logging.getLogger("technical_signals")

RSI_OVERSOLD = 30
RSI_OVERBOUGHT = 70
# Tail window large enough for EMA/RSI convergence while avoiding full-history copies
MAX_TA_WINDOW = 300


def _find_col_by_prefix(columns: pd.Index, prefix: str) -> str | None:
    """Resolve indicator column name across pandas-ta versions (e.g. BBL_20_2.0 vs BBL_20_2.0_2.0)."""
    for col in columns:
        if str(col).startswith(prefix):
            return str(col)
    return None


def compute_signals(df: pd.DataFrame, ticker: str) -> tuple[list[str], dict]:
    """
    Generates alerts based on standard technical indicators (RSI, MACD, Bollinger Bands).

    Returns:
        1. alerts (list[str]): Human-readable alert strings.
        2. indicators (dict): Latest raw indicator values (sanitized native floats or None).
    """
    alerts: list[str] = []
    indicators: dict = {}

    if df is None or len(df) < 21 or "Close" not in df.columns:
        return alerts, indicators

    try:
        work = df[["Close"]].tail(MAX_TA_WINDOW).copy()
        work.ta.rsi(close="Close", length=14, append=True)
        work.ta.macd(close="Close", fast=12, slow=26, signal=9, append=True)
        work.ta.bbands(close="Close", length=20, std=2, append=True)
    except Exception as e:
        logger.error(f"Error calculating TA for {ticker}: {e}")
        return alerts, indicators

    latest = work.iloc[-1]

    # Resolve column names dynamically across pandas-ta versions
    rsi_col = _find_col_by_prefix(work.columns, "RSI_14")
    macd_col = _find_col_by_prefix(work.columns, "MACD_12_26_9")
    macds_col = _find_col_by_prefix(work.columns, "MACDs_12_26_9")
    macdh_col = _find_col_by_prefix(work.columns, "MACDh_12_26_9")
    bbl_col = _find_col_by_prefix(work.columns, "BBL_20_")
    bbu_col = _find_col_by_prefix(work.columns, "BBU_20_")
    bbb_col = _find_col_by_prefix(work.columns, "BBB_20_")
    bbp_col = _find_col_by_prefix(work.columns, "BBP_20_")

    # 1. RSI (Momentum Alerts)
    rsi = latest.get(rsi_col) if rsi_col else None
    if pd.notna(rsi):
        if rsi >= RSI_OVERBOUGHT:
            alerts.append(f"RSI Overbought ({rsi:.1f}): Potential short-term correction risk.")
        elif rsi <= RSI_OVERSOLD:
            alerts.append(f"RSI Oversold ({rsi:.1f}): Potential for a short-term bounce.")

    # 2. MACD Crossover (requires >= 2 valid rows of MACD + signal)
    if macd_col and macds_col and len(work) >= 2:
        macd_line = latest.get(macd_col)
        signal_line = latest.get(macds_col)
        prev = work.iloc[-2]
        prev_macd = prev.get(macd_col)
        prev_signal = prev.get(macds_col)

        if all(pd.notna(v) for v in (macd_line, signal_line, prev_macd, prev_signal)):
            if macd_line > signal_line and prev_macd <= prev_signal:
                alerts.append("MACD Bullish Crossover: Short-term momentum shifting upward.")
            elif macd_line < signal_line and prev_macd >= prev_signal:
                alerts.append("MACD Bearish Crossover: Short-term momentum shifting downward.")

    # 3. Bollinger Bands (Volatility and Breakout)
    lower_band = latest.get(bbl_col) if bbl_col else None
    upper_band = latest.get(bbu_col) if bbu_col else None
    close_price = latest.get("Close")

    if all(pd.notna(v) for v in (lower_band, upper_band, close_price)):
        if close_price > upper_band:
            alerts.append(
                f"Bollinger Breakout: Price {close_price:.2f} above Upper Band - high volatility detected."
            )
        elif close_price < lower_band:
            alerts.append(
                f"Bollinger Breakout: Price {close_price:.2f} below Lower Band - high volatility detected."
            )

    raw_indicators = {
        "RSI_14": rsi,
        "MACD_12_26_9": latest.get(macd_col) if macd_col else None,
        "MACDs_12_26_9": latest.get(macds_col) if macds_col else None,
        "MACDh_12_26_9": latest.get(macdh_col) if macdh_col else None,
        "BBL_20_2.0": lower_band,
        "BBU_20_2.0": upper_band,
        "BBB_20_2.0": latest.get(bbb_col) if bbb_col else None,
        "BBP_20_2.0": latest.get(bbp_col) if bbp_col else None,
    }
    indicators = sanitize_for_json(raw_indicators)
    return alerts, indicators
