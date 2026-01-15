import logging
from datetime import time
import pandas as pd

from utils import EASTERN_TZ

logger = logging.getLogger("calendar_signals")

RTH_OPEN = time(9, 30, 0)
OPEN_VOL_END = time(10, 0, 0)
CLOSE_VOL_START = time(15, 30, 0)
RTH_CLOSE = time(16, 0, 0)


def compute_signals(df: pd.DataFrame, ticker: str) -> tuple[list[str], dict]:
    """
    Generates alerts based on time-of-day and day-of-week cyclical patterns.
    """
    alerts: list[str] = []
    indicators: dict = {}

    if df is None or df.empty:
        return alerts, indicators

    latest_timestamp_local = df.index[-1].tz_convert(EASTERN_TZ)
    latest_time = latest_timestamp_local.time()
    latest_day = latest_timestamp_local.weekday()

    if RTH_OPEN <= latest_time <= OPEN_VOL_END:
        alerts.append("Market Open Volatility: Expect high liquidity and price swings.")
    elif CLOSE_VOL_START <= latest_time <= RTH_CLOSE:
        alerts.append(
            "Approaching Market Close: Volatility typically increases in the final 30 minutes."
        )

    if latest_day == 0:
        alerts.append("Monday Trading Context: Watch for gap fill or weekend news reaction.")
    elif latest_day == 4:
        alerts.append(
            "Friday Trading Context: Potential for squaring positions or low liquidity near close."
        )

    return alerts, indicators
