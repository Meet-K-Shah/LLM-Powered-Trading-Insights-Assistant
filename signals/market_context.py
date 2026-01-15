import logging
import pandas as pd

logger = logging.getLogger("market_context_signals")


def compute_signals(
    df: pd.DataFrame,
    ticker: str,
    live_tracker=None,
    buffer_method_name: str = "get_unified_buffer",
    spy_df: pd.DataFrame | None = None,
    vix_df: pd.DataFrame | None = None,
) -> tuple[list[str], dict]:
    """
    Generates alerts by comparing the stock's performance to market indices (SPY and ^VIX).

    Accepts optional pre-fetched `spy_df` / `vix_df` to avoid redundant buffer copies
    when evaluating multiple tickers in a batch.
    """
    alerts: list[str] = []
    indicators: dict = {}

    if spy_df is None or vix_df is None:
        if live_tracker is None:
            return alerts, indicators
        try:
            get_buffer_func = getattr(live_tracker, buffer_method_name)
        except AttributeError:
            logger.error(f"MarketContext: LiveTracker has no method named '{buffer_method_name}'")
            return alerts, indicators
        if spy_df is None:
            spy_df = get_buffer_func("SPY")
        if vix_df is None:
            vix_df = get_buffer_func("^VIX")

    if df.empty or spy_df.empty or vix_df.empty or len(df) < 15:
        return alerts, indicators

    # 1. Relative Strength vs. SPY (S&P 500)
    common_index = df.index.intersection(spy_df.index)
    if len(common_index) < 5:
        return alerts, indicators

    df_compare = df.loc[common_index].tail(5)
    spy_compare = spy_df.loc[common_index].tail(5)

    if len(df_compare) >= 2 and len(spy_compare) >= 2:
        try:
            stock_start = df_compare["Close"].iloc[0]
            spy_start = spy_compare["Close"].iloc[0]
            if stock_start > 0 and spy_start > 0:
                stock_ret = (df_compare["Close"].iloc[-1] / stock_start) - 1
                spy_ret = (spy_compare["Close"].iloc[-1] / spy_start) - 1
                relative_strength = stock_ret - spy_ret

                if relative_strength > 0.005:
                    alerts.append(
                        f"Strong Relative Strength: Outperforming SPY (+{relative_strength * 100:.2f}%) recently."
                    )
                elif relative_strength < -0.005:
                    alerts.append(
                        f"Weak Relative Strength: Underperforming SPY ({relative_strength * 100:.2f}%) recently."
                    )
        except Exception as e:
            logger.warning(f"Failed to calculate Relative Strength for {ticker}: {e}")

    # 2. Risk Sentiment via VIX (Volatility Index)
    vix_common_index = df.index.intersection(vix_df.index)
    if len(vix_common_index) < 15:
        return alerts, indicators

    vix_compare = vix_df.loc[vix_common_index].tail(15)
    if len(vix_compare) == 15:
        try:
            vix_start = vix_compare["Close"].iloc[0]
            if vix_start > 0:
                vix_change = (vix_compare["Close"].iloc[-1] / vix_start) - 1
                if vix_change > 0.03:
                    alerts.append(
                        f"Risk Sentiment Alert: VIX rising quickly (+{vix_change * 100:.1f}%). Increased market fear."
                    )
                elif vix_change < -0.03:
                    alerts.append(
                        f"Risk Sentiment Alert: VIX falling quickly ({vix_change * 100:.1f}%). Decreased market fear."
                    )
        except Exception as e:
            logger.warning(f"Failed to calculate VIX change: {e}")

    return alerts, indicators
