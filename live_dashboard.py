#!/usr/bin/env python3

"""
Unified Live Stock Dashboard — Phase 2 (Optimized)

Features:
- Mtime-cached CSV, alert, and news loaders for sub-millisecond UI callbacks.
- Slim pre-aggregated dcc.Store payloads (30-min/Daily for historical, tail RTH for live).
- Latest-day RTH volume on ticker cards and pipeline-accurate alert timestamps.
- Thread-safe, ticker-aware FAISS RAG retrieval with live snapshot & news grounding.
- Non-blocking loading indicator and trimmed conversation history for local Ollama speed.
"""

import json
import logging
import os
import threading
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import diskcache
import numpy as np
import pandas as pd
import plotly.graph_objs as go
import torch  # Import torch before faiss on macOS to prevent libomp SIGSEGV
import faiss
from dash import Dash, DiskcacheManager, Input, Output, State, callback, dcc, html

from config import cfg
from utils import (
    EASTERN_TZ,
    LLMInterface,
    filter_rth,
    load_embedding_model,
    load_unified_csv,
    match_tickers_in_text,
    resample_ohlcv,
)

cache = diskcache.Cache("./cache", timeout=120)
long_callback_manager = DiskcacheManager(cache)

DATA_PATH = Path(cfg.DATA_DIR)

logging.basicConfig(
    level=getattr(logging, cfg.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("live_dashboard")

app = Dash(__name__, background_callback_manager=long_callback_manager)
server = app.server

llm = LLMInterface()

# =====================================================
# RAG: Global model & thread-safe index cache
# =====================================================

RAG_INDEX_FILE = DATA_PATH / "stock_index.faiss"
RAG_TEXTS_FILE = DATA_PATH / "stock_texts.json"
NEWS_JSON_FILE = DATA_PATH / "news_headlines.json"
ALERTS_JSON_FILE = DATA_PATH / "live_alerts.json"

EMBEDDING_MODEL_NAME = cfg.EMBEDDING_MODEL_NAME
MAX_RAG_CHARS = cfg.RAG_MAX_CONTEXT_CHARS
MAX_CHAT_HISTORY_TURNS = 6

_rag_lock = threading.Lock()
_file_cache_lock = threading.Lock()

_csv_cache: dict[str, tuple[tuple[int, int], pd.DataFrame]] = {}
_json_cache: dict[Path, tuple[tuple[int, int], object]] = {}

logger.info(f"Loading embedding model '{EMBEDDING_MODEL_NAME}' globally...")
try:
    embedding_model_cache = load_embedding_model(EMBEDDING_MODEL_NAME)
    logger.info("Embedding model loaded successfully.")
except Exception as e:
    logger.error(f"FATAL: Could not load SentenceTransformer model. RAG will fail. Error: {e}")
    embedding_model_cache = None

logger.info("Loading RAG index and text files into memory...")
try:
    if RAG_INDEX_FILE.exists() and RAG_TEXTS_FILE.exists():
        rag_index_cache = faiss.read_index(str(RAG_INDEX_FILE))
        with open(RAG_TEXTS_FILE, "r", encoding="utf-8") as f:
            rag_texts_cache = json.load(f)
        rag_index_load_time = os.path.getmtime(RAG_INDEX_FILE)
        logger.info(f"Successfully loaded RAG index and {len(rag_texts_cache)} text chunks.")
    else:
        rag_index_cache = None
        rag_texts_cache = None
        rag_index_load_time = 0.0
        logger.warning("RAG index or text file not found. Chat will have no context.")
except Exception as e:
    logger.error(f"FATAL: Could not load RAG files. RAG will fail. Error: {e}")
    rag_index_cache = None
    rag_texts_cache = None
    rag_index_load_time = 0.0


def _ensure_rag_index_loaded() -> tuple[object | None, list[str] | None, str | None]:
    """Thread-safe self-healing loader/reloader for the FAISS index and text chunks."""
    global rag_index_cache, rag_texts_cache, rag_index_load_time

    if not (RAG_INDEX_FILE.exists() and RAG_TEXTS_FILE.exists()):
        return None, None, "No data in RAG index. Please wait for pipeline to run."

    try:
        current_mtime = os.path.getmtime(RAG_INDEX_FILE)
        with _rag_lock:
            if rag_index_cache is None or current_mtime > rag_index_load_time:
                logger.info("Reloading updated RAG index from disk...")
                new_index = faiss.read_index(str(RAG_INDEX_FILE))
                with open(RAG_TEXTS_FILE, "r", encoding="utf-8") as f:
                    new_texts = json.load(f)
                rag_index_cache = new_index
                rag_texts_cache = new_texts
                rag_index_load_time = current_mtime
                logger.info(f"RAG index reloaded successfully ({len(rag_texts_cache)} chunks).")
            return rag_index_cache, rag_texts_cache, None
    except Exception as e:
        logger.error(f"Failed to load RAG index from disk: {e}")
        with _rag_lock:
            rag_index_cache = None
            rag_texts_cache = None
            rag_index_load_time = 0.0
        return None, None, f"Error loading RAG index: {e}"


def _build_live_grounding_snippet(target_tickers: list[str]) -> str:
    """Build a concise real-time snapshot of alerts, indicators, and news for target tickers."""
    all_alerts = load_alerts()
    all_articles = load_news_headlines()
    sections: list[str] = []

    for t in target_tickers:
        t_alerts = all_alerts.get(t)
        if t_alerts:
            updated = t_alerts.get("updated_at", "recent")
            live_ind = t_alerts.get("live_indicators") or {}
            hist_ind = t_alerts.get("historical_indicators") or {}
            close_v = live_ind.get("Close") or hist_ind.get("Close")
            rsi_v = live_ind.get("RSI_14") if live_ind.get("RSI_14") is not None else hist_ind.get("RSI_14")
            vwap_v = live_ind.get("VWAP") if live_ind.get("VWAP") is not None else hist_ind.get("VWAP")
            macd_h = live_ind.get("MACDh_12_26_9") if live_ind.get("MACDh_12_26_9") is not None else hist_ind.get("MACDh_12_26_9")

            metrics = []
            if close_v is not None:
                metrics.append(f"Close=${close_v:.2f}")
            if rsi_v is not None:
                metrics.append(f"RSI(14)={rsi_v:.1f}")
            if macd_h is not None:
                metrics.append(f"MACD_Hist={macd_h:.3f}")
            if vwap_v is not None:
                metrics.append(f"VWAP=${vwap_v:.2f}")

            live_msgs = t_alerts.get("live") or []
            hist_msgs = t_alerts.get("historical") or []
            line = f"[Live Status for {t} @ {updated}] " + ", ".join(metrics)
            if live_msgs:
                line += " | Live 5m Alerts: " + "; ".join(live_msgs[:4])
            if hist_msgs:
                line += " | 30m Alerts: " + "; ".join(hist_msgs[:4])
            sections.append(line)

        matched_news = [
            a.get("title")
            for a in all_articles
            if a.get("title") and t in match_tickers_in_text(a["title"], [t])
        ][:3]
        if matched_news:
            sections.append(f"[Recent News for {t}] " + " | ".join(matched_news))

    return "\n".join(sections)


def search_rag_index(query: str, target_tickers: list[str] | None = None, k: int = 8) -> str:
    """
    Embeds a query, retrieves top-k FAISS chunks prioritized by target tickers,
    and combines them with live indicator/alert/news grounding within MAX_RAG_CHARS.
    """
    if embedding_model_cache is None:
        logger.error("Embedding model is not loaded. Check startup logs.")
        return "Error: Embedding model is not loaded."

    index, texts, err = _ensure_rag_index_loaded()
    if err:
        return err
    if index is None or not texts:
        return "No data in RAG index. Please wait for pipeline to run."

    try:
        query_vector = np.asarray(
            embedding_model_cache.encode([query], normalize_embeddings=True),
            dtype="float32",
        )
        effective_k = min(max(k, 1), len(texts))
        with _rag_lock:
            _, indices = index.search(query_vector, effective_k)
            raw_results = [texts[i] for i in indices[0] if 0 <= i < len(texts)]

        # Prioritize chunks matching target tickers or market context (SPY, ^VIX)
        if target_tickers:
            focus_set = list(dict.fromkeys(target_tickers + ["SPY", "^VIX"]))
            prioritized = [c for c in raw_results if match_tickers_in_text(c, target_tickers)]
            context_chunks = [
                c for c in raw_results
                if c not in prioritized and match_tickers_in_text(c, focus_set)
            ]
            other_chunks = [c for c in raw_results if c not in prioritized and c not in context_chunks]
            ordered_chunks = (prioritized + context_chunks + other_chunks)[:5]
        else:
            ordered_chunks = raw_results[:4]

        live_snippet = _build_live_grounding_snippet(target_tickers or [])
        parts = []
        if live_snippet:
            parts.append(live_snippet)
        parts.extend(ordered_chunks)

        context = "\n\n".join(parts)
        if len(context) > MAX_RAG_CHARS:
            logger.info(
                f"RAG: Truncating context from {len(context)} to {MAX_RAG_CHARS} chars before sending to LLM."
            )
            context = context[:MAX_RAG_CHARS]

        return context
    except Exception as e:
        logger.error(f"Error during RAG search: {e}")
        return "Error searching RAG index."


# =====================================================
# MTIME-CACHED FILE LOADERS
# =====================================================

def _stat_sig(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
        return (st.st_mtime_ns, st.st_size)
    except FileNotFoundError:
        return None


def load_data(ticker: str) -> pd.DataFrame:
    """Loads unified `<TICKER>.csv` with mtime-based in-memory caching."""
    path = DATA_PATH / f"{ticker}.csv"
    sig = _stat_sig(path)
    if sig is None:
        if ticker in cfg.TICKERS:
            logger.warning(f"Unified data file {ticker}.csv not found.")
        return pd.DataFrame()

    with _file_cache_lock:
        cached = _csv_cache.get(ticker)
        if cached and cached[0] == sig:
            return cached[1]

    df = load_unified_csv(ticker, DATA_PATH)
    with _file_cache_lock:
        _csv_cache[ticker] = (sig, df)
    return df


def _load_json_cached(path: Path, default):
    sig = _stat_sig(path)
    if sig is None or sig[1] == 0:
        return default

    with _file_cache_lock:
        cached = _json_cache.get(path)
        if cached and cached[0] == sig:
            return cached[1]

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        with _file_cache_lock:
            _json_cache[path] = (sig, data)
        return data
    except json.JSONDecodeError as e:
        logger.warning(f"Dashboard: Failed to decode {path}. Error: {e}")
        return default
    except Exception as e:
        logger.error(f"Dashboard: Failed to read {path}: {e}")
        return default


def load_news_headlines() -> list:
    data = _load_json_cached(NEWS_JSON_FILE, [])
    return data if isinstance(data, list) else []


def load_alerts() -> dict:
    if not ALERTS_JSON_FILE.exists():
        logger.warning(f"Dashboard: {ALERTS_JSON_FILE} not found. Waiting for pipeline.")
        return {}
    data = _load_json_cached(ALERTS_JSON_FILE, {})
    return data if isinstance(data, dict) else {}


def get_col(df: pd.DataFrame, col: str, fill_na=None) -> pd.Series:
    if df is None or df.empty or col not in df.columns:
        return pd.Series(dtype=float)
    s = pd.to_numeric(df[col], errors="coerce")
    if s.empty:
        return pd.Series(dtype=float)
    return s.fillna(fill_na) if fill_na is not None else s.dropna()


# =====================================================
# LAYOUT
# =====================================================

app.layout = html.Div(
    [
        dcc.Store(id="chat-history-store", storage_type="memory", data=[]),
        dcc.Store(id="hist-data-store", storage_type="memory"),
        dcc.Store(id="live-data-store", storage_type="memory"),
        dcc.Store(id="hist-alerts-store", storage_type="memory"),
        dcc.Store(id="live-alerts-store", storage_type="memory"),
        html.Div(
            [
                html.H1(
                    "📈 Live Stock Dashboard",
                    style={"textAlign": "center", "marginBottom": "20px"},
                ),
                html.Div(
                    id="ticker-cards",
                    style={
                        "display": "flex",
                        "flexWrap": "wrap",
                        "justifyContent": "space-evenly",
                        "gap": "15px",
                        "padding": "10px",
                        "marginBottom": "20px",
                    },
                ),
                html.Hr(),
                html.Div(
                    [
                        html.Label("Select Ticker:", style={"fontWeight": "bold"}),
                        dcc.Dropdown(
                            id="ticker-dropdown",
                            options=[{"label": t, "value": t} for t in cfg.TICKERS],
                            value=cfg.TICKERS[0],
                            clearable=False,
                        ),
                    ],
                    style={"width": "300px", "margin": "0 auto 30px auto"},
                ),
                html.H3("Key Live Indicators (5-Min)", style={"textAlign": "center"}),
                html.Div(
                    id="key-indicators-panel",
                    style={
                        "display": "flex",
                        "justifyContent": "space-evenly",
                        "padding": "15px",
                        "marginBottom": "30px",
                        "border": "1px solid #ddd",
                        "borderRadius": "8px",
                        "backgroundColor": "#f9f9f9",
                    },
                ),
                html.Div(
                    [
                        html.Div(
                            [
                                html.H3(
                                    "Historical Price (30-Day, 30-Min Resampled)",
                                    style={"textAlign": "center"},
                                ),
                                dcc.Graph(id="price-chart-hist", style={"height": "350px"}),
                                html.H3(
                                    "Historical Volume (30-Day, Daily)",
                                    style={"textAlign": "center"},
                                ),
                                dcc.Graph(id="volume-chart-hist", style={"height": "250px"}),
                                html.H3("Historical Alerts (30-Min)"),
                                html.Div(
                                    id="alerts-panel-hist",
                                    style={
                                        "whiteSpace": "pre-wrap",
                                        "height": "150px",
                                        "overflowY": "scroll",
                                        "border": "1px solid #ccc",
                                        "padding": "10px",
                                        "backgroundColor": "#fff",
                                    },
                                ),
                            ],
                            style={
                                "width": "49%",
                                "display": "inline-block",
                                "verticalAlign": "top",
                            },
                        ),
                        html.Div(
                            [
                                html.H3(
                                    "Live Price (RTH, Last 30 Candles - 5 Min)",
                                    style={"textAlign": "center"},
                                ),
                                dcc.Graph(id="price-chart-live", style={"height": "350px"}),
                                html.H3(
                                    "Live Volume (RTH, Last 30 Candles - 5 Min)",
                                    style={"textAlign": "center"},
                                ),
                                dcc.Graph(id="volume-chart-live", style={"height": "250px"}),
                                html.H3("Live Intraday Alerts (5-Min RTH)"),
                                html.Div(
                                    id="alerts-panel-live",
                                    style={
                                        "whiteSpace": "pre-wrap",
                                        "height": "150px",
                                        "overflowY": "scroll",
                                        "border": "1px solid #ccc",
                                        "padding": "10px",
                                        "backgroundColor": "#fff",
                                    },
                                ),
                                html.H3(
                                    "Recent News Headlines",
                                    style={"textAlign": "center", "marginTop": "20px"},
                                ),
                                html.Div(
                                    id="news-headlines-panel",
                                    style={
                                        "height": "150px",
                                        "overflowY": "scroll",
                                        "border": "1px solid #ccc",
                                        "padding": "10px",
                                        "backgroundColor": "#fff",
                                    },
                                ),
                            ],
                            style={
                                "width": "49%",
                                "display": "inline-block",
                                "verticalAlign": "top",
                            },
                        ),
                    ],
                    style={
                        "display": "flex",
                        "justifyContent": "space-between",
                        "marginTop": "20px",
                    },
                ),
                html.H2("💬 RAG-Enabled Chat", style={"marginTop": "40px"}),
                dcc.Loading(
                    id="llm-loading",
                    type="default",
                    children=html.Div(
                        id="llm-response",
                        style={
                            "whiteSpace": "pre-wrap",
                            "marginTop": "10px",
                            "height": "300px",
                            "overflowY": "scroll",
                            "border": "1px solid #ccc",
                            "padding": "10px",
                            "backgroundColor": "#fff",
                        },
                    ),
                ),
                dcc.Textarea(
                    id="llm-prompt",
                    placeholder="Ask about 5-min data, 30-min data, or news...",
                    style={"width": "100%", "height": 60, "marginTop": "10px"},
                ),
                html.Button(
                    "Send",
                    id="llm-send",
                    n_clicks=0,
                    style={
                        "padding": "10px 20px",
                        "backgroundColor": "#007bff",
                        "color": "white",
                        "border": "none",
                        "borderRadius": "5px",
                        "cursor": "pointer",
                        "marginTop": "10px",
                    },
                ),
                dcc.Interval(
                    id="interval",
                    interval=cfg.REFRESH_INTERVAL * 1000,
                    n_intervals=0,
                ),
            ],
            style={"maxWidth": "1200px", "margin": "20px auto", "padding": "0 20px"},
        ),
    ]
)

# =====================================================
# CALLBACK: Ticker Cards & Slim Global Data Store Update
# =====================================================


def _serialize_series_payload(series: pd.Series) -> dict[str, list]:
    return {
        "x": [ts.isoformat() for ts in series.index],
        "y": [float(v) for v in series.values],
    }


@callback(
    Output("ticker-cards", "children"),
    Output("hist-data-store", "data"),
    Output("live-data-store", "data"),
    Output("hist-alerts-store", "data"),
    Output("live-alerts-store", "data"),
    Input("interval", "n_intervals"),
)
def update_cards_and_global_stores(n):
    logger.info("Master data load: Updating cards and slim dcc.Stores...")

    cards = []
    hist_data_store = {}
    live_data_store = {}
    hist_alerts_store = {}
    live_alerts_store = {}

    all_alerts = load_alerts()

    for t in cfg.TICKERS:
        df_unified = load_data(t)
        df_rth = filter_rth(df_unified) if not df_unified.empty else pd.DataFrame()

        # Pre-aggregate slim store payloads (avoids shipping 30-day 5m JSON twice over HTTP)
        if not df_unified.empty:
            df_30min = resample_ohlcv(df_unified, "30min")
            close_30m = get_col(df_30min, "Close")
            daily_vol = df_unified["Volume"].resample("D").sum()
            daily_vol = daily_vol[daily_vol > 0]
            hist_data_store[t] = {
                "price": _serialize_series_payload(close_30m),
                "volume": _serialize_series_payload(daily_vol),
            }

        if not df_rth.empty:
            df_tail = df_rth.tail(60)
            live_close = get_col(df_tail, "Close")
            live_vol = get_col(df_tail, "Volume", fill_na=0)
            live_data_store[t] = {
                "rth_count": len(df_rth),
                "price": _serialize_series_payload(live_close.tail(30)),
                "volume": _serialize_series_payload(live_vol.tail(30)),
            }

        ticker_alerts = all_alerts.get(t, {})
        new_live_alerts = ticker_alerts.get("live", [])
        new_hist_alerts = ticker_alerts.get("historical", [])
        new_live_indicators = ticker_alerts.get("live_indicators", {})
        new_hist_indicators = ticker_alerts.get("historical_indicators", {})
        updated_at = ticker_alerts.get("updated_at", "")

        live_alerts_store[t] = {
            "alerts": new_live_alerts,
            "indicators": new_live_indicators,
            "updated_at": updated_at,
        }
        hist_alerts_store[t] = {
            "alerts": new_hist_alerts,
            "indicators": new_hist_indicators,
            "updated_at": updated_at,
        }

        close_all_rth = get_col(df_rth, "Close")
        if close_all_rth.empty:
            price_display, volume_display, alert_text = "N/A", "N/A", "Market Closed / No Data"
        else:
            price_display = f"${float(close_all_rth.iloc[-1]):.2f}"
            # Sum volume only for the latest RTH trading day
            rth_dates = df_rth.index.tz_convert(EASTERN_TZ).date
            latest_day = rth_dates[-1]
            latest_day_vol = get_col(df_rth[rth_dates == latest_day], "Volume", fill_na=0)
            volume_display = f"{int(latest_day_vol.sum()):,}"
            alert_text = new_live_alerts[0] if new_live_alerts else "None"

        cards.append(
            html.Div(
                [
                    html.H3(t, style={"fontSize": "1.2em", "margin": "0 0 5px 0"}),
                    html.P(
                        f"Price: {price_display}",
                        style={"fontSize": "1.1em", "fontWeight": "bold"},
                    ),
                    html.P(
                        f"RTH Volume (Latest Day): {volume_display}",
                        style={"fontSize": "0.9em", "color": "#555"},
                    ),
                    html.P(
                        f"Alert: {alert_text}",
                        style={"fontSize": "0.8em", "color": "#999"},
                    ),
                ],
                style={
                    "border": "1px solid #ddd",
                    "padding": "10px",
                    "borderRadius": "5px",
                    "minWidth": "200px",
                    "flex": "1 1 300px",
                    "backgroundColor": "#fff",
                    "boxShadow": "2px 2px 5px rgba(0,0,0,0.05)",
                },
            )
        )

    return (
        cards,
        hist_data_store,
        live_data_store,
        hist_alerts_store,
        live_alerts_store,
    )


# =====================================================
# CALLBACK: Historical Charts
# =====================================================


@callback(
    Output("price-chart-hist", "figure"),
    Output("volume-chart-hist", "figure"),
    Output("alerts-panel-hist", "children"),
    Input("ticker-dropdown", "value"),
    Input("hist-data-store", "data"),
    Input("hist-alerts-store", "data"),
)
def update_hist_charts(ticker, hist_data_store, hist_alerts_dict):
    payload = hist_data_store.get(ticker) if hist_data_store else None

    if not payload or not payload.get("price", {}).get("x"):
        price_fig = go.Figure().update_layout(
            title=f"{ticker} 30-Day Price (30-Min Resampled)",
            template="plotly_white",
            annotations=[{"text": "No Historical Data Available", "showarrow": False}],
        )
        vol_fig = go.Figure().update_layout(
            title=f"{ticker} 30-Day Daily Volume",
            template="plotly_white",
            annotations=[{"text": "No Historical Volume Available", "showarrow": False}],
        )
        return price_fig, vol_fig, "No historical alerts found."

    price_x = pd.to_datetime(payload["price"]["x"], utc=True)
    price_y = payload["price"]["y"]
    vol_x = pd.to_datetime(payload["volume"]["x"], utc=True)
    vol_y = payload["volume"]["y"]

    alerts_list = []
    if hist_alerts_dict and ticker in hist_alerts_dict:
        alerts_list = hist_alerts_dict[ticker].get("alerts", [])
    alerts_text = (
        "\n".join([f"Historical - {a}" for a in alerts_list[-20:]])
        if alerts_list
        else "No historical alerts found."
    )

    price_fig = go.Figure()
    price_fig.add_trace(go.Scatter(x=price_x, y=price_y, mode="lines", name="Close"))
    price_fig.update_layout(
        title=f"{ticker} 30-Day Price (30-Min Resampled)",
        xaxis_title="Datetime (UTC)",
        yaxis_title="Price",
        template="plotly_white",
    )

    vol_fig = go.Figure()
    if len(vol_x) > 0:
        vol_fig.add_trace(go.Bar(x=vol_x, y=vol_y, name=f"Volume ({ticker})"))
    vol_fig.update_layout(
        title=f"{ticker} 30-Day Daily Volume",
        xaxis_title="Date",
        yaxis_title="Total Volume",
        template="plotly_white",
    )

    return price_fig, vol_fig, alerts_text


# =====================================================
# CALLBACK: Live Charts
# =====================================================


def _format_indicator(name: str, value, unit: str = ""):
    if value is None or pd.isna(value):
        return html.Div(
            [html.P(name), html.P("N/A", style={"color": "#999"})],
            style={"textAlign": "center"},
        )
    display_value = f"{value:.2f}{unit}"
    color = "#333"
    if name == "RSI (14)":
        display_value = f"{value:.1f}"
        if value >= 70:
            color = "red"
        elif value <= 30:
            color = "green"
    elif name == "MACD Hist.":
        if value > 0.01:
            color = "green"
        elif value < -0.01:
            color = "red"
    elif name == "VWAP Diff.":
        display_value = f"{value * 100:.2f}%"
        if value > 0:
            color = "green"
        elif value < 0:
            color = "red"
    elif name == "BBand Width %":
        display_value = f"{value:.2f}%"

    return html.Div(
        [
            html.P(name, style={"fontWeight": "bold", "margin": "0"}),
            html.P(
                display_value,
                style={"color": color, "fontSize": "1.4em", "margin": "5px 0"},
            ),
        ],
        style={"textAlign": "center"},
    )


@callback(
    Output("price-chart-live", "figure"),
    Output("volume-chart-live", "figure"),
    Output("alerts-panel-live", "children"),
    Output("key-indicators-panel", "children"),
    Output("news-headlines-panel", "children"),
    Input("ticker-dropdown", "value"),
    Input("live-data-store", "data"),
    Input("live-alerts-store", "data"),
)
def update_live_charts(ticker, live_data_store, live_alerts_dict):
    all_articles = load_news_headlines()
    ticker_articles = [
        a
        for a in all_articles
        if a.get("title") and ticker in match_tickers_in_text(a["title"], [ticker])
    ]

    if not ticker_articles:
        news_elements = [
            html.P(
                "No recent news headlines found for this ticker.",
                style={"color": "#999", "padding": "10px"},
            )
        ]
    else:
        news_elements = [
            html.Div(
                [
                    html.A(
                        article.get("title", "No Title"),
                        href=article.get("url", "#"),
                        target="_blank",
                        style={
                            "fontWeight": "bold",
                            "textDecoration": "none",
                            "fontSize": "0.9em",
                        },
                    ),
                    html.P(
                        f"{(article.get('source') or {}).get('name', 'Unknown Source')} - "
                        f"{article.get('publishedAt', '')}",
                        style={"fontSize": "0.8em", "color": "#777", "margin": "2px 0 10px 0"},
                    ),
                ],
                style={"borderBottom": "1px solid #eee", "paddingBottom": "5px", "marginBottom": "5px"},
            )
            for article in ticker_articles[:10]
        ]

    payload = live_data_store.get(ticker) if live_data_store else None
    if not payload or not payload.get("price", {}).get("x"):
        empty_fig = go.Figure().update_layout(
            template="plotly_white", title="Market Closed or No RTH Data Yet."
        )
        return (
            empty_fig,
            empty_fig,
            "Market Closed. No RTH alerts.",
            html.P("Market Closed or No RTH Data.", style={"textAlign": "center"}),
            news_elements,
        )

    rth_count = payload.get("rth_count", 0)
    sufficient_data_for_indicators = rth_count >= 21

    alerts_list = []
    indicators = {}
    updated_at = ""
    if live_alerts_dict and ticker in live_alerts_dict:
        alerts_list = live_alerts_dict[ticker].get("alerts", [])
        updated_at = live_alerts_dict[ticker].get("updated_at", "")
        if sufficient_data_for_indicators:
            indicators = live_alerts_dict[ticker].get("indicators", {})

    stamp = f"{updated_at} - " if updated_at else ""
    alerts_text = (
        "\n".join([f"{stamp}{a}" for a in alerts_list[-20:]])
        if alerts_list
        else "No RTH alerts yet"
    )

    if not sufficient_data_for_indicators:
        indicator_elements = [
            html.P(
                "Need 21 data points (approx. 1h 45m after open) for indicators.",
                style={"textAlign": "center"},
            )
        ]
    else:
        rsi = indicators.get("RSI_14")
        macd_hist = indicators.get("MACDh_12_26_9")
        bb_width_pct = indicators.get("BBB_20_2.0")
        vwap = indicators.get("VWAP")
        latest_close = indicators.get("Close")

        vwap_diff = (
            (latest_close - vwap) / vwap
            if vwap is not None and latest_close is not None and vwap > 0
            else None
        )

        indicator_elements = [
            _format_indicator("RSI (14)", rsi),
            _format_indicator("MACD Hist.", macd_hist),
            _format_indicator("BBand Width %", bb_width_pct),
            _format_indicator("VWAP Diff.", vwap_diff),
        ]

    price_x = pd.to_datetime(payload["price"]["x"], utc=True).tz_convert(EASTERN_TZ)
    price_y = payload["price"]["y"]
    vol_x = pd.to_datetime(payload["volume"]["x"], utc=True).tz_convert(EASTERN_TZ)
    vol_y = payload["volume"]["y"]

    price_fig = go.Figure()
    price_fig.add_trace(go.Scatter(x=price_x, y=price_y, mode="lines", name="Close"))
    price_fig.update_layout(
        title=f"{ticker} Live Price (RTH, Last {len(price_y)} Candles)",
        xaxis_title="Time (ET)",
        yaxis_title="Price",
        template="plotly_white",
    )

    vol_fig = go.Figure()
    if len(vol_x) > 0:
        vol_fig.add_trace(go.Bar(x=vol_x, y=vol_y, name=f"Volume ({ticker})"))
    vol_fig.update_layout(
        title=f"{ticker} Live Volume (RTH, Last {len(vol_y)} Candles)",
        xaxis_title="Time (ET)",
        yaxis_title="Volume",
        yaxis=dict(type="linear", autorange=True),
        template="plotly_white",
    )

    return price_fig, vol_fig, alerts_text, indicator_elements, news_elements


# =====================================================
# CHAT LOGIC
# =====================================================


@callback(
    Output("llm-response", "children"),
    Input("chat-history-store", "data"),
)
def update_chat_display(chat_history):
    if not chat_history:
        return []
    messages = []
    for msg in chat_history:
        if msg.get("role") == "user":
            messages.append(
                html.P(f"You: {msg.get('content')}", style={"fontWeight": "bold"})
            )
        elif msg.get("role") == "assistant":
            messages.append(
                dcc.Markdown(
                    f"Analyst: {msg.get('content')}",
                    style={"whiteSpace": "pre-wrap", "marginTop": "5px", "marginBottom": "15px"},
                )
            )
    return messages


@callback(
    Output("chat-history-store", "data"),
    Output("llm-prompt", "value"),
    Input("llm-send", "n_clicks"),
    State("llm-prompt", "value"),
    State("chat-history-store", "data"),
    State("ticker-dropdown", "value"),
    prevent_initial_call=True,
)
def chat_llm(n_clicks, prompt, chat_history, current_ticker):
    if not prompt or not prompt.strip():
        return chat_history, ""

    chat_history = chat_history or []
    new_history = chat_history + [{"role": "user", "content": prompt}]

    short = " ".join(prompt.lower().strip(".,!? ").split())
    light_phrases = {
        "hi", "hello", "hey",
        "thanks", "thank you", "thx",
        "ok", "okay", "k",
        "good", "great", "nice",
        "cool", "awesome",
    }
    if len(prompt.split()) <= 4 and short in light_phrases:
        fast_reply = (
            f"Currently focusing on **{current_ticker}**. "
            "Ask a specific question about price, volume, or news to get a detailed analysis."
        )
        return new_history + [{"role": "assistant", "content": fast_reply}], ""

    vague_phrases = {
        "yes", "yeah", "yep", "sure", "go on",
        "tell me more", "continue", "elaborate", "explain",
    }
    explicit_tickers = match_tickers_in_text(prompt, cfg.ALL_FETCH_TICKERS)
    target_tickers = explicit_tickers if explicit_tickers else [current_ticker]

    if short in vague_phrases:
        search_query = f"Latest news, price, and technical analysis for {current_ticker}"
    else:
        search_query = (
            prompt
            if explicit_tickers
            else f"{current_ticker}: {prompt}"
        )

    retrieved_context = search_rag_index(search_query, target_tickers=target_tickers, k=8)

    recent_history = new_history[-MAX_CHAT_HISTORY_TURNS:]
    history_str = "\n".join([f"{msg['role']}: {msg['content']}" for msg in recent_history])

    payload = f"""
System: You are a professional, friendly, and highly efficient financial analyst for a stock dashboard.
Your goal is to provide clear, direct, and non-redundant answers to the investor.

RULES:
1. START DIRECTLY: Begin your response immediately with the direct answer to the user's latest question. Do not include greetings.
2. STAY CONCISE: Be professional and concise. Focus only on the new analysis or facts needed to answer the current question.
3. SOURCE ONLY: Answer based only on the provided context AND the conversation history. If the answer is not in the context, say "I do not have that specific information in my data files."
4. USE HOOKS: If the context contains an "Insight/Hook", include that full hook question as the last sentence.
5. SYNTHESIZE SIGNALS: Explicitly synthesize data from Technical, Volume, Market Context, Sentiment, Calendar when available.
6. INTERPRET YES: If the user's latest input is a simple affirmation (e.g., "Yes"), elaborate on the LAST hook question.
7. CLARITY ON DATES: Always explicitly state the ticker and date when citing closing prices or technical analysis.
8. ACTIONABLE TONE: Maintain a confident, helpful, objective tone. Do not say "I think" or "maybe".
9. RISK DISCLAIMER: If suggesting market movement, add a brief warning that this is not financial advice.
10. DATA INTEGRITY: If context is ambiguous, say data is inconclusive but list known facts.
11. AVOID REPETITION: Never repeat the exact same hook question if the user has already acknowledged it.
12. FOCUS SHIFT: If the user shifts topic to another ticker, address the new query immediately.
13. VOLUME CONTEXT: Frame volume in terms of liquidity or investor interest, not just the raw number.
14. TREND TIMELINE: When describing a trend, specify if it is short-term or long-term.
15. NO GENERIC CHAT: Do not engage in chitchat unless it is part of a substantive question.
16. CONTEXT PRIORITY: The user is currently viewing {current_ticker} on the dashboard. Treat this as default if the question is vague, unless they explicitly ask about another ticker.
17. IF HOOK ANSWERED: After answering a hook, end with a new generic follow-up question like "What other ticker would you like to review?".

Conversation History:
---
{history_str}
---

Context from data files (for the user's latest question):
---
{retrieved_context}
---

Helpful Analyst Answer (for the latest User question only):
"""

    try:
        resp = llm.generate(payload)
        final_history = new_history + [{"role": "assistant", "content": resp}]
    except Exception as e:
        logger.error(f"LLM Error: {e}")
        final_history = new_history + [
            {
                "role": "assistant",
                "content": "Sorry, I encountered an error. Please try again.",
            }
        ]

    return final_history, ""


if __name__ == "__main__":
    logger.info("Starting dashboard at http://127.0.0.1:8050")
    app.run(debug=False)
