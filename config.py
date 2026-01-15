import os
from dotenv import load_dotenv

load_dotenv()


def _parse_tickers(raw: str) -> list[str]:
    return [t.strip().upper() for t in raw.split(",") if t.strip()]


class Config:
    TICKERS = _parse_tickers(os.getenv("TICKERS", "AAPL,AMZN,GOOGL,MSFT,TSLA"))
    DATA_DIR = os.getenv("DATA_DIR", "./data")
    REFRESH_INTERVAL = int(os.getenv("REFRESH_INTERVAL", 300))

    CONTEXT_TICKERS = ["SPY", "QQQ", "^VIX"]
    # Deterministic order while deduplicating
    ALL_FETCH_TICKERS = list(dict.fromkeys(TICKERS + CONTEXT_TICKERS))

    TICKER_BATCH_SIZE = int(os.getenv("TICKER_BATCH_SIZE", 8))

    CSV_RETENTION_DAYS = int(os.getenv("CSV_RETENTION_DAYS", 30))
    HIST_INTERVAL = os.getenv("HIST_INTERVAL", "5m")
    LIVE_INTERVAL = os.getenv("LIVE_INTERVAL", "5m")

    # LLM Config
    OLLAMA_MODEL_NAME = os.getenv("OLLAMA_MODEL_NAME", "phi3:mini")
    OLLAMA_API_URL = os.getenv("OLLAMA_API_URL", "http://localhost:11434/api/generate")
    OLLAMA_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", 120))
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

    # RAG Config
    EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
    RAG_MAX_CHUNKS = int(os.getenv("RAG_MAX_CHUNKS", 2000))
    RAG_MAX_CONTEXT_CHARS = int(os.getenv("RAG_MAX_CONTEXT_CHARS", 4000))
    RAG_REBUILD_INTERVAL = int(os.getenv("RAG_REBUILD_INTERVAL", 300))
    RAG_CHECK_INTERVAL = int(os.getenv("RAG_CHECK_INTERVAL", 60))

    # News / Sentiment Config
    NEWS_API_KEY = os.getenv("NEWS_API_KEY", "0168c30691224c6885a1cb7cfcc88550")
    NEWS_API_URL = "https://newsapi.org/v2/everything"
    NEWS_REFRESH_INTERVAL = int(os.getenv("NEWS_REFRESH_INTERVAL", 600))

    # Safety & Launcher Throttling
    EMERGENCY_COOLDOWN = int(os.getenv("EMERGENCY_COOLDOWN", 1800))
    INITIAL_FETCH_DELAY = int(os.getenv("INITIAL_FETCH_DELAY", 3))
    STARTUP_COOLDOWN = int(os.getenv("STARTUP_COOLDOWN", 5))

    PROXIES = []


cfg = Config()
