# Live Stock Analysis Agent & Agentic RAG

## 1. Project Objective

This project is a multi-service application that fetches live stock prices (5-minute
level), processes historical logs using Retrieval-Augmented Generation (RAG),
and generates natural-language explanations using an LLM.

It integrates LLMs with real-world, time-series data to deliver insights and provide
multi-factor alert notifications via a live web dashboard.

---

## 2. Core Features

* Multi-Factor Alert Engine: Calculates real-time signals based on Technical
  Indicators, Volume Metrics, Market Context (SPY, ^VIX), Calendar/Cyclical Patterns,
  and News Sentiment.
* Resilient Data Pipeline: Uses a single bulk API call each cycle to fetch
  intraday data for all tickers at once, then appends only the missing bars.
* Atomic & Orchestrated: Uses os.replace for atomic data and JSON saves to
  prevent race conditions. News fetching runs serially to guarantee fresh sentiment
  data before alerts trigger.
* RAG Pipeline: Indexes resampled historical stock logs plus news headlines as
  a knowledge base. The index auto-reloads dynamically when new data is detected.
* LLM-Powered Insights: Generates natural-language explanations of trends,
  anomalies, and movements using the retrieved context via a local Ollama model.
* Stateful but Non-Blocking UI: Dash UI uses dcc.Store to cache data and a
  cached embedding model with trimmed RAG context to keep the chat responsive on
  local machines.

---

## 3. Technology Stack

* Core Env: python-dotenv, conda, subprocess, threading
* Data Handling: pandas, pandas-ta, yfinance, requests
* AI/ML: Ollama (local), sentence-transformers, FAISS, RAG-style retrieval
* Web/UI: Dash, Plotly, diskcache
* Storage: Local data/ directory (CSVs, JSONs, FAISS index)

---

## 4. Project Architecture

The project is structured around three independent services managed by a master
launcher.

### Master Launcher: run_all.py

The single entry point for the environment.

* Best-Effort Initial Backfill: On startup, checks for unified <TICKER>.csv
  files and attempts to fetch recent historical data once per ticker. Any tickers
  that cannot be fetched are logged and skipped, but the dashboard and pipeline
  still start using the data that is available.
* Service Launch: Uses subprocess to launch the Dashboard, Pipeline, and
  RAG Indexer. Each runs in its own thread/process.
* Shutdown: Handles SIGINT / SIGTERM to cleanly terminate all child
  processes and stop the background loops.

### Data Ingestion & Alerts: phase2_pipeline.py

The core service for data and alerts (runs on a configurable interval).

* Mechanism: Performs a single bulk yfinance call (for example, period="1d",
  interval="5m") for all tickers to ensure consistent intraday data.
* Incremental Update: Appends only missing bars to the unified
  <TICKER>.csv, pruning rows older than CSV_RETENTION_DAYS.
* Adaptive Cooldown: If the bulk fetch fails (for example, rate limit or network
  issue), the next cycle is delayed to EMERGENCY_COOLDOWN seconds (for example, 30
  minutes) to allow the API limit to reset.
* Alerts: Uses modular signal modules (technical, volume,
  market_context, calendar, sentiment) to compute both live (5‑minute
  RTH) and historical (30‑minute resampled) alerts and indicators, saving
  them to data/live_alerts.json.

### RAG Indexing: build_vector_index.py

Builds the knowledge base for the chatbot.

* Process: Loads unified 5‑minute data, resamples to 30‑minute and
  Daily intervals, and generates “smart chunks” that describe price,
  volume, and basic technical context. Also ingests recent news headlines and
  binds them to relevant tickers.
* Context: Indexes primary tickers plus context tickers (for example SPY, ^VIX) so
  the chatbot can reason about broader market conditions.
* Efficiency: Embeddings are created with a configurable
  EMBEDDING_MODEL_NAME (default: all-MiniLM-L6-v2). The total number of
  text chunks can be capped via RAG_MAX_CHUNKS to keep memory and index size
  reasonable on smaller machines.
* Atomic Index Updates: Writes a FAISS index and stock_texts.json to
  temporary files and then atomically replaces the old ones, so the dashboard
  never reads half-written files.

### Dashboard & Chatbot: live_dashboard.py

The user-facing web UI.

* Visuals: Displays dynamic historical charts (30‑minute resampled price,
  daily volume), live 5‑minute RTH charts (last 30 candles), key live indicators
  (such as RSI, MACD histogram, Bollinger width, VWAP diff), ticker cards, alerts,
  and recent news headlines per ticker.
* RAG Logic: Uses search_rag_index to embed the user query once, retrieve
  top‑k text chunks from FAISS, and build a focused prompt for the LLM. The
  embedding model and FAISS index are loaded once at startup and reloaded
  automatically if the index files change.
* Chat Performance: The chat callback:
  - Bypasses RAG/LLM entirely for very short “chit‑chat” inputs (for example, hi,
    thanks, ok), returning a quick canned reply.
  - Caps the concatenated RAG context length via RAG_MAX_CONTEXT_CHARS (for example,
    4000 characters) before sending it into the LLM, reducing latency and
    memory load on local machines.
  - Interprets vague replies like “yes” as instructions to elaborate on the
    currently selected dashboard ticker.

signals/ Directory: Contains modular logic for technical.py (RSI/MACD),
volume.py, market_context.py, calendar.py, and sentiment.py.

---

## 5. Getting Started

### Prerequisites

1. Conda (package management)
2. Ollama (must be running locally; phi3:mini or similar model recommended)
3. News API Key (required for sentiment analysis)

### Step 1: Environment Setup

1. Create .gitignore

   __pycache__/
   *.pyc
   cache/
   data/
   *.tmp
   .env
   .venv/
   venv/

2. Create .env file

   TICKERS=AAPL,AMZN,GOOGL,MSFT,TSLA
   REFRESH_INTERVAL=300
   DATA_DIR=./data
   LOG_LEVEL=INFO
   TICKER_BATCH_SIZE=8

   # LLM Config
   OLLAMA_API_URL=http://localhost:11434/api/generate
   OLLAMA_MODEL_NAME=phi3:mini
   OLLAMA_TIMEOUT=120

   # API Keys
   NEWS_API_KEY=YOUR_NEWS_API_KEY
   NEWS_REFRESH_INTERVAL=600

   # Safety
   EMERGENCY_COOLDOWN=1800
   CSV_RETENTION_DAYS=30

   # Optional tuning (RAG / embeddings / live interval)
   # EMBEDDING_MODEL_NAME=all-MiniLM-L6-v2
   # RAG_MAX_CHUNKS=2000
   # RAG_MAX_CONTEXT_CHARS=4000
   # LIVE_INTERVAL=5m

3. Install dependencies

   conda env create -f environment.yml
   conda activate stock_env

### Step 2: Execution

Run the master script from the project root:

   python run_all.py

Note on First Run (Best-Effort Backfill):

- On the first run, the launcher will attempt to fetch recent historical
  data for each ticker and write a unified <TICKER>.csv file in data/.
- If a ticker fails (for example, temporary rate limiting from Yahoo/yfinance), the
  fetch is logged and skipped, but the dashboard and pipeline still start
  using whatever data is available.
- Over time, the live pipeline will continue to append new data when the API
  allows, gradually filling in recent history.

### Step 3: Access Dashboard

Open your browser to:

http://127.0.0.1:8050

Time Zone Note: Historical and live charts use UTC timestamps, with live
“RTH” filtering based on U.S. Eastern Time (09:30–16:00). For example,
09:30 EST is approximately 14:30 UTC.

---

## 6. LLM & RAG Capabilities

The agent combines historical context with real-time data to answer queries like
“Explain today’s price movement for AAPL” or “What is the market sentiment?”.

1. Synthesis: The LLM is prompted to synthesize signals from the major
   modules (Technical, Volume, Market Context, Sentiment, Calendar) when
   relevant chunks are present in the RAG context.
2. Grounding: Responses are grounded in the resampled 30‑minute / Daily
   chunks and recent news retrieved via FAISS, which helps reduce hallucinations
   and keeps the analysis anchored in the stored data.
3. Local Execution: All inference runs locally using Ollama and a local
   SentenceTransformer model, making the stack self-contained and suitable for
   offline or privacy-sensitive use.

---

## 7. Future Optimization: Cloud Deployment

The architecture is designed so the services can be split into microservices for
cloud deployment (AWS/GCP).

- Data Ingestion: Decouple with a message bus (for example, Kafka) and migrate
  CSV-based storage to a time-series database (for example, TimescaleDB).
- RAG Indexing: Move from local FAISS to a managed vector database (for example,
  Pinecone or Qdrant) and rebuild indices with a serverless job or batch worker.
- Dashboard: Deploy the Dash/Flask app with a production WSGI server (for example,
  Gunicorn) behind a managed service such as Cloud Run or ECS.

---

References:

- yfinance: https://pypi.org/project/yfinance/
- Dash: https://dash.plotly.com/
- pandas-ta: https://github.com/twopirllc/pandas-ta
- Ollama: https://ollama.com/
- FAISS: https://faiss.ai/
