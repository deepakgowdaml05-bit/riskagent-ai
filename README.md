# RiskAgent AI — Multi-Agent Market Risk & Financial RAG Copilot

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-1C3C3C)
![Gemini](https://img.shields.io/badge/LLM%20%26%20Embeddings-Google%20Gemini-4285F4?logo=google&logoColor=white)
![ChromaDB](https://img.shields.io/badge/Vector%20Store-ChromaDB-FF6F00)
![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

**RiskAgent AI** is an end-to-end, production-structured Python application combining **stateful multi-agent AI orchestration (`LangGraph`)**, **Retrieval-Augmented Generation (`ChromaDB` + Gemini Embeddings)**, and **institutional quantitative financial risk modeling (`VaR`, `Black-Scholes Greeks`, and `Multi-Factor Stress Testing`)** behind an async **FastAPI** backend and an interactive **Streamlit** dashboard.

---

## Architecture Overview

```mermaid
flowchart LR
    U[User / CRO / Portfolio Manager] --> UI[Streamlit Dashboard - app.py]
    UI -->|REST / Standalone| API[FastAPI Backend - src/api.py]
    API --> LG[LangGraph StateGraph - src/agents.py]

    subgraph Multi-Agent Orchestration
        LG --> SUP[Supervisor / Router Agent]
        SUP -->|Quant Needed| QA[Quant Risk Agent - Tool Calling]
        SUP -->|Policy Context Needed| RA[Financial RAG Agent]
        QA --> SUP
        RA --> SUP
        SUP -->|Evidence Ready| SA[Synthesis & Reporting Agent]
    end

    QA --> QE[Quant Engine - src/quant_engine.py]
    QE --> CSV[(data/sample_portfolio.csv)]
    RA --> RP[RAG Pipeline - src/rag_pipeline.py]
    RP --> CHROMA[(ChromaDB Vector Store)]
    RP --> DOCS[(data/risk_guidelines.md)]

    SUP -.->|Gemini 3.8 Flash| GEM[Google Gemini API]
    QA -.->|Gemini Tool Calling| GEM
    RA -.->|gemini-embedding-001| GEM
    SA -.->|Gemini 3.8 Flash| GEM
```

---

## Project Structure

```text
├── app.py                      # 4-tab Streamlit + Plotly dashboard & standalone fallback
├── requirements.txt            # Python 3.11+ dependencies
├── .env.example                # Environment template (GEMINI_API_KEY & model settings)
├── .gitignore                  # Excludes .venv, .env, chroma_db, and caches
├── LICENSE                     # MIT License
├── README.md                   # Documentation, architecture, API reference & roadmap
├── data/
│   ├── sample_portfolio.csv    # 252 trading days of correlated multi-asset prices
│   └── risk_guidelines.md      # Internal CRO limits, Basel III/FRTB & SEC 10-K excerpts
└── src/
    ├── __init__.py
    ├── quant_engine.py         # Historical & Parametric VaR, ES, BS Greeks, Stress Testing
    ├── rag_pipeline.py         # Header/recursive chunker, Gemini embeddings, ChromaDB MMR/Sim
    ├── agents.py               # LangGraph StateGraph, Supervisor router, worker nodes & tools
    └── api.py                  # Async FastAPI REST endpoints (/analyze, /stress-test, /ingest)
```

---

## Key Technical Highlights

- **Stateful Multi-Agent Orchestration (`LangGraph`):** Conditional routing `StateGraph` with a structured-output Supervisor Agent, concurrent asynchronous tool execution (`asyncio.gather`) inside the Quant Risk Agent, loop prevention, and deterministic fallbacks.
- **Google Gemini Native Integration (`google-genai` & `langchain-google-genai`):** Uses `gemini-3.8-flash` for reasoning/tool-calling and `gemini-embedding-001` (`RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY` task types) with async `client.aio.models.embed_content`.
- **Dual-Strategy Financial RAG (`ChromaDB`):** Header-aware `MarkdownHeaderTextSplitter` + `RecursiveCharacterTextSplitter` with deterministic SHA-256 upserts and support for both **Maximal Marginal Relevance (MMR)** and **Cosine Similarity** retrieval with source/section citations.
- **Quantitative Risk Engine (`pandas`, `numpy`, `scipy`):**
  - **Value at Risk & Expected Shortfall:** 1-day & multi-day Historical Simulation VaR, Parametric Variance-Covariance VaR (95% & 99%), FRTB 97.5% Expected Shortfall, Sharpe ratio, max drawdown, skewness/kurtosis, and methodological divergence checks.
  - **Black-Scholes Option Greeks:** Analytical pricing and Greeks (`Delta`, `Gamma`, `Vega`, `Theta`, `Rho`) per share and at the portfolio options overlay level.
  - **Multi-Factor Stress Testing:** Simultaneous equity beta shocks (with downside convexity), modified duration + convexity rate shocks, volatility/credit spread shifts, and full Black-Scholes option book repricing.
- **Async Backend + Interactive UI:** `FastAPI` REST API paired with a 4-tab `Streamlit` + `Plotly` executive dashboard supporting both API-connected mode and Standalone Local Mode.

---

## Quantitative Risk Methodology

| Risk Metric | Methodology | Portfolio Benchmark / Rule |
|---|---|---|
| **Historical VaR (95% / 99%)** | Empirical quantile of 252-day portfolio return distribution | 95% Soft Limit: `1.50% NAV` / 99% Hard Limit: `2.50% NAV` |
| **Parametric VaR (95% / 99%)** | Variance-Covariance normal approximation via `scipy.stats.norm.ppf` | Divergence > `25%` vs Historical VaR triggers model review |
| **Expected Shortfall (97.5%)** | Conditional tail mean beyond the 2.5% left-tail quantile | Aligned with Basel III / FRTB tail capitalization |
| **Black-Scholes Greeks** | Continuous-dividend analytical `Delta`, `Gamma`, `Vega`, `Theta`, `Rho` | Net Delta (`-35%` to `+85%` NAV), Vega (`$35k` / 1% vol), Theta (`2 bps/day`) |
| **Multi-Factor Stress Testing** | Equity beta + convexity, bond duration/convexity, vol spread & option repricing | Equity Crash `-15%`, Rate Spike `+200 bps`, Vol Surge `2.0x`, Combined Shock |

---

## Setup & Running Locally

### 1. Create a Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment Variables
```bash
cp .env.example .env
```
Edit `.env` and set your Google Gemini API key:
```env
GEMINI_API_KEY=your_actual_gemini_api_key
```

### 3. Start the FastAPI Backend
```bash
uvicorn src.api:app --reload --host 127.0.0.1 --port 8000
```
Interactive OpenAPI docs are available at `http://127.0.0.1:8000/docs`.

### 4. Launch the Streamlit Dashboard
In a second terminal (with the virtual environment activated):
```bash
streamlit run app.py
```
> **Note:** Even if the FastAPI server is not running, `app.py` automatically falls back to Standalone Local Mode so you can explore VaR analytics, stress testing, Greeks, and multi-agent queries immediately.

---

## REST API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Service health, Gemini API key status, and ChromaDB collection stats |
| `GET` | `/portfolio` | Portfolio holdings, 252-day NAV history, VaR metrics, and option book Greeks |
| `POST` | `/analyze` | Runs the LangGraph multi-agent workflow (Supervisor → Quant / RAG → Synthesis) |
| `POST` | `/stress-test` | Runs custom & standard institutional stress-testing scenarios |
| `POST` | `/greeks` | Computes Black-Scholes option valuation and analytical Greeks |
| `POST` | `/ingest` | Chunks, embeds (`gemini-embedding-001`), and indexes policy text/files into ChromaDB |
| `POST` | `/ingest/upload` | Multipart upload endpoint for custom `.md` / `.txt` policy or 10-K filings |

### Example Requests

#### Analyze Risk Query (`POST /analyze`)
```bash
curl -X POST http://127.0.0.1:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Compute 95% and 99% Historical and Parametric VaR and check against Apex Capital CRO limits.",
    "portfolio_value": 10000000,
    "retrieval_strategy": "mmr"
  }'
```

#### Run Market Stress Test (`POST /stress-test`)
```bash
curl -X POST http://127.0.0.1:8000/stress-test \
  -H "Content-Type: application/json" \
  -d '{
    "equity_shock_pct": -0.15,
    "rate_shock_bps": 200,
    "vol_multiplier": 2.0,
    "portfolio_value": 10000000,
    "include_options": true,
    "include_standard_suite": true
  }'
```

#### Ingest Custom Financial Documents (`POST /ingest`)
```bash
curl -X POST http://127.0.0.1:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{
    "text": "## Desk Limit Addendum\nMaximum single-name semiconductor exposure is capped at 12% of NAV.",
    "source_name": "desk_addendum_2026.md",
    "doc_type": "policy"
  }'
```

---

## Sample Queries to Try in the Copilot

1. **VaR & Policy Breach Check:**
   > *"Compute 95% and 99% Historical & Parametric VaR for our \$10M multi-asset book and check whether we breach internal CRO limits or the 25% methodological divergence rule."*
2. **Macro Shock + SEC 10-K Grounding:**
   > *"Simulate a -15% equity market crash, +200 bps interest rate spike, and 2x implied volatility surge. Quantify the P&L impact with options hedging and cite relevant SEC 10-K and internal policy thresholds."*
3. **Derivatives & Greeks Governance:**
   > *"Evaluate our SPY protective put and QQQ covered call book using Black-Scholes Greeks and verify compliance with Vega, Gamma, and Theta limits."*
4. **Basel III / FRTB Compliance:**
   > *"Compare our 97.5% Expected Shortfall against Basel FRTB liquidity horizon standards and explain the VaR backtesting traffic-light framework."*

---

## Planned Enhancements (Roadmap)

- [ ] **Live Market Data Connector:** Real-time market price ingestion via `yfinance` / market data feeds alongside CSV uploads.
- [ ] **Monte Carlo & Filtered Historical Simulation VaR:** Cholesky-decomposed multi-asset Monte Carlo engine with Student-t fat tails.
- [ ] **Automated Test Suite & CI:** `pytest` unit/integration tests for `quant_engine`, `rag_pipeline`, and FastAPI endpoints + GitHub Actions workflow.
- [ ] **PDF SEC 10-K / Basel Filing Parser:** Direct PDF table & filing ingestion into ChromaDB.
- [ ] **Docker & Compose Deployment:** Containerized FastAPI + Streamlit multi-service stack.
