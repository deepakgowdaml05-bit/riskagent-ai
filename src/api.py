from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.agents import RiskAgentOrchestrator
from src.quant_engine import (
    DEFAULT_PORTFOLIO_VALUE,
    acalculate_black_scholes_greeks,
    arun_standard_stress_suite,
    arun_stress_test,
    get_portfolio_snapshot,
)
from src.rag_pipeline import FinancialRAGPipeline

load_dotenv()


class AnalyzeRequest(BaseModel):
    query: str = Field(..., min_length=3, description="Natural-language market risk or compliance query.")
    portfolio_value: float = Field(default=DEFAULT_PORTFOLIO_VALUE, gt=0)
    weights: dict[str, float] | None = Field(default=None)
    retrieval_strategy: Literal["mmr", "similarity"] = Field(default="mmr")


class StressTestRequest(BaseModel):
    equity_shock_pct: float = Field(default=-0.15, ge=-0.95, le=1.0)
    rate_shock_bps: float = Field(default=200.0, ge=-500.0, le=1000.0)
    vol_multiplier: float = Field(default=2.0, gt=0.0, le=10.0)
    portfolio_value: float = Field(default=DEFAULT_PORTFOLIO_VALUE, gt=0)
    weights: dict[str, float] | None = Field(default=None)
    include_options: bool = Field(default=True)
    include_standard_suite: bool = Field(default=False)


class OptionGreeksRequest(BaseModel):
    spot: float = Field(..., gt=0)
    strike: float = Field(..., gt=0)
    time_to_maturity: float = Field(..., gt=0)
    risk_free_rate: float = Field(default=0.0425, ge=-0.05, le=0.5)
    volatility: float = Field(..., gt=0, le=5.0)
    option_type: Literal["call", "put"] = Field(default="call")
    dividend_yield: float = Field(default=0.0, ge=0.0, le=0.5)
    contracts: int = Field(default=1)


class IngestRequest(BaseModel):
    text: str | None = Field(default=None)
    source_name: str = Field(default="custom_policy.md")
    doc_type: str = Field(default="policy")
    file_path: str | None = Field(default=None)
    directory: str | None = Field(default=None)
    reingest_defaults: bool = Field(default=False)


class AppServices:
    def __init__(self) -> None:
        self.rag_pipeline = FinancialRAGPipeline()
        self.orchestrator = RiskAgentOrchestrator(rag_pipeline=self.rag_pipeline)


services: AppServices | None = None


def _get_services() -> AppServices:
    global services
    if services is None:
        services = AppServices()
    return services


@asynccontextmanager
async def lifespan(_: FastAPI):
    svc = _get_services()
    if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
        try:
            await svc.rag_pipeline.aensure_initialized()
        except Exception:
            pass
    yield


app = FastAPI(
    title="RiskAgent AI API",
    description="Multi-Agent Market Risk & Financial RAG Copilot powered by LangGraph, Gemini, and ChromaDB.",
    version="1.0.0",
    lifespan=lifespan,
)

allowed_origins = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "http://127.0.0.1:8501,http://localhost:8501").split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization"],
)


@app.get("/health")
async def health_check() -> dict[str, Any]:
    svc = _get_services()
    stats = await asyncio.to_thread(svc.rag_pipeline.get_collection_stats)
    api_key_configured = bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
    return {
        "status": "healthy",
        "gemini_api_configured": api_key_configured,
        "vector_store": stats,
    }


@app.get("/portfolio")
async def portfolio_overview(portfolio_value: float = DEFAULT_PORTFOLIO_VALUE) -> dict[str, Any]:
    try:
        return await asyncio.to_thread(get_portfolio_snapshot, portfolio_value=portfolio_value)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to compute portfolio snapshot: {exc}") from exc


@app.post("/analyze")
async def analyze_risk(request: AnalyzeRequest) -> dict[str, Any]:
    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        raise HTTPException(
            status_code=400,
            detail="GEMINI_API_KEY is not configured. Set it in your environment or .env file.",
        )
    svc = _get_services()
    try:
        return await svc.orchestrator.aanalyze(
            query=request.query,
            portfolio_value=request.portfolio_value,
            weights=request.weights,
            retrieval_strategy=request.retrieval_strategy,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Multi-agent analysis failed: {exc}") from exc


@app.post("/stress-test")
async def stress_test_portfolio(request: StressTestRequest) -> dict[str, Any]:
    try:
        scenario_result = await arun_stress_test(
            equity_shock_pct=request.equity_shock_pct,
            rate_shock_bps=request.rate_shock_bps,
            vol_multiplier=request.vol_multiplier,
            portfolio_value=request.portfolio_value,
            weights=request.weights,
            include_options=request.include_options,
        )
        if request.include_standard_suite:
            suite_result = await arun_standard_stress_suite(
                portfolio_value=request.portfolio_value,
                weights=request.weights,
                include_options=request.include_options,
            )
            scenario_result["standard_suite"] = suite_result.get("scenarios", {})
        return scenario_result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Stress test failed: {exc}") from exc


@app.post("/greeks")
async def compute_greeks(request: OptionGreeksRequest) -> dict[str, Any]:
    try:
        return await acalculate_black_scholes_greeks(
            spot=request.spot,
            strike=request.strike,
            time_to_maturity=request.time_to_maturity,
            risk_free_rate=request.risk_free_rate,
            volatility=request.volatility,
            option_type=request.option_type,
            dividend_yield=request.dividend_yield,
            contracts=request.contracts,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Option Greeks calculation failed: {exc}") from exc


def _resolve_safe_docs_path(requested_path: str) -> Path:
    base_dir = Path(os.getenv("RISK_DOCS_DIR", "./data")).resolve()
    candidate = Path(requested_path)
    resolved = candidate.resolve() if candidate.is_absolute() else (base_dir / candidate).resolve()
    if not resolved.is_relative_to(base_dir):
        raise ValueError("Path must reside inside the configured risk documents directory.")
    return resolved


@app.post("/ingest")
async def ingest_documents(request: IngestRequest) -> dict[str, Any]:
    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        raise HTTPException(
            status_code=400,
            detail="GEMINI_API_KEY is required to embed documents into ChromaDB.",
        )
    svc = _get_services()
    try:
        if request.text:
            safe_source = Path(request.source_name).name or "custom_policy.md"
            result = await svc.rag_pipeline.aingest_text(
                text=request.text,
                source_name=safe_source,
                doc_type=request.doc_type,
            )
            return {"status": "ingested", "results": [result]}
        if request.file_path:
            safe_file = _resolve_safe_docs_path(request.file_path)
            result = await svc.rag_pipeline.aingest_file(
                file_path=safe_file,
                doc_type=request.doc_type,
            )
            return {"status": "ingested", "results": [result]}
        target_dir = (
            _resolve_safe_docs_path(request.directory)
            if request.directory
            else Path(os.getenv("RISK_DOCS_DIR", "./data")).resolve()
        )
        results = await svc.rag_pipeline.aingest_directory(target_dir)
        return {"status": "ingested", "results": results}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Document ingestion failed: {exc}") from exc


MAX_UPLOAD_BYTES = 2 * 1024 * 1024


@app.post("/ingest/upload")
async def upload_and_ingest(file: UploadFile = File(...), doc_type: str = "policy") -> dict[str, Any]:
    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        raise HTTPException(
            status_code=400,
            detail="GEMINI_API_KEY is required to embed uploaded documents into ChromaDB.",
        )
    svc = _get_services()
    try:
        raw_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Uploaded file exceeds 2 MB limit.")
        content = raw_bytes.decode("utf-8")
        source_name = Path(file.filename or "uploaded_policy.md").name or "uploaded_policy.md"
        result = await svc.rag_pipeline.aingest_text(
            text=content,
            source_name=source_name,
            doc_type=doc_type,
        )
        return {"status": "ingested", "results": [result]}
    except HTTPException:
        raise
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=400, detail="Uploaded file must be UTF-8 text or markdown.") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Upload ingestion failed: {exc}") from exc
