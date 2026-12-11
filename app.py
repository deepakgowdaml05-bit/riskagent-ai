from __future__ import annotations

import asyncio
import os
from typing import Any

import httpx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from src.agents import RiskAgentOrchestrator
from src.quant_engine import (
    DEFAULT_PORTFOLIO_VALUE,
    calculate_black_scholes_greeks,
    get_portfolio_snapshot,
    run_standard_stress_suite,
    run_stress_test,
)
from src.rag_pipeline import FinancialRAGPipeline

load_dotenv()

st.set_page_config(
    page_title="RiskAgent AI — Market Risk & Financial RAG Copilot",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _api_base_url() -> str:
    return os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")


def _check_backend_health(base_url: str) -> dict[str, Any] | None:
    try:
        with httpx.Client(timeout=2.5) as client:
            resp = client.get(f"{base_url}/health")
            if resp.status_code == 200:
                return resp.json()
    except Exception:
        return None
    return None


def _fetch_portfolio(base_url: str, portfolio_value: float, use_api: bool) -> dict[str, Any]:
    if use_api:
        with httpx.Client(timeout=15.0) as client:
            resp = client.get(f"{base_url}/portfolio", params={"portfolio_value": portfolio_value})
            resp.raise_for_status()
            return resp.json()
    return get_portfolio_snapshot(portfolio_value=portfolio_value)


def _execute_stress_test(
    base_url: str,
    use_api: bool,
    equity_shock_pct: float,
    rate_shock_bps: float,
    vol_multiplier: float,
    portfolio_value: float,
    include_options: bool,
) -> dict[str, Any]:
    if use_api:
        with httpx.Client(timeout=20.0) as client:
            resp = client.post(
                f"{base_url}/stress-test",
                json={
                    "equity_shock_pct": equity_shock_pct,
                    "rate_shock_bps": rate_shock_bps,
                    "vol_multiplier": vol_multiplier,
                    "portfolio_value": portfolio_value,
                    "include_options": include_options,
                    "include_standard_suite": True,
                },
            )
            resp.raise_for_status()
            return resp.json()
    res = run_stress_test(
        equity_shock_pct=equity_shock_pct,
        rate_shock_bps=rate_shock_bps,
        vol_multiplier=vol_multiplier,
        portfolio_value=portfolio_value,
        include_options=include_options,
    )
    res["standard_suite"] = run_standard_stress_suite(
        portfolio_value=portfolio_value,
        include_options=include_options,
    ).get("scenarios", {})
    return res


@st.cache_resource
def _get_local_orchestrator() -> RiskAgentOrchestrator:
    pipeline = FinancialRAGPipeline()
    return RiskAgentOrchestrator(rag_pipeline=pipeline)


def _execute_analysis(
    base_url: str,
    use_api: bool,
    query: str,
    portfolio_value: float,
    retrieval_strategy: str,
) -> dict[str, Any]:
    if use_api:
        with httpx.Client(timeout=90.0) as client:
            resp = client.post(
                f"{base_url}/analyze",
                json={
                    "query": query,
                    "portfolio_value": portfolio_value,
                    "retrieval_strategy": retrieval_strategy,
                },
            )
            resp.raise_for_status()
            return resp.json()
    orchestrator = _get_local_orchestrator()
    return asyncio.run(
        orchestrator.aanalyze(
            query=query,
            portfolio_value=portfolio_value,
            retrieval_strategy=retrieval_strategy,
        )
    )


def _ingest_text_or_defaults(
    base_url: str,
    use_api: bool,
    text: str | None = None,
    source_name: str = "custom_policy.md",
    reingest_defaults: bool = False,
) -> dict[str, Any]:
    if use_api:
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(
                f"{base_url}/ingest",
                json={
                    "text": text,
                    "source_name": source_name,
                    "reingest_defaults": reingest_defaults,
                },
            )
            resp.raise_for_status()
            return resp.json()
    pipeline = _get_local_orchestrator().rag_pipeline
    if text:
        return {"status": "ingested", "results": [pipeline.ingest_text(text, source_name=source_name)]}
    return {"status": "ingested", "results": pipeline.ingest_directory(os.getenv("RISK_DOCS_DIR", "./data"))}


def main() -> None:
    st.title("RiskAgent AI — Multi-Agent Market Risk & Financial RAG Copilot")
    st.caption("LangGraph Supervisor Orchestration • Gemini Reasoning & Embeddings • ChromaDB RAG • Quantitative VaR, Greeks & Stress Engine")

    base_url = _api_base_url()
    health = _check_backend_health(base_url)
    backend_online = health is not None

    with st.sidebar:
        st.header("Configuration")
        if backend_online:
            st.success(f"FastAPI Backend Connected ({base_url})")
            use_api = st.toggle("Route requests via FastAPI", value=True)
        else:
            st.info("FastAPI offline — running in Standalone Local Mode")
            use_api = False

        api_key_input = st.text_input(
            "Gemini API Key (optional override)",
            type="password",
            value="",
            help="Uses GEMINI_API_KEY from .env by default.",
        )
        if api_key_input.strip():
            os.environ["GEMINI_API_KEY"] = api_key_input.strip()

        portfolio_value = st.number_input(
            "Portfolio NAV ($)",
            min_value=100_000.0,
            max_value=1_000_000_000.0,
            value=float(DEFAULT_PORTFOLIO_VALUE),
            step=500_000.0,
            format="%.0f",
        )
        retrieval_strategy = st.selectbox(
            "RAG Retrieval Strategy",
            options=["mmr", "similarity"],
            index=0,
            help="MMR balances relevance with diversity across policy sections.",
        )

        st.divider()
        st.subheader("Knowledge Base (ChromaDB)")
        if st.button("Index Default Policy Docs", use_container_width=True):
            try:
                with st.spinner("Embedding and indexing risk guidelines..."):
                    res = _ingest_text_or_defaults(base_url, use_api, reingest_defaults=True)
                st.success(f"Indexed {res['results'][0].get('chunks_ingested', 0)} chunks.")
            except Exception as exc:
                st.error(f"Ingestion failed: {exc}")

        uploaded = st.file_uploader("Upload Custom Risk Policy / 10-K (.md, .txt)", type=["md", "txt"])
        if uploaded is not None and st.button("Ingest Uploaded Document", use_container_width=True):
            try:
                content = uploaded.read().decode("utf-8")
                with st.spinner(f"Ingesting {uploaded.name}..."):
                    res = _ingest_text_or_defaults(
                        base_url,
                        use_api,
                        text=content,
                        source_name=uploaded.name,
                    )
                st.success(f"Ingested {res['results'][0].get('chunks_ingested', 0)} chunks from {uploaded.name}.")
            except Exception as exc:
                st.error(f"Upload failed: {exc}")

    snapshot = _fetch_portfolio(base_url, portfolio_value, use_api)
    var_metrics = snapshot["var_metrics"]
    stats = var_metrics["summary_stats"]
    checks = var_metrics["policy_checks"]

    tab_copilot, tab_portfolio, tab_stress, tab_greeks = st.tabs(
        [
            "🤖 Multi-Agent Risk Copilot",
            "📈 Portfolio VaR & Analytics",
            "⚡ Stress-Test Simulator",
            "📐 Black-Scholes Greeks",
        ]
    )

    with tab_copilot:
        st.subheader("Ask the Multi-Agent Risk Copilot")
        sample_queries = [
            "Compute 95% and 99% Historical & Parametric VaR for the portfolio and verify if any Apex Capital limits or divergence rules are breached.",
            "Run a -15% equity crash, +200 bps interest rate spike, and 2x volatility surge stress test, and evaluate compliance with SEC 10-K disclosures and policy limits.",
            "Evaluate our current portfolio options book Black-Scholes Greeks against internal Vega, Gamma, and Theta limits.",
            "Explain the Basel III / FRTB Expected Shortfall 97.5% standard and VaR backtesting traffic-light zones relative to our current risk profile.",
        ]
        selected_sample = st.selectbox("Sample Executive Queries", options=["Custom query..."] + sample_queries)
        default_q = "" if selected_sample == "Custom query..." else selected_sample
        query_input = st.text_area("Risk & Policy Query", value=default_q, height=95, placeholder="Enter a quantitative risk, stress-test, or regulatory compliance question...")

        if st.button("Run Multi-Agent Analysis", type="primary", disabled=not query_input.strip()):
            try:
                with st.spinner("Supervisor routing across Quant Risk, Financial RAG, and Synthesis agents..."):
                    analysis = _execute_analysis(
                        base_url=base_url,
                        use_api=use_api,
                        query=query_input.strip(),
                        portfolio_value=portfolio_value,
                        retrieval_strategy=retrieval_strategy,
                    )
                st.session_state["last_analysis"] = analysis
            except Exception as exc:
                st.error(f"Analysis failed: {exc}")

        if "last_analysis" in st.session_state:
            analysis = st.session_state["last_analysis"]
            if analysis.get("errors"):
                st.warning("Partial warnings: " + " | ".join(analysis["errors"]))

            st.markdown("### Executive Market Risk Brief")
            st.markdown(analysis.get("final_report", ""))

            col_trace, col_rag = st.columns(2)
            with col_trace:
                with st.expander("Agent Reasoning Trace (LangGraph Execution)", expanded=True):
                    for idx, step in enumerate(analysis.get("reasoning_trace", []), start=1):
                        agent = step.get("agent", "unknown")
                        action = step.get("action", "")
                        detail = step.get("rationale") or step.get("summary") or f"chunks={step.get('chunks_retrieved', '')}"
                        st.markdown(f"**{idx}. `{agent}` — {action}**  \n{detail}")

            with col_rag:
                with st.expander("Retrieved Policy & Regulatory Citations", expanded=True):
                    rag_items = analysis.get("rag_results", [])
                    if not rag_items:
                        st.info("No RAG documents retrieved for this query.")
                    for item in rag_items:
                        st.markdown(
                            f"**[{item['source']} | {item['section']}]** "
                            f"(strategy: `{item['retrieval_strategy']}`, similarity: `{item['score']}`)"
                        )
                        st.caption(item["content"][:320] + ("..." if len(item["content"]) > 320 else ""))

            with st.expander("Raw Quantitative Tool Outputs (JSON)"):
                st.json(analysis.get("quant_results", {}))

    with tab_portfolio:
        st.subheader(f"Multi-Asset Portfolio Risk Overview (As of {snapshot['as_of_date']})")
        c1, c2, c3, c4, c5 = st.columns(5)
        hist_95 = var_metrics["historical_var"]["95%"]
        hist_99 = var_metrics["historical_var"]["99%"]
        param_99 = var_metrics["parametric_var"]["99%"]
        es_975 = var_metrics["expected_shortfall"]["97.5%"]

        c1.metric("95% Hist VaR (1D)", f"${hist_95['amount']:,.0f}", f"{hist_95['pct']:.2f}% NAV")
        c2.metric("99% Hist VaR (1D)", f"${hist_99['amount']:,.0f}", f"{hist_99['pct']:.2f}% NAV")
        c3.metric("99% Param VaR (1D)", f"${param_99['amount']:,.0f}", f"{param_99['pct']:.2f}% NAV")
        c4.metric("97.5% ES (FRTB)", f"${es_975['amount']:,.0f}", f"{es_975['pct']:.2f}% NAV")
        c5.metric("Sharpe / Max DD", f"{stats['sharpe_ratio']:.2f}", f"-{stats['max_drawdown_pct']:.2f}% DD")

        b1, b2, b3 = st.columns(3)
        if checks["var_95_breached"]:
            b1.warning(f"95% VaR Soft Limit (1.50%) Breached: {hist_95['pct']:.2f}%")
        else:
            b1.success(f"95% VaR Within Soft Limit (1.50%): {hist_95['pct']:.2f}%")

        if checks["var_99_breached"]:
            b2.error(f"99% VaR Hard Limit (2.50%) Breached: {max(hist_99['pct'], param_99['pct']):.2f}%")
        else:
            b2.success(f"99% VaR Within Hard Limit (2.50%): {max(hist_99['pct'], param_99['pct']):.2f}%")

        if checks["divergence_review_required"]:
            b3.warning(f"Method Divergence {checks['method_divergence_pct']:.1f}% (>25% review rule)")
        else:
            b3.success(f"Method Divergence {checks['method_divergence_pct']:.1f}% (<25% rule)")

        hist_df = pd.DataFrame(snapshot["history"])
        col_left, col_right = st.columns([3, 2])
        with col_left:
            fig_nav = px.line(
                hist_df,
                x="date",
                y="nav",
                title="252-Day Cumulative Portfolio NAV ($)",
                labels={"date": "Trading Date", "nav": "NAV ($)"},
            )
            fig_nav.update_layout(height=360, margin=dict(l=20, r=20, t=45, b=20))
            st.plotly_chart(fig_nav, use_container_width=True)

        with col_right:
            pos_df = pd.DataFrame(snapshot["positions"])
            fig_alloc = px.pie(
                pos_df,
                names="ticker",
                values="notional",
                hole=0.45,
                title="Portfolio Allocation by Ticker",
            )
            fig_alloc.update_layout(height=360, margin=dict(l=20, r=20, t=45, b=20))
            st.plotly_chart(fig_alloc, use_container_width=True)

        col_dist, col_corr = st.columns(2)
        with col_dist:
            fig_hist = px.histogram(
                hist_df,
                x="daily_return_pct",
                nbins=40,
                title="Daily Portfolio Return Distribution & VaR Cutoffs (%)",
                labels={"daily_return_pct": "Daily Return (%)"},
            )
            fig_hist.add_vline(x=-hist_95["pct"], line_dash="dash", line_color="orange", annotation_text="95% Hist VaR")
            fig_hist.add_vline(x=-hist_99["pct"], line_dash="solid", line_color="red", annotation_text="99% Hist VaR")
            fig_hist.add_vline(x=-param_99["pct"], line_dash="dot", line_color="purple", annotation_text="99% Param VaR")
            fig_hist.update_layout(height=360, margin=dict(l=20, r=20, t=45, b=20))
            st.plotly_chart(fig_hist, use_container_width=True)

        with col_corr:
            corr_df = pd.DataFrame(var_metrics["correlation_matrix"])
            fig_corr = px.imshow(
                corr_df,
                text_auto=".2f",
                color_continuous_scale="RdBu",
                zmin=-1,
                zmax=1,
                title="Multi-Asset Daily Return Correlation Matrix",
            )
            fig_corr.update_layout(height=360, margin=dict(l=20, r=20, t=45, b=20))
            st.plotly_chart(fig_corr, use_container_width=True)

        st.markdown("#### Current Portfolio Holdings & Risk Sensitivities")
        st.dataframe(pos_df, use_container_width=True, hide_index=True)

    with tab_stress:
        st.subheader("Interactive Market Stress Testing & Tail-Risk Simulator")
        s1, s2, s3, s4 = st.columns(4)
        eq_shock_ui = s1.slider("Equity Market Shock (%)", min_value=-40, max_value=20, value=-15, step=1)
        rate_shock_ui = s2.slider("Interest Rate Shock (bps)", min_value=-200, max_value=400, value=200, step=25)
        vol_mult_ui = s3.slider("Implied Volatility Multiplier (x)", min_value=0.5, max_value=3.5, value=2.0, step=0.1)
        include_opts = s4.checkbox("Include Options Overlay", value=True)

        stress_res = _execute_stress_test(
            base_url=base_url,
            use_api=use_api,
            equity_shock_pct=eq_shock_ui / 100.0,
            rate_shock_bps=float(rate_shock_ui),
            vol_multiplier=float(vol_mult_ui),
            portfolio_value=portfolio_value,
            include_options=include_opts,
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Stressed P&L ($)", f"${stress_res['total_pnl']:,.0f}", f"{stress_res['total_pnl_pct']:.2f}% NAV")
        m2.metric("Post-Shock NAV ($)", f"${stress_res['post_shock_nav']:,.0f}")
        attr = stress_res["factor_attribution"]
        m3.metric("Equity + Rate Impact", f"${attr['equity_factor_pnl'] + attr['rate_duration_pnl']:,.0f}")
        m4.metric("Options Overlay Offset", f"${attr['options_overlay_pnl']:,.0f}")

        if stress_res["policy_breaches"]:
            for breach in stress_res["policy_breaches"]:
                st.error(f"Policy Alert: {breach}")
        else:
            st.success("Scenario loss remains within Apex Capital stress-testing tolerance limits.")

        ch1, ch2 = st.columns(2)
        with ch1:
            factor_df = pd.DataFrame(
                [
                    {"Factor": "Equity Beta", "PnL": attr["equity_factor_pnl"]},
                    {"Factor": "Rate Duration", "PnL": attr["rate_duration_pnl"]},
                    {"Factor": "Vol & Credit Spread", "PnL": attr["volatility_spread_pnl"]},
                    {"Factor": "Options Convexity", "PnL": attr["options_overlay_pnl"]},
                ]
            )
            fig_factor = px.bar(
                factor_df,
                x="Factor",
                y="PnL",
                color="PnL",
                color_continuous_scale="RdYlGn",
                title="Stress P&L Attribution by Risk Factor ($)",
            )
            fig_factor.update_layout(height=360)
            st.plotly_chart(fig_factor, use_container_width=True)

        with ch2:
            asset_df = pd.DataFrame(stress_res["asset_impacts"])
            fig_assets = px.bar(
                asset_df,
                x="ticker",
                y="total_pnl",
                color="shock_return_pct",
                color_continuous_scale="RdYlGn",
                title="Asset-Level Stressed P&L Impact ($)",
                labels={"ticker": "Ticker", "total_pnl": "P&L ($)"},
            )
            fig_assets.update_layout(height=360)
            st.plotly_chart(fig_assets, use_container_width=True)

        suite = stress_res.get("standard_suite", {})
        if suite:
            st.markdown("#### Standard Institutional Stress-Test Suite")
            suite_rows = [
                {
                    "Scenario": name,
                    "Total P&L ($)": data["total_pnl"],
                    "Return (%)": data["total_pnl_pct"],
                    "Post-Shock NAV ($)": data["post_shock_nav"],
                    "Options Hedge P&L ($)": data["factor_attribution"]["options_overlay_pnl"],
                    "Policy Status": "BREACH" if data["policy_breaches"] else "PASS",
                }
                for name, data in suite.items()
            ]
            st.dataframe(pd.DataFrame(suite_rows), use_container_width=True, hide_index=True)

    with tab_greeks:
        st.subheader("Black-Scholes Option Pricing & Portfolio Options Book")
        g1, g2, g3, g4 = st.columns(4)
        opt_type = g1.selectbox("Option Type", options=["call", "put"], index=1)
        spot = g2.number_input("Spot Price ($)", min_value=1.0, value=580.0, step=5.0)
        strike = g3.number_input("Strike Price ($)", min_value=1.0, value=545.0, step=5.0)
        contracts = g4.number_input("Contracts (negative = short)", value=45, step=5)

        g5, g6, g7 = st.columns(3)
        ttm = g5.slider("Time to Maturity (Years)", min_value=0.02, max_value=2.0, value=0.25, step=0.01)
        vol = g6.slider("Implied Volatility", min_value=0.05, max_value=1.00, value=0.18, step=0.01)
        rfr = g7.slider("Risk-Free Rate", min_value=0.0, max_value=0.12, value=0.0425, step=0.0025)

        greeks_res = calculate_black_scholes_greeks(
            spot=spot,
            strike=strike,
            time_to_maturity=ttm,
            risk_free_rate=rfr,
            volatility=vol,
            option_type=opt_type,
            contracts=int(contracts),
        )
        per_share = greeks_res["greeks_per_share"]
        pos_g = greeks_res["position_greeks"]

        k1, k2, k3, k4, k5, k6 = st.columns(6)
        k1.metric("Option Price", f"${greeks_res['option_price_per_share']:.2f}", f"${greeks_res['position_market_value']:,.0f} MV")
        k2.metric("Delta", f"{per_share['delta']:.4f}", f"${pos_g['dollar_delta']:,.0f}")
        k3.metric("Gamma", f"{per_share['gamma']:.5f}", f"${pos_g['dollar_gamma_1pct']:,.0f} (1%)")
        k4.metric("Vega (1%)", f"{per_share['vega_per_1pct']:.4f}", f"${pos_g['dollar_vega_1pct']:,.0f}")
        k5.metric("Theta (1D)", f"{per_share['theta_daily']:.4f}", f"${pos_g['daily_theta_bleed']:,.0f}/d")
        k6.metric("Rho (1%)", f"{per_share['rho_per_1pct']:.4f}", f"${pos_g['dollar_rho_1pct']:,.0f}")

        spot_grid = np.linspace(spot * 0.75, spot * 1.25, 45)
        payoff_curve = [
            calculate_black_scholes_greeks(
                spot=float(s),
                strike=strike,
                time_to_maturity=ttm,
                risk_free_rate=rfr,
                volatility=vol,
                option_type=opt_type,
                contracts=int(contracts),
            )["position_market_value"]
            for s in spot_grid
        ]
        fig_curve = go.Figure()
        fig_curve.add_trace(go.Scatter(x=spot_grid, y=payoff_curve, mode="lines", name="BS Option Value"))
        fig_curve.add_vline(x=spot, line_dash="dash", line_color="gray", annotation_text="Current Spot")
        fig_curve.update_layout(
            title="Black-Scholes Position Valuation Curve Across Spot Prices",
            xaxis_title="Underlying Spot ($)",
            yaxis_title="Position Market Value ($)",
            height=340,
        )
        st.plotly_chart(fig_curve, use_container_width=True)

        st.markdown("#### Current Portfolio Options Overlay Book")
        book_agg = snapshot["option_book"]["aggregate"]
        st.write(
            f"**Book MV:** ${book_agg['market_value']:,.2f} | "
            f"**Dollar Delta:** ${book_agg['dollar_delta']:,.2f} | "
            f"**Dollar Vega (1%):** ${book_agg['dollar_vega_1pct']:,.2f} | "
            f"**Daily Theta:** ${book_agg['daily_theta_bleed']:,.2f}"
        )
        book_rows = [
            {
                "Position": item["position_name"],
                "Underlying": item["underlying"],
                "Type": item["inputs"]["option_type"].upper(),
                "Contracts": item["inputs"]["contracts"],
                "Strike": item["inputs"]["strike"],
                "Price": item["option_price_per_share"],
                "Market Value ($)": item["position_market_value"],
                "Delta": item["greeks_per_share"]["delta"],
                "Dollar Vega ($)": item["position_greeks"]["dollar_vega_1pct"],
                "Daily Theta ($)": item["position_greeks"]["daily_theta_bleed"],
            }
            for item in snapshot["option_book"]["positions"]
        ]
        st.dataframe(pd.DataFrame(book_rows), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
