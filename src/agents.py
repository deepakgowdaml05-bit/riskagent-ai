from __future__ import annotations

import asyncio
import json
import operator
import os
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from src.quant_engine import (
    DEFAULT_PORTFOLIO_VALUE,
    acalculate_black_scholes_greeks,
    acalculate_portfolio_var,
    arun_standard_stress_suite,
    arun_stress_test,
    calculate_option_book_greeks,
    load_portfolio_prices,
)
from src.rag_pipeline import FinancialRAGPipeline

DEFAULT_LLM_MODEL = "gemini-3.8-flash"


class SupervisorDecision(BaseModel):
    next_agent: Literal["quant_agent", "rag_agent", "synthesis_agent"] = Field(
        description="The next specialized agent to invoke."
    )
    rationale: str = Field(
        description="Concise explanation of why this routing step was selected."
    )


class RiskAgentState(TypedDict):
    query: str
    portfolio_value: float
    weights: dict[str, float] | None
    retrieval_strategy: Literal["mmr", "similarity"]
    next_step: Literal["quant_agent", "rag_agent", "synthesis_agent"]
    completed_agents: Annotated[list[str], operator.add]
    quant_results: dict[str, Any]
    rag_results: list[dict[str, Any]]
    rag_summary: str
    reasoning_trace: Annotated[list[dict[str, Any]], operator.add]
    final_report: str
    errors: Annotated[list[str], operator.add]


def _create_gemini_llm(
    model: str | None = None,
    temperature: float = 0.1,
    api_key: str | None = None,
) -> ChatGoogleGenerativeAI:
    resolved_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not resolved_key:
        raise ValueError("GEMINI_API_KEY is required to initialize the Gemini reasoning model.")
    resolved_model = model or os.getenv("GEMINI_MODEL", DEFAULT_LLM_MODEL)
    return ChatGoogleGenerativeAI(
        model=resolved_model,
        google_api_key=resolved_key,
        temperature=temperature,
    )


def _build_quant_tools(
    default_portfolio_value: float,
    default_weights: dict[str, float] | None,
) -> list[Any]:
    @tool
    async def compute_portfolio_var_tool(
        portfolio_value: float = default_portfolio_value,
        holding_period_days: int = 1,
    ) -> dict[str, Any]:
        """Compute Historical Simulation VaR, Parametric VaR, Expected Shortfall, and risk statistics at 95% and 99% confidence."""
        return await acalculate_portfolio_var(
            portfolio_value=portfolio_value,
            holding_period_days=holding_period_days,
            weights=default_weights,
        )

    @tool
    async def compute_black_scholes_greeks_tool(
        spot: float = 580.0,
        strike: float = 545.0,
        time_to_maturity: float = 0.25,
        risk_free_rate: float = 0.0425,
        volatility: float = 0.18,
        option_type: Literal["call", "put"] = "put",
        contracts: int = 45,
    ) -> dict[str, Any]:
        """Compute Black-Scholes option price and Delta, Gamma, Vega, Theta, and Rho Greeks."""
        return await acalculate_black_scholes_greeks(
            spot=spot,
            strike=strike,
            time_to_maturity=time_to_maturity,
            risk_free_rate=risk_free_rate,
            volatility=volatility,
            option_type=option_type,
            contracts=contracts,
        )

    @tool
    async def compute_option_book_greeks_tool() -> dict[str, Any]:
        """Compute aggregate Black-Scholes valuation and Greeks across the portfolio options overlay book."""
        prices = await asyncio.to_thread(load_portfolio_prices)
        latest_prices = {col: float(prices[col].iloc[-1]) for col in prices.columns}
        return await asyncio.to_thread(calculate_option_book_greeks, latest_prices=latest_prices)

    @tool
    async def run_market_stress_test_tool(
        equity_shock_pct: float = -0.15,
        rate_shock_bps: float = 200.0,
        vol_multiplier: float = 2.0,
        portfolio_value: float = default_portfolio_value,
        include_options: bool = True,
    ) -> dict[str, Any]:
        """Simulate portfolio P&L impact under equity shock (decimal, e.g. -0.15), interest rate shock (bps), and volatility multiplier."""
        return await arun_stress_test(
            equity_shock_pct=equity_shock_pct,
            rate_shock_bps=rate_shock_bps,
            vol_multiplier=vol_multiplier,
            portfolio_value=portfolio_value,
            weights=default_weights,
            include_options=include_options,
        )

    @tool
    async def run_standard_stress_suite_tool(
        portfolio_value: float = default_portfolio_value,
    ) -> dict[str, Any]:
        """Run all four standard institutional stress scenarios (-15% equity, +200 bps rates, 2x volatility, and combined shock)."""
        return await arun_standard_stress_suite(
            portfolio_value=portfolio_value,
            weights=default_weights,
        )

    return [
        compute_portfolio_var_tool,
        compute_black_scholes_greeks_tool,
        compute_option_book_greeks_tool,
        run_market_stress_test_tool,
        run_standard_stress_suite_tool,
    ]


def _fallback_route(query: str, completed: set[str]) -> SupervisorDecision:
    lowered = query.lower()
    needs_quant = any(
        kw in lowered
        for kw in (
            "var",
            "value at risk",
            "greek",
            "delta",
            "gamma",
            "vega",
            "theta",
            "rho",
            "black-scholes",
            "stress",
            "shock",
            "portfolio",
            "volatility",
            "drawdown",
            "pnl",
            "p&l",
            "sharpe",
            "option",
        )
    )
    needs_rag = any(
        kw in lowered
        for kw in (
            "policy",
            "limit",
            "threshold",
            "basel",
            "frtb",
            "10-k",
            "sec",
            "compliance",
            "breach",
            "guideline",
            "regulation",
            "regulatory",
            "governance",
            "cro",
            "exposure",
            "risk factor",
            "traffic",
            "backtest",
        )
    )
    if not needs_quant and not needs_rag:
        needs_quant = True
        needs_rag = True

    if needs_quant and "quant_agent" not in completed:
        return SupervisorDecision(
            next_agent="quant_agent",
            rationale="Quantitative risk modeling is required before policy evaluation.",
        )
    if needs_rag and "rag_agent" not in completed:
        return SupervisorDecision(
            next_agent="rag_agent",
            rationale="Policy and regulatory context retrieval is required to ground thresholds.",
        )
    return SupervisorDecision(
        next_agent="synthesis_agent",
        rationale="All required quantitative and policy inputs have been gathered for synthesis.",
    )


def build_risk_graph(
    rag_pipeline: FinancialRAGPipeline | None = None,
    model: str | None = None,
    api_key: str | None = None,
):
    """Build and compile the stateful LangGraph multi-agent market risk workflow."""
    pipeline = rag_pipeline or FinancialRAGPipeline()

    async def supervisor_node(state: RiskAgentState) -> dict[str, Any]:
        completed = set(state.get("completed_agents", []))
        available = [name for name in ("quant_agent", "rag_agent") if name not in completed]

        if not available:
            return {
                "next_step": "synthesis_agent",
                "reasoning_trace": [
                    {
                        "agent": "supervisor",
                        "action": "route",
                        "next_agent": "synthesis_agent",
                        "rationale": "Both quantitative and RAG analyses are complete; routing to synthesis.",
                    }
                ],
            }

        try:
            llm = _create_gemini_llm(model=model, temperature=0.0, api_key=api_key)
            router_llm = llm.with_structured_output(SupervisorDecision)
            system_prompt = (
                "You are the Supervisor Agent of RiskAgent AI, an institutional market risk system. "
                "Decide which specialist node to run next:\n"
                "- 'quant_agent': computes VaR (Historical & Parametric), Black-Scholes option Greeks, and stress tests.\n"
                "- 'rag_agent': retrieves internal market risk limits, Basel/FRTB guidelines, and SEC 10-K disclosures.\n"
                "- 'synthesis_agent': writes the final executive risk brief once needed evidence is collected.\n"
                f"Already completed agents: {sorted(completed)}. "
                f"Available worker agents you may still call: {available}. "
                "Never select an already completed agent. For full risk reviews or breach checks, invoke both "
                "quant_agent (first) and rag_agent (second) before synthesis_agent."
            )
            context_summary = (
                f"User Query: {state['query']}\n"
                f"Completed Agents: {sorted(completed)}\n"
                f"Quant Results Present: {bool(state.get('quant_results'))}\n"
                f"RAG Chunks Present: {len(state.get('rag_results', []))}"
            )
            decision = await router_llm.ainvoke(
                [SystemMessage(content=system_prompt), HumanMessage(content=context_summary)]
            )
            if decision.next_agent in completed:
                decision = _fallback_route(state["query"], completed)
        except Exception:
            decision = _fallback_route(state["query"], completed)

        return {
            "next_step": decision.next_agent,
            "reasoning_trace": [
                {
                    "agent": "supervisor",
                    "action": "route",
                    "next_agent": decision.next_agent,
                    "rationale": decision.rationale,
                }
            ],
        }

    async def quant_agent_node(state: RiskAgentState) -> dict[str, Any]:
        portfolio_value = float(state.get("portfolio_value", DEFAULT_PORTFOLIO_VALUE))
        weights = state.get("weights")
        tools = _build_quant_tools(default_portfolio_value=portfolio_value, default_weights=weights)
        tool_map = {t.name: t for t in tools}

        quant_outputs: dict[str, Any] = {}
        trace_entries: list[dict[str, Any]] = []
        errors: list[str] = []

        try:
            llm = _create_gemini_llm(model=model, temperature=0.0, api_key=api_key)
            llm_with_tools = llm.bind_tools(tools)
            system_msg = SystemMessage(
                content=(
                    "You are the Quant Risk Agent. Use the provided financial risk tools to answer the user's "
                    "quantitative risk question with exact numbers. Always pass portfolio_value="
                    f"{portfolio_value} when calling VaR or stress test tools. "
                    "If the user asks for an overall risk assessment without specifying one tool, compute "
                    "portfolio VaR, option book Greeks, and the standard stress suite."
                )
            )
            messages: list[Any] = [system_msg, HumanMessage(content=state["query"])]

            for _ in range(4):
                ai_response = await llm_with_tools.ainvoke(messages)
                messages.append(ai_response)
                tool_calls = getattr(ai_response, "tool_calls", None) or []
                if not tool_calls:
                    quant_outputs["agent_notes"] = ai_response.content
                    break

                async def _exec_call(call: dict[str, Any]) -> tuple[str, str, Any]:
                    name = str(call["name"])
                    args = call.get("args") or {}
                    call_id = str(call.get("id", name))
                    target_tool = tool_map.get(name)
                    if target_tool is None:
                        return call_id, name, {"error": f"Unknown tool: {name}"}
                    res = await target_tool.ainvoke(args)
                    return call_id, name, res

                executed = await asyncio.gather(*[_exec_call(call) for call in tool_calls])
                for call_id, tool_name, result in executed:
                    quant_outputs[tool_name] = result
                    trace_entries.append(
                        {
                            "agent": "quant_agent",
                            "action": "tool_call",
                            "tool": tool_name,
                            "summary": _summarize_quant_tool_result(tool_name, result),
                        }
                    )
                    messages.append(
                        ToolMessage(
                            content=json.dumps(result, default=str),
                            tool_call_id=call_id,
                            name=tool_name,
                        )
                    )

            if not any(k != "agent_notes" for k in quant_outputs):
                var_res = await acalculate_portfolio_var(portfolio_value=portfolio_value, weights=weights)
                quant_outputs["compute_portfolio_var_tool"] = var_res
                trace_entries.append(
                    {
                        "agent": "quant_agent",
                        "action": "fallback_tool_call",
                        "tool": "compute_portfolio_var_tool",
                        "summary": _summarize_quant_tool_result("compute_portfolio_var_tool", var_res),
                    }
                )
        except Exception as exc:
            errors.append(f"Quant Risk Agent error: {exc}")
            try:
                var_res = await acalculate_portfolio_var(portfolio_value=portfolio_value, weights=weights)
                stress_res = await arun_standard_stress_suite(portfolio_value=portfolio_value, weights=weights)
                quant_outputs["compute_portfolio_var_tool"] = var_res
                quant_outputs["run_standard_stress_suite_tool"] = stress_res
                trace_entries.append(
                    {
                        "agent": "quant_agent",
                        "action": "deterministic_fallback",
                        "tool": "var_and_stress_suite",
                        "summary": "Executed quantitative VaR and stress suite deterministically after LLM error.",
                    }
                )
            except Exception as inner_exc:
                errors.append(f"Quant deterministic fallback error: {inner_exc}")

        return {
            "completed_agents": ["quant_agent"],
            "quant_results": quant_outputs,
            "reasoning_trace": trace_entries,
            "errors": errors,
        }

    async def rag_agent_node(state: RiskAgentState) -> dict[str, Any]:
        strategy = state.get("retrieval_strategy", "mmr")
        retrieval_query = _enrich_rag_query(state["query"], state.get("quant_results", {}))
        retrieved_dicts: list[dict[str, Any]] = []
        rag_summary = ""
        errors: list[str] = []
        trace_entries: list[dict[str, Any]] = []

        try:
            chunks = await pipeline.aretrieve(
                query=retrieval_query,
                top_k=5,
                search_type=strategy,
            )
            retrieved_dicts = [chunk.to_dict() for chunk in chunks]
            trace_entries.append(
                {
                    "agent": "rag_agent",
                    "action": "vector_retrieval",
                    "strategy": strategy,
                    "chunks_retrieved": len(retrieved_dicts),
                    "sources": sorted({c["source"] for c in retrieved_dicts}),
                }
            )

            if retrieved_dicts:
                formatted_context = "\n\n".join(
                    f"[{item['source']} | {item['section']} | score={item['score']}]\n{item['content']}"
                    for item in retrieved_dicts
                )
                llm = _create_gemini_llm(model=model, temperature=0.0, api_key=api_key)
                rag_prompt = (
                    "You are the Financial RAG Agent. Summarize the retrieved policy limits, Basel/FRTB guidelines, "
                    "and SEC 10-K disclosures relevant to the query. Cite exact source and section names in brackets."
                )
                response = await llm.ainvoke(
                    [
                        SystemMessage(content=rag_prompt),
                        HumanMessage(content=f"Query: {state['query']}\n\nRetrieved Context:\n{formatted_context}"),
                    ]
                )
                rag_summary = str(response.content)
            else:
                rag_summary = "No matching financial risk policy documents were found in ChromaDB."
        except Exception as exc:
            errors.append(f"Financial RAG Agent error: {exc}")
            rag_summary = "Policy retrieval encountered an error; rely on quantitative risk metrics."

        return {
            "completed_agents": ["rag_agent"],
            "rag_results": retrieved_dicts,
            "rag_summary": rag_summary,
            "reasoning_trace": trace_entries,
            "errors": errors,
        }

    async def synthesis_node(state: RiskAgentState) -> dict[str, Any]:
        quant_results = state.get("quant_results", {})
        rag_results = state.get("rag_results", [])
        rag_summary = state.get("rag_summary", "")
        errors: list[str] = []

        citations = "\n".join(
            f"- [{c['source']} | {c['section']} | score={c['score']}]"
            for c in rag_results
        )

        try:
            llm = _create_gemini_llm(model=model, temperature=0.15, api_key=api_key)
            system_prompt = (
                "You are the Synthesis & Reporting Agent for RiskAgent AI, writing for a Chief Risk Officer (CRO) "
                "and Portfolio Manager. Combine quantitative metrics with retrieved policy and regulatory citations into "
                "a concise, well-structured Executive Market Risk Brief with sections:\n"
                "1. Executive Risk Summary\n"
                "2. Quantitative Risk Analysis (VaR, Greeks, Stress Testing)\n"
                "3. Policy & Regulatory Compliance Assessment (with explicit [source | section] citations)\n"
                "4. Actionable Risk Mitigation Recommendations\n"
                "Only cite figures and rules present in the provided quantitative outputs and retrieved documents."
            )
            payload = (
                f"User Query: {state['query']}\n"
                f"Portfolio NAV: ${state.get('portfolio_value', DEFAULT_PORTFOLIO_VALUE):,.2f}\n\n"
                f"Quantitative Outputs:\n{json.dumps(quant_results, indent=2, default=str)}\n\n"
                f"Policy & Regulatory Analysis:\n{rag_summary}\n\n"
                f"Retrieved Sources:\n{citations or 'None'}"
            )
            response = await llm.ainvoke([SystemMessage(content=system_prompt), HumanMessage(content=payload)])
            final_report = str(response.content)
        except Exception as exc:
            errors.append(f"Synthesis Agent error: {exc}")
            final_report = _build_fallback_report(state["query"], quant_results, rag_summary)

        return {
            "final_report": final_report,
            "reasoning_trace": [
                {
                    "agent": "synthesis_agent",
                    "action": "generate_executive_brief",
                    "report_chars": len(final_report),
                }
            ],
            "errors": errors,
        }

    def route_next(state: RiskAgentState) -> str:
        return state.get("next_step", "synthesis_agent")

    graph = StateGraph(RiskAgentState)
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("quant_agent", quant_agent_node)
    graph.add_node("rag_agent", rag_agent_node)
    graph.add_node("synthesis_agent", synthesis_node)

    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges(
        "supervisor",
        route_next,
        {
            "quant_agent": "quant_agent",
            "rag_agent": "rag_agent",
            "synthesis_agent": "synthesis_agent",
        },
    )
    graph.add_edge("quant_agent", "supervisor")
    graph.add_edge("rag_agent", "supervisor")
    graph.add_edge("synthesis_agent", END)

    return graph.compile()


def _enrich_rag_query(query: str, quant_results: dict[str, Any]) -> str:
    additions: list[str] = []
    var_data = quant_results.get("compute_portfolio_var_tool")
    if isinstance(var_data, dict):
        checks = var_data.get("policy_checks", {})
        if checks.get("var_99_breached") or checks.get("var_95_breached"):
            additions.append("VaR threshold breach CRO escalation limit")
        if checks.get("divergence_review_required"):
            additions.append("Parametric Historical VaR divergence rule")
    stress_data = quant_results.get("run_market_stress_test_tool") or quant_results.get("run_standard_stress_suite_tool")
    if isinstance(stress_data, dict):
        additions.append("stress test equity shock rate spike volatility surge limits")
    if quant_results.get("compute_black_scholes_greeks_tool") or quant_results.get("compute_option_book_greeks_tool"):
        additions.append("option Greeks Delta Gamma Vega Theta limits")
    if not additions:
        return query
    return f"{query} {' '.join(additions)}"


def _summarize_quant_tool_result(tool_name: str, result: Any) -> str:
    if not isinstance(result, dict):
        return f"{tool_name} completed"
    if tool_name == "compute_portfolio_var_tool":
        hist_99 = result.get("historical_var", {}).get("99%", {})
        param_99 = result.get("parametric_var", {}).get("99%", {})
        return f"99% Hist VaR: {hist_99.get('pct')}% (${hist_99.get('amount')}) | 99% Param VaR: {param_99.get('pct')}%"
    if tool_name == "run_market_stress_test_tool":
        return f"Stress P&L: ${result.get('total_pnl')} ({result.get('total_pnl_pct')}%)"
    if tool_name == "run_standard_stress_suite_tool":
        return f"Evaluated {len(result.get('scenarios', {}))} institutional stress scenarios"
    if tool_name == "compute_black_scholes_greeks_tool":
        g = result.get("greeks_per_share", {})
        return f"Option Price: ${result.get('option_price_per_share')} | Delta={g.get('delta')}, Vega={g.get('vega_per_1pct')}"
    if tool_name == "compute_option_book_greeks_tool":
        agg = result.get("aggregate", {})
        return f"Book Value: ${agg.get('market_value')} | Dollar Delta: ${agg.get('dollar_delta')}"
    return f"{tool_name} executed"


def _build_fallback_report(
    query: str,
    quant_results: dict[str, Any],
    rag_summary: str,
) -> str:
    return (
        f"## Executive Market Risk Brief\n\n"
        f"**Query:** {query}\n\n"
        f"### Quantitative Risk Findings\n"
        f"```json\n{json.dumps(quant_results, indent=2, default=str)}\n```\n\n"
        f"### Policy & Regulatory Context\n"
        f"{rag_summary or 'No policy summary available.'}\n"
    )


class RiskAgentOrchestrator:
    """High-level async facade for executing RiskAgent AI multi-agent risk workflows."""

    def __init__(
        self,
        rag_pipeline: FinancialRAGPipeline | None = None,
        model: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.rag_pipeline = rag_pipeline or FinancialRAGPipeline()
        self.model = model
        self.api_key = api_key
        self._graph = build_risk_graph(
            rag_pipeline=self.rag_pipeline,
            model=self.model,
            api_key=self.api_key,
        )

    async def aanalyze(
        self,
        query: str,
        portfolio_value: float = DEFAULT_PORTFOLIO_VALUE,
        weights: dict[str, float] | None = None,
        retrieval_strategy: Literal["mmr", "similarity"] = "mmr",
    ) -> dict[str, Any]:
        """Execute the LangGraph multi-agent workflow asynchronously."""
        if not query.strip():
            raise ValueError("Analysis query cannot be empty.")

        initial_state: RiskAgentState = {
            "query": query.strip(),
            "portfolio_value": float(portfolio_value),
            "weights": weights,
            "retrieval_strategy": retrieval_strategy,
            "next_step": "quant_agent",
            "completed_agents": [],
            "quant_results": {},
            "rag_results": [],
            "rag_summary": "",
            "reasoning_trace": [],
            "final_report": "",
            "errors": [],
        }
        final_state = await self._graph.ainvoke(initial_state)
        return {
            "query": final_state["query"],
            "portfolio_value": final_state["portfolio_value"],
            "final_report": final_state.get("final_report", ""),
            "quant_results": final_state.get("quant_results", {}),
            "rag_results": final_state.get("rag_results", []),
            "rag_summary": final_state.get("rag_summary", ""),
            "reasoning_trace": final_state.get("reasoning_trace", []),
            "completed_agents": final_state.get("completed_agents", []),
            "errors": final_state.get("errors", []),
        }
