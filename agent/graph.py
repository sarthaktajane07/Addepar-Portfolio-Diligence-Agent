"""LangGraph workflow: input_guardrail -> MCP load -> parallel Send -> report -> human_review -> finalize."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import uuid
from typing import Any, Literal

from dotenv import load_dotenv
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send, interrupt
from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel

from agent.calculations import evaluate_clause, parse_factsheet_markdown, position_weight
from agent.guardrails import ADVICE_DISCLAIMER, enforce_output_guardrails, sanitize_suggested_action, validate_input
from agent.schemas import DiligenceReport, Holding, IPSPolicy, Portfolio, Violation, sort_violations
from agent.state import DiligenceState
from agent.tools import load_mcp_tools
from rag.ingest import retrieve_factsheet


def _run_coro_sync(coro: Any) -> Any:
    """Run an async coroutine safely from sync code, even inside a running event loop (e.g. Jupyter)."""
    try:
        asyncio.get_running_loop()
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result()
    except RuntimeError:
        return asyncio.run(coro)


def _call_mcp(tool_name: str, args: dict[str, Any]) -> Any:
    """Call an MCP server tool over stdio and parse its JSON response."""
    async def _invoke() -> Any:
        tools = await load_mcp_tools()
        target = next((t for t in tools if t.name == tool_name), None)
        if target is None:
            raise ValueError(f"MCP tool '{tool_name}' not found.")
        return await target.ainvoke(args)

    raw = _run_coro_sync(_invoke())
    if isinstance(raw, list) and raw and isinstance(raw[0], dict) and "text" in raw[0]:
        raw = raw[0]["text"]
    return json.loads(raw) if isinstance(raw, str) else raw


def input_guardrail_node(state: DiligenceState) -> dict[str, Any]:
    """Block out-of-scope or prompt-injection queries before running the pipeline."""
    query = state.get("user_query") or f"Run IPS diligence check for {state['client_id']} under {state['ips_name']}."
    allowed, msg = validate_input(query)
    return {"guardrail_error": None if allowed else msg, "user_query": query}


def load_portfolio_node(state: DiligenceState) -> dict[str, Any]:
    """Fetch client holdings via the MCP server."""
    portfolio = _call_mcp("get_portfolio_holdings", {"client_id": state["client_id"]})
    return {"portfolio": portfolio, "holdings": portfolio.get("holdings", []), "violations": [], "checked_holdings": [], "factsheets": {}}


def load_ips_node(state: DiligenceState) -> dict[str, Any]:
    """Fetch IPS policy and clauses via the MCP server."""
    return {"ips": _call_mcp("get_ips_policy", {"policy_name": state["ips_name"]})}


def fan_out_holdings(state: DiligenceState) -> list[Send] | str:
    """Spawn one parallel check_holding branch per holding via LangGraph Send."""
    holdings = state.get("holdings", [])
    if not holdings:
        return "aggregate_violations"
    total_value = sum(float(h["quantity"]) * float(h["price"]) for h in holdings)
    return [Send("check_holding", {"holding": h, "total_value": total_value, "ips": state["ips"]}) for h in holdings]


def check_holding_node(branch_input: dict[str, Any]) -> dict[str, Any]:
    """Retrieve RAG factsheet and check single-position cap for one holding."""
    holding = Holding.model_validate(branch_input["holding"])
    total_value = float(branch_input["total_value"])
    ips = IPSPolicy.model_validate(branch_input["ips"])
    fs_meta = parse_factsheet_markdown(retrieve_factsheet(holding.ticker))

    weight = position_weight(holding.market_value, total_value)
    violations = []
    for clause in ips.clauses:
        if clause.type == "single_position_cap" and weight > float(clause.limit or 0.0) + 1e-9:
            limit = float(clause.limit or 0.0)
            violations.append({
                "holding": holding.ticker,
                "ips_clause_id": clause.id,
                "ips_clause_text": clause.description,
                "severity": clause.severity_if_breached.value,
                "observed_value": round(weight, 6),
                "limit_value": round(limit, 6),
                "explanation": f"{holding.ticker} ({holding.name}) is {weight:.2%} of portfolio, above {limit:.2%} cap.",
                "suggested_action": f"Consider reducing {holding.ticker} by at least {weight - limit:.2%} to <= {limit:.2%}.",
            })
    return {"violations": violations, "checked_holdings": [holding.ticker], "factsheets": {holding.ticker: fs_meta}}


def aggregate_violations_node(state: DiligenceState) -> dict[str, Any]:
    """Evaluate portfolio-wide IPS clauses, deduplicate, and sort by severity."""
    portfolio = Portfolio.model_validate(state["portfolio"])
    ips = IPSPolicy.model_validate(state["ips"])
    factsheets = state.get("factsheets", {})

    portfolio_vs = [
        v
        for clause in ips.clauses if clause.type != "single_position_cap"
        for v in evaluate_clause(clause, portfolio, factsheets)
    ]

    deduped: dict[tuple[str, str], Violation] = {}
    for item in list(state.get("violations", [])) + portfolio_vs:
        v = Violation.model_validate({**item, "suggested_action": sanitize_suggested_action(item["suggested_action"])})
        deduped[(v.holding, v.ips_clause_id)] = v

    return {"aggregated_violations": [v.model_dump(mode="json") for v in sort_violations(list(deduped.values()))]}


def draft_report_node(state: DiligenceState) -> dict[str, Any]:
    """Compile and clause-validate the typed DiligenceReport via Pydantic AI."""
    load_dotenv()
    ips = IPSPolicy.model_validate(state["ips"])
    violations = state.get("aggregated_violations", [])
    client_id = state["client_id"]
    summary = (
        f"Diligence review for {client_id} under {ips.policy_name} IPS identified {len(violations)} violation(s)."
        if violations else f"Diligence review for {client_id} under {ips.policy_name} IPS found 0 violations."
    )

    if os.getenv("USE_FAKE_LLM", "0").strip().lower() in {"1", "true", "yes"}:
        model: Any = TestModel(custom_output_args={
            "client_id": client_id, "ips_name": ips.policy_name, "violations": violations,
            "summary": summary, "disclaimer": ADVICE_DISCLAIMER, "requires_human_review": True,
        })
    else:
        provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
        m_name = os.getenv("LLM_MODEL", "").strip()
        model = f"google:{m_name or 'gemini-3.5-flash-lite'}" if provider == "gemini" else f"openai:{m_name or 'gpt-4o-mini'}"

    agent = Agent(
        model=model,
        output_type=DiligenceReport,
        retries=2,
        validation_context={"valid_clause_ids": ips.clause_ids},
        system_prompt="Compile a DiligenceReport using ONLY the provided deterministic violations, exact IPS clause IDs/text, neutral suggested actions, and the required disclaimer.",
    )
    report = _run_coro_sync(agent.run(json.dumps({
        "client_id": client_id, "ips_name": ips.policy_name,
        "ips_clauses": [c.model_dump(mode="json") for c in ips.clauses],
        "deterministic_violations": violations, "required_disclaimer": ADVICE_DISCLAIMER,
    }))).output
    report.violations = sort_violations(report.violations)
    report.disclaimer = ADVICE_DISCLAIMER
    return {"report": report}


def output_guardrail_node(state: DiligenceState) -> dict[str, Any]:
    """Enforce output compliance guardrails before pausing for human review."""
    enforce_output_guardrails(state["report"], IPSPolicy.model_validate(state["ips"]))  # type: ignore[arg-type]
    return {}


def human_review_node(state: DiligenceState) -> dict[str, Any]:
    """Pause execution via LangGraph interrupt() for advisor approval/rejection/edit."""
    report = state["report"]
    assert report is not None
    reply = interrupt({
        "client_id": state["client_id"],
        "ips_name": state["ips_name"],
        "violation_count": len(report.violations),
        "report": report.model_dump(mode="json"),
    })
    decision = str(reply.get("decision", "rejected")).strip().lower()
    if decision == "edit" and reply.get("edited_summary"):
        report.summary = str(reply["edited_summary"])
        decision = "approved"
    status: Literal["pending", "approved", "rejected"] = "approved" if decision == "approved" else "rejected"
    return {"review_status": status, "reviewer_notes": str(reply.get("notes", "")).strip(), "report": report}


def finalize_node(state: DiligenceState) -> dict[str, Any]:
    """Mark the approved report as finalized."""
    report = state["report"]
    assert report is not None
    report.requires_human_review = False
    return {"report": report}


def build_graph(checkpointer: BaseCheckpointSaver | None = None) -> Any:
    """Build and compile the LangGraph diligence state machine."""
    b = StateGraph(DiligenceState)
    for name, fn in [
        ("input_guardrail", input_guardrail_node), ("load_portfolio", load_portfolio_node),
        ("load_ips", load_ips_node), ("check_holding", check_holding_node),
        ("aggregate_violations", aggregate_violations_node), ("draft_report", draft_report_node),
        ("output_guardrail", output_guardrail_node), ("human_review", human_review_node),
        ("finalize", finalize_node),
    ]:
        b.add_node(name, fn)

    b.add_edge(START, "input_guardrail")
    b.add_conditional_edges("input_guardrail", lambda s: END if s.get("guardrail_error") else "load_portfolio", {"load_portfolio": "load_portfolio", END: END})
    b.add_edge("load_portfolio", "load_ips")
    b.add_conditional_edges("load_ips", fan_out_holdings, ["check_holding", "aggregate_violations"])
    b.add_edge("check_holding", "aggregate_violations")
    b.add_edge("aggregate_violations", "draft_report")
    b.add_edge("draft_report", "output_guardrail")
    b.add_edge("output_guardrail", "human_review")
    b.add_conditional_edges("human_review", lambda s: "finalize" if s.get("review_status") == "approved" else END, {"finalize": "finalize", END: END})
    b.add_edge("finalize", END)
    return b.compile(checkpointer=checkpointer or MemorySaver())


def run_diligence(client_id: str, ips_name: str, user_query: str = "", thread_id: str | None = None, checkpointer: BaseCheckpointSaver | None = None) -> tuple[str, dict[str, Any]]:
    """Run the diligence graph until completion or human_review interrupt."""
    tid = thread_id or str(uuid.uuid4())
    result = build_graph(checkpointer=checkpointer).invoke(
        {"client_id": client_id, "ips_name": ips_name, "user_query": user_query or f"Run IPS diligence check for {client_id} under {ips_name}.", "review_status": "pending", "reviewer_notes": ""},
        config={"configurable": {"thread_id": tid}},
    )
    return tid, result


def resume_review(thread_id: str, decision: str, notes: str = "", edited_summary: str | None = None, checkpointer: BaseCheckpointSaver | None = None) -> dict[str, Any]:
    """Resume a paused diligence graph from human_review."""
    payload: dict[str, Any] = {"decision": decision, "notes": notes}
    if edited_summary is not None:
        payload["edited_summary"] = edited_summary
    return build_graph(checkpointer=checkpointer).invoke(Command(resume=payload), config={"configurable": {"thread_id": thread_id}})
