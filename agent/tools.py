"""LangChain tools wrapping deterministic calculations, RAG, and MCP server tools."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from langchain_core.tools import BaseTool, tool
from langchain_mcp_adapters.client import MultiServerMCPClient

from agent.calculations import (
    asset_class_weights,
    days_to_liquidate,
    evaluate_clause,
    liquidity_score,
    parse_factsheet_markdown,
    position_weight,
    sector_weights,
)
from agent.schemas import Holding, IPSClause, IPSPolicy, Portfolio
from rag.ingest import retrieve_factsheet as _rag_retrieve_factsheet

PROJECT_ROOT = Path(__file__).resolve().parent.parent


async def load_mcp_tools(python_executable: str | None = None) -> list[BaseTool]:
    """Connect to the local MCP server via stdio and return its tools as LangChain tools."""
    venv_python = PROJECT_ROOT / ".venv" / "bin" / "python"
    py_exe = python_executable or (str(venv_python) if venv_python.exists() else sys.executable)
    client = MultiServerMCPClient(
        {
            "addepar-diligence": {
                "transport": "stdio",
                "command": py_exe,
                "args": ["-m", "mcp_server.server"],
                "cwd": str(PROJECT_ROOT),
            }
        }
    )
    return await client.get_tools()


@tool
def analyze_holding(holding_json: str, ips_json: str) -> str:
    """Analyze a single holding against an IPS policy or clause using deterministic math.

    `holding_json` should represent a Holding (optionally with `total_value` to evaluate
    single_position_cap). `ips_json` may be an IPSPolicy or a single IPSClause JSON string.
    """
    raw_holding: dict[str, Any] = json.loads(holding_json)
    total_value = float(raw_holding.pop("total_value", 0.0) or 0.0)
    holding = Holding.model_validate(raw_holding)
    effective_total = total_value if total_value > 0 else holding.market_value
    weight = position_weight(holding.market_value, effective_total)

    raw_ips: dict[str, Any] = json.loads(ips_json)
    if "clauses" in raw_ips:
        clauses = IPSPolicy.model_validate(raw_ips).clauses
    else:
        clauses = [IPSClause.model_validate(raw_ips)]

    # Evaluate single-holding-level caps deterministically
    synthetic_portfolio = Portfolio(
        client_id="SINGLE_HOLDING_CHECK",
        name="Single Holding Context",
        holdings=[holding],
    )
    violations: list[dict[str, Any]] = []
    for clause in clauses:
        if clause.type == "single_position_cap":
            limit = float(clause.limit or 0.0)
            if weight > limit + 1e-9:
                violations.append(
                    {
                        "holding": holding.ticker,
                        "ips_clause_id": clause.id,
                        "ips_clause_text": clause.description,
                        "severity": clause.severity_if_breached.value,
                        "observed_value": round(weight, 6),
                        "limit_value": round(limit, 6),
                        "explanation": (
                            f"{holding.ticker} weight {weight:.2%} exceeds "
                            f"single-position cap {limit:.2%}."
                        ),
                        "suggested_action": f"Trim {holding.ticker} to <= {limit:.2%}.",
                    }
                )
        elif total_value <= 0:
            # Only evaluate portfolio-wide clauses if no external total_value was supplied
            violations.extend(evaluate_clause(clause, synthetic_portfolio, {}))

    return json.dumps(
        {
            "ticker": holding.ticker,
            "market_value": round(holding.market_value, 2),
            "position_weight": round(weight, 6),
            "violations": violations,
        }
    )


@tool
def retrieve_factsheet(ticker: str) -> str:
    """Retrieve the full factsheet text for a holding ticker from the ChromaDB RAG store."""
    return _rag_retrieve_factsheet(ticker=ticker)


@tool
def calculate_concentration(portfolio_json: str) -> str:
    """Compute exact position, sector, and asset-class weights for a portfolio JSON."""
    portfolio = Portfolio.model_validate(json.loads(portfolio_json))
    total = portfolio.total_value
    pos_weights = {
        h.ticker: round(position_weight(h.market_value, total), 6)
        for h in portfolio.holdings
    }
    sec_weights = {k: round(v, 6) for k, v in sector_weights(portfolio).items()}
    ac_weights = {k: round(v, 6) for k, v in asset_class_weights(portfolio).items()}

    return json.dumps(
        {
            "client_id": portfolio.client_id,
            "total_value": round(total, 2),
            "position_weights": pos_weights,
            "sector_weights": sec_weights,
            "asset_class_weights": ac_weights,
        }
    )


@tool
def score_liquidity(holding_json: str, factsheet_text: str) -> str:
    """Compute deterministic days_to_liquidate, liquidity_score, and liquidity_tier for a holding."""
    holding = Holding.model_validate(json.loads(holding_json))
    meta = parse_factsheet_markdown(factsheet_text)
    adv = float(meta.get("avg_daily_volume", 0.0) or 0.0)
    tier = str(meta.get("liquidity_tier", "unknown"))
    guidance_days = float(meta.get("days_to_liquidate", 0.0) or 0.0)

    volume_days = days_to_liquidate(holding.market_value, adv)
    effective_days = (
        guidance_days if tier == "illiquid" else max(volume_days, guidance_days)
    )
    score = liquidity_score(effective_days)

    return json.dumps(
        {
            "ticker": holding.ticker,
            "market_value": round(holding.market_value, 2),
            "liquidity_tier": tier,
            "days_to_liquidate": None if effective_days == float("inf") else round(effective_days, 4),
            "liquidity_score": round(score, 4),
        }
    )
