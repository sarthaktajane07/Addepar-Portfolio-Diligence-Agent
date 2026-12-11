"""Custom MCP server exposing client portfolios, IPS policies, and RAG factsheets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml
from mcp.server.fastmcp import FastMCP

from rag.ingest import retrieve_factsheet

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "mcp_server" / "data"
PORTFOLIOS_DIR = DATA_DIR / "portfolios"
IPS_DIR = DATA_DIR / "ips"

mcp = FastMCP("addepar-diligence-mcp")


def _load_all_portfolios() -> dict[str, dict[str, Any]]:
    """Load all portfolio JSON files keyed by client_id."""
    portfolios: dict[str, dict[str, Any]] = {}
    for path in sorted(PORTFOLIOS_DIR.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        portfolios[data["client_id"]] = data
    return portfolios


def _load_all_ips() -> dict[str, dict[str, Any]]:
    """Load all IPS YAML templates keyed by lowercase policy name."""
    policies: dict[str, dict[str, Any]] = {}
    for path in sorted(IPS_DIR.glob("*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        policies[data["policy_name"].lower()] = data
    return policies


@mcp.tool()
def list_clients() -> list[str]:
    """List all available client IDs in the portfolio repository."""
    return sorted(_load_all_portfolios().keys())


@mcp.tool()
def get_portfolio_holdings(client_id: str) -> dict[str, Any]:
    """Retrieve the full portfolio JSON (client_id, name, holdings) for a client_id."""
    portfolios = _load_all_portfolios()
    key = client_id.strip()
    if key not in portfolios:
        available = ", ".join(sorted(portfolios.keys()))
        raise ValueError(f"Unknown client_id '{client_id}'. Available clients: {available}")
    return portfolios[key]


@mcp.tool()
def list_ips_policies() -> list[str]:
    """List all available Investment Policy Statement (IPS) policy names."""
    policies = _load_all_ips()
    return [p["policy_name"] for p in policies.values()]


@mcp.tool()
def get_ips_policy(policy_name: str) -> dict[str, Any]:
    """Retrieve an IPS policy dictionary including its description and all clauses with IDs."""
    policies = _load_all_ips()
    key = policy_name.strip().lower()
    if key not in policies:
        available = ", ".join(p["policy_name"] for p in policies.values())
        raise ValueError(f"Unknown IPS policy '{policy_name}'. Available policies: {available}")
    return policies[key]


@mcp.tool()
def get_factsheet(ticker: str, query: str | None = None) -> str:
    """Retrieve holding factsheet text from ChromaDB RAG, filtered by ticker and optional query."""
    clean_ticker = ticker.strip().upper()
    text = retrieve_factsheet(ticker=clean_ticker, query=query)
    if not text:
        raise ValueError(f"No factsheet found for ticker '{ticker}'.")
    return text


@mcp.resource("ips://{policy_name}")
def ips_resource(policy_name: str) -> str:
    """Expose an IPS policy as a JSON-formatted MCP resource."""
    return json.dumps(get_ips_policy(policy_name), indent=2)


if __name__ == "__main__":
    mcp.run(transport="stdio")
