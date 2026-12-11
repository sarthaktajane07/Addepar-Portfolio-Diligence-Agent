"""Unit tests for agent.tools and FakeLLM mode."""

from __future__ import annotations

import json
from pathlib import Path

from agent.llm import FakeLLM, get_llm
from agent.tools import (
    analyze_holding,
    calculate_concentration,
    retrieve_factsheet,
    score_liquidity,
)
from rag.ingest import ingest_factsheets

DATA_DIR = Path(__file__).resolve().parent.parent / "mcp_server" / "data"


def test_fake_llm_mode(monkeypatch) -> None:
    monkeypatch.setenv("USE_FAKE_LLM", "1")
    llm = get_llm()
    assert isinstance(llm, FakeLLM)
    resp = llm.invoke("Summarize portfolio violations.")
    assert "Deterministic FakeLLM" in resp.content


def test_calculate_concentration_tool() -> None:
    portfolio_json = (DATA_DIR / "portfolios" / "client_003_single_position_breach.json").read_text()
    res = json.loads(calculate_concentration.invoke({"portfolio_json": portfolio_json}))
    assert res["client_id"] == "CLI-003"
    assert res["position_weights"]["NVDA"] == 0.22
    assert "Technology" in res["sector_weights"]
    assert "equity" in res["asset_class_weights"]


def test_analyze_holding_tool() -> None:
    holding = {
        "ticker": "NVDA",
        "name": "NVIDIA Corp.",
        "quantity": 1760,
        "price": 125.0,
        "asset_class": "equity",
        "sector": "Technology",
        "total_value": 1_000_000.0,
    }
    ips_clause = {
        "id": "IPS-1.1",
        "type": "single_position_cap",
        "description": "No single holding may exceed 10%.",
        "limit": 0.10,
        "severity_if_breached": "critical",
    }
    res = json.loads(
        analyze_holding.invoke(
            {"holding_json": json.dumps(holding), "ips_json": json.dumps(ips_clause)}
        )
    )
    assert res["ticker"] == "NVDA"
    assert res["position_weight"] == 0.22
    assert len(res["violations"]) == 1
    assert res["violations"][0]["ips_clause_id"] == "IPS-1.1"


def test_retrieve_factsheet_and_score_liquidity_tools() -> None:
    ingest_factsheets()
    fs_text = retrieve_factsheet.invoke({"ticker": "PRVEX"})
    assert "Horizon Private Equity Fund IV" in fs_text

    holding = {
        "ticker": "PRVEX",
        "name": "Horizon Private Equity Fund IV",
        "quantity": 2000,
        "price": 100.0,
        "asset_class": "alternative",
        "sector": "Private Markets",
    }
    liq = json.loads(
        score_liquidity.invoke(
            {"holding_json": json.dumps(holding), "factsheet_text": fs_text}
        )
    )
    assert liq["ticker"] == "PRVEX"
    assert liq["liquidity_tier"] == "illiquid"
    assert liq["days_to_liquidate"] == 90.0
    assert 0.0 < liq["liquidity_score"] < 0.05
