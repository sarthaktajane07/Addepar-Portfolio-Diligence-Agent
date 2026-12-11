"""Unit tests for deterministic portfolio calculations and IPS clause evaluators."""

from __future__ import annotations

import json
import math
from pathlib import Path

import yaml

from agent.calculations import (
    asset_class_weights,
    days_to_liquidate,
    evaluate_clause,
    illiquid_share,
    liquid_share,
    liquidity_score,
    load_factsheets_from_dir,
    position_weight,
    sector_weights,
)
from agent.schemas import Holding, IPSClause, IPSPolicy, Portfolio, Severity

DATA_DIR = Path(__file__).resolve().parent.parent / "mcp_server" / "data"


def _make_portfolio(specs: list[tuple[str, float, str, str]]) -> Portfolio:
    holdings = [
        Holding(
            ticker=t,
            name=t,
            quantity=val / 100.0,
            price=100.0,
            asset_class=ac,  # type: ignore[arg-type]
            sector=sec,
        )
        for t, val, ac, sec in specs
    ]
    return Portfolio(client_id="TEST", name="Test Portfolio", holdings=holdings)


def test_basic_weight_and_liquidity_helpers() -> None:
    assert position_weight(250.0, 1000.0) == 0.25
    assert position_weight(100.0, 0.0) == 0.0

    # $2M position with $5M ADV at 20% participation => $1M/day => 2.0 days
    dtl = days_to_liquidate(2_000_000, 5_000_000, participation_rate=0.2)
    assert dtl == 2.0
    assert math.isinf(days_to_liquidate(100_000, 0.0))
    assert 0.0 < liquidity_score(dtl) < 1.0
    assert liquidity_score(math.inf) == 0.0


def test_sector_and_asset_class_weights() -> None:
    p = _make_portfolio([
        ("AAPL", 300_000, "equity", "Technology"),
        ("MSFT", 200_000, "equity", "Technology"),
        ("AGG", 500_000, "fixed_income", "Broad Fixed Income"),
    ])
    sw = sector_weights(p)
    acw = asset_class_weights(p)
    assert round(sw["Technology"], 4) == 0.5
    assert round(acw["equity"], 4) == 0.5
    assert round(acw["fixed_income"], 4) == 0.5


def test_single_position_cap_pass_and_fail() -> None:
    clause = IPSClause(
        id="IPS-1.1",
        type="single_position_cap",
        description="Max 10% single position.",
        limit=0.10,
        severity_if_breached=Severity.CRITICAL,
    )
    p_pass = _make_portfolio([
        (f"T{i}", 100_000, "equity", f"Sec{i}") for i in range(10)
    ])
    p_fail = _make_portfolio([
        ("AAPL", 150_000, "equity", "Technology"),
        *[(f"T{i}", 100_000, "equity", f"Sec{i}") for i in range(8)],
        ("AGG", 50_000, "fixed_income", "Broad"),
    ])

    assert evaluate_clause(clause, p_pass, {}) == []
    violations = evaluate_clause(clause, p_fail, {})
    assert len(violations) == 1
    assert violations[0]["holding"] == "AAPL"
    assert violations[0]["observed_value"] == 0.15


def test_sector_cap_pass_and_fail() -> None:
    clause = IPSClause(
        id="IPS-2.1",
        type="sector_cap",
        description="Max 25% sector.",
        limit=0.25,
        severity_if_breached=Severity.MODERATE,
    )
    p_pass = _make_portfolio([
        ("AAPL", 120_000, "equity", "Technology"),
        ("MSFT", 120_000, "equity", "Technology"),
        ("JNJ", 200_000, "equity", "Healthcare"),
        ("JPM", 200_000, "equity", "Financials"),
        ("AGG", 180_000, "fixed_income", "Broad Fixed Income"),
        ("TLT", 180_000, "fixed_income", "Government Bonds"),
    ])
    p_fail = _make_portfolio([
        ("AAPL", 150_000, "equity", "Technology"),
        ("MSFT", 150_000, "equity", "Technology"),
        ("JNJ", 200_000, "equity", "Healthcare"),
        ("JPM", 200_000, "equity", "Financials"),
        ("AGG", 150_000, "fixed_income", "Broad Fixed Income"),
        ("TLT", 150_000, "fixed_income", "Government Bonds"),
    ])

    assert evaluate_clause(clause, p_pass, {}) == []
    violations = evaluate_clause(clause, p_fail, {})
    assert len(violations) == 1
    assert violations[0]["holding"] == "SECTOR:Technology"
    assert violations[0]["observed_value"] == 0.30


def test_asset_class_range_pass_and_fail() -> None:
    clause = IPSClause(
        id="IPS-3.1",
        type="asset_class_range",
        asset_class="equity",
        description="Equity between 20% and 40%.",
        min=0.20,
        max=0.40,
        severity_if_breached=Severity.CRITICAL,
    )
    p_pass = _make_portfolio([("AAPL", 300_000, "equity", "Technology"), ("AGG", 700_000, "fixed_income", "Broad")])
    p_low = _make_portfolio([("AAPL", 100_000, "equity", "Technology"), ("AGG", 900_000, "fixed_income", "Broad")])
    p_high = _make_portfolio([("AAPL", 600_000, "equity", "Technology"), ("AGG", 400_000, "fixed_income", "Broad")])

    assert evaluate_clause(clause, p_pass, {}) == []
    assert evaluate_clause(clause, p_low, {})[0]["limit_value"] == 0.20
    assert evaluate_clause(clause, p_high, {})[0]["limit_value"] == 0.40


def test_liquidity_min_and_illiquid_max_pass_and_fail() -> None:
    liq_clause = IPSClause(
        id="IPS-4.1",
        type="liquidity_min",
        description="At least 80% liquid within 5 days.",
        limit=0.80,
        severity_if_breached=Severity.CRITICAL,
    )
    illiq_clause = IPSClause(
        id="IPS-4.2",
        type="illiquid_max",
        description="At most 10% illiquid.",
        limit=0.10,
        severity_if_breached=Severity.CRITICAL,
    )
    factsheets = {
        "AAPL": {"avg_daily_volume": 1_000_000_000, "liquidity_tier": "high", "days_to_liquidate": 1},
        "MUBI": {"avg_daily_volume": 350_000, "liquidity_tier": "low", "days_to_liquidate": 10},
        "PRVEX": {"avg_daily_volume": 50_000, "liquidity_tier": "illiquid", "days_to_liquidate": 90},
    }

    p_pass = _make_portfolio([
        ("AAPL", 900_000, "equity", "Technology"),
        ("PRVEX", 100_000, "alternative", "Private Markets"),
    ])
    p_fail = _make_portfolio([
        ("AAPL", 650_000, "equity", "Technology"),
        ("MUBI", 150_000, "fixed_income", "Municipal Bonds"),
        ("PRVEX", 200_000, "alternative", "Private Markets"),
    ])

    assert liquid_share(p_pass, factsheets) == 0.90
    assert illiquid_share(p_pass, factsheets) == 0.10
    assert evaluate_clause(liq_clause, p_pass, factsheets) == []
    assert evaluate_clause(illiq_clause, p_pass, factsheets) == []

    assert len(evaluate_clause(liq_clause, p_fail, factsheets)) == 1
    assert len(evaluate_clause(illiq_clause, p_fail, factsheets)) == 1


def test_synthetic_clean_conservative_portfolio_has_zero_violations() -> None:
    portfolio = Portfolio.model_validate(
        json.loads((DATA_DIR / "portfolios" / "client_001_clean_conservative.json").read_text())
    )
    policy = IPSPolicy.model_validate(
        yaml.safe_load((DATA_DIR / "ips" / "conservative.yaml").read_text())
    )
    factsheets = load_factsheets_from_dir(DATA_DIR / "factsheets")

    all_violations = []
    for clause in policy.clauses:
        all_violations.extend(evaluate_clause(clause, portfolio, factsheets))
    assert all_violations == []
