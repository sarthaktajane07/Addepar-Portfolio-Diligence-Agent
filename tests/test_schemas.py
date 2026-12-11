"""Unit tests for agent.schemas."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from agent.schemas import (
    DiligenceReport,
    Holding,
    IPSClause,
    Portfolio,
    Severity,
    Violation,
    sort_violations,
)


def _sample_violation(clause_id: str = "IPS-1.1", severity: Severity = Severity.CRITICAL) -> dict:
    return {
        "holding": "NVDA",
        "ips_clause_id": clause_id,
        "ips_clause_text": "No single holding may exceed 10%.",
        "severity": severity.value,
        "observed_value": 0.22,
        "limit_value": 0.10,
        "explanation": "NVDA is 22% of portfolio.",
        "suggested_action": "Trim NVDA by 12%.",
    }


def test_holding_and_portfolio_values() -> None:
    h1 = Holding(ticker="AAPL", name="Apple", quantity=10, price=200.0, asset_class="equity", sector="Technology")
    h2 = Holding(ticker="AGG", name="Agg Bond", quantity=50, price=100.0, asset_class="fixed_income", sector="Broad Fixed Income")
    p = Portfolio(client_id="C1", name="Test Portfolio", holdings=[h1, h2])
    assert h1.market_value == 2000.0
    assert p.total_value == 7000.0


def test_ips_clause_bounds_validation() -> None:
    with pytest.raises(ValidationError):
        IPSClause(
            id="IPS-3.1",
            type="asset_class_range",
            description="Equity range",
            asset_class="equity",
            min=0.6,
            max=0.4,
            severity_if_breached=Severity.MODERATE,
        )

    with pytest.raises(ValidationError):
        IPSClause(
            id="IPS-1.1",
            type="single_position_cap",
            description="Missing limit",
            severity_if_breached=Severity.CRITICAL,
        )


def test_diligence_report_clause_id_validator_accepts_valid() -> None:
    payload = {
        "client_id": "CLI-001",
        "ips_name": "Conservative",
        "violations": [_sample_violation("IPS-1.1")],
        "summary": "One violation found.",
    }
    report = DiligenceReport.model_validate(payload, context={"valid_clause_ids": ["IPS-1.1", "IPS-2.1"]})
    assert report.requires_human_review is True
    assert len(report.violations) == 1


def test_diligence_report_clause_id_validator_rejects_unknown() -> None:
    payload = {
        "client_id": "CLI-001",
        "ips_name": "Conservative",
        "violations": [_sample_violation("IPS-99.9")],
        "summary": "Unknown clause cited.",
    }
    with pytest.raises(ValidationError, match="Unknown IPS clause id"):
        DiligenceReport.model_validate(payload, context={"valid_clause_ids": ["IPS-1.1", "IPS-2.1"]})


def test_sort_violations_orders_by_severity() -> None:
    v_info = Violation(**_sample_violation("IPS-3.3", Severity.INFORMATIONAL))
    v_mod = Violation(**_sample_violation("IPS-2.1", Severity.MODERATE))
    v_crit = Violation(**_sample_violation("IPS-1.1", Severity.CRITICAL))

    ordered = sort_violations([v_info, v_mod, v_crit])
    assert [v.severity for v in ordered] == [
        Severity.CRITICAL,
        Severity.MODERATE,
        Severity.INFORMATIONAL,
    ]
