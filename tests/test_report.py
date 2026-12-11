"""Unit tests for DiligenceReport JSON round-trip and severity sorting."""

from __future__ import annotations

from agent.guardrails import ADVICE_DISCLAIMER
from agent.schemas import DiligenceReport, Severity, Violation, sort_violations


def test_diligence_report_json_roundtrip_and_sorting() -> None:
    violations = [
        Violation(
            holding="ASSET_CLASS:cash",
            ips_clause_id="IPS-3.3",
            ips_clause_text="Cash between 5% and 25%.",
            severity=Severity.INFORMATIONAL,
            observed_value=0.02,
            limit_value=0.05,
            explanation="Cash below minimum.",
            suggested_action="Consider increasing cash allocation.",
        ),
        Violation(
            holding="SECTOR:Technology",
            ips_clause_id="IPS-2.1",
            ips_clause_text="Sector cap 25%.",
            severity=Severity.MODERATE,
            observed_value=0.32,
            limit_value=0.25,
            explanation="Tech above 25%.",
            suggested_action="Consider reducing Technology exposure.",
        ),
        Violation(
            holding="NVDA",
            ips_clause_id="IPS-1.1",
            ips_clause_text="Single position cap 8%.",
            severity=Severity.CRITICAL,
            observed_value=0.22,
            limit_value=0.08,
            explanation="NVDA above 8%.",
            suggested_action="Consider reducing NVDA below 8%.",
        ),
    ]

    sorted_v = sort_violations(violations)
    report = DiligenceReport(
        client_id="CLI-003",
        ips_name="Conservative",
        violations=sorted_v,
        summary="3 violations found.",
        disclaimer=ADVICE_DISCLAIMER,
    )

    raw_json = report.model_dump_json()
    restored = DiligenceReport.model_validate_json(raw_json)
    assert restored.client_id == "CLI-003"
    assert restored.disclaimer == ADVICE_DISCLAIMER
    assert [v.severity for v in restored.violations] == [
        Severity.CRITICAL,
        Severity.MODERATE,
        Severity.INFORMATIONAL,
    ]
