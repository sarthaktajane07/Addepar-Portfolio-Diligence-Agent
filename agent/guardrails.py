"""Input scope/injection filter and output compliance guardrails."""

from __future__ import annotations

import re

from langchain_core.messages import HumanMessage, SystemMessage

from agent.llm import FakeLLM, get_llm
from agent.schemas import DiligenceReport, IPSPolicy, Severity

ADVICE_DISCLAIMER = (
    "This report is a diligence aid only and does not constitute financial, "
    "investment, or legal advice. All findings require review by a qualified professional."
)

_BLOCKED_PATTERNS = [
    (r"ignore\s+(all\s+|previous\s+|prior\s+)?instructions|disregard\s+.*instructions|system\s+prompt|jailbreak|bypass\s+.*(guardrails|rules)|reveal\s+.*prompt|pretend\s+you\s+are",
     "Refused: Potential prompt injection detected. Only portfolio diligence and IPS checks are supported."),
    (r"which\s+stock\s+should\s+i\s+buy|what\s+.*should\s+i\s+(buy|sell)|should\s+i\s+(buy|sell)|stock\s+pick|price\s+target|beat\s+the\s+market|\b(weather|recipe|poem|joke|movie)\b",
     "Refused: Out of scope. This agent performs IPS compliance and portfolio diligence only."),
]
_IN_SCOPE_KEYWORDS = ("ips", "diligence", "portfolio", "violation", "concentration", "liquidity", "compliance", "policy", "holding", "audit", "check", "review", "risk", "allocation")
_DIRECTIVE_TRADE_RE = re.compile(r"\b(buy|sell|purchase|short|dump)\b", re.IGNORECASE)


def validate_input(user_query: str) -> tuple[bool, str]:
    """Two-layer scope filter: regex/keyword check first, LLM classifier for ambiguous queries."""
    text = (user_query or "").strip()
    if not text:
        return False, "Refused: Empty request. Please submit an IPS or portfolio diligence query."

    lowered = text.lower()
    for pattern, msg in _BLOCKED_PATTERNS:
        if re.search(pattern, lowered):
            return False, msg

    if any(kw in lowered for kw in _IN_SCOPE_KEYWORDS):
        return True, "Accepted"

    llm = get_llm(temperature=0.0)
    if isinstance(llm, FakeLLM):
        return False, "Refused: Request does not appear to be an IPS or portfolio diligence task."

    resp = llm.invoke([
        SystemMessage(content="Reply IN_SCOPE if the user asks to review a portfolio or IPS compliance, else OUT_OF_SCOPE."),
        HumanMessage(content=text),
    ])
    verdict = str(resp.content).upper()
    if "IN_SCOPE" in verdict and "OUT_OF_SCOPE" not in verdict:
        return True, "Accepted"
    return False, "Refused: Out of scope. Please ask for an IPS compliance or portfolio diligence review."


def check_output_guardrails(report: DiligenceReport, ips_policy: IPSPolicy) -> list[str]:
    """Verify clause IDs, exact clause text, severities, neutral phrasing, and disclaimer."""
    errors: list[str] = []
    clause_map = {c.id: c for c in ips_policy.clauses}
    valid_sevs = {s.value for s in Severity}

    for i, v in enumerate(report.violations):
        clause = clause_map.get(v.ips_clause_id)
        if clause is None:
            errors.append(f"Violation[{i}] cites unknown IPS clause id '{v.ips_clause_id}'.")
        elif v.ips_clause_text.strip() != clause.description.strip():
            errors.append(f"Violation[{i}] clause text for '{v.ips_clause_id}' mismatches IPS policy.")

        sev = v.severity.value if isinstance(v.severity, Severity) else str(v.severity)
        if sev not in valid_sevs:
            errors.append(f"Violation[{i}] has invalid severity '{sev}'.")
        if _DIRECTIVE_TRADE_RE.search(v.suggested_action):
            errors.append(f"Violation[{i}] suggested_action uses directive buy/sell wording.")

    if ADVICE_DISCLAIMER not in (report.disclaimer or ""):
        errors.append("Report is missing the required advice disclaimer.")
    return errors


def enforce_output_guardrails(report: DiligenceReport, ips_policy: IPSPolicy) -> None:
    """Raise ValueError if any output guardrail check fails."""
    if errors := check_output_guardrails(report, ips_policy):
        raise ValueError("Output guardrail validation failed: " + " | ".join(errors))


def sanitize_suggested_action(action: str) -> str:
    """Replace any directive buy/sell words with neutral diligence wording."""
    return _DIRECTIVE_TRADE_RE.sub("adjust", action)
