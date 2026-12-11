"""LangGraph state definition for the Addepar Portfolio Diligence workflow."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, Optional, TypedDict

from agent.schemas import DiligenceReport


def _merge_dicts(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    """Merge dictionary updates from parallel LangGraph branches."""
    merged = dict(left or {})
    if right:
        merged.update(right)
    return merged


class DiligenceState(TypedDict, total=False):
    """Shared state passed through the LangGraph diligence state machine."""

    client_id: str
    ips_name: str
    user_query: str
    holdings: list[dict[str, Any]]
    portfolio: dict[str, Any]
    ips: dict[str, Any]
    factsheets: Annotated[dict[str, Any], _merge_dicts]
    violations: Annotated[list[dict[str, Any]], operator.add]
    aggregated_violations: list[dict[str, Any]]
    checked_holdings: Annotated[list[str], operator.add]
    report: Optional[DiligenceReport]
    review_status: Literal["pending", "approved", "rejected"]
    reviewer_notes: str
    guardrail_error: Optional[str]
