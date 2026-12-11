"""Pydantic v2 schemas for portfolios, IPS policies, violations, and diligence reports."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field, ValidationInfo, model_validator


class Severity(str, Enum):
    """Severity level of an IPS violation."""

    CRITICAL = "critical"
    MODERATE = "moderate"
    INFORMATIONAL = "informational"


SEVERITY_ORDER: dict[Severity, int] = {
    Severity.CRITICAL: 0,
    Severity.MODERATE: 1,
    Severity.INFORMATIONAL: 2,
}


AssetClass = Literal["equity", "fixed_income", "cash", "alternative"]
ClauseType = Literal[
    "single_position_cap",
    "sector_cap",
    "asset_class_range",
    "liquidity_min",
    "illiquid_max",
]


class Holding(BaseModel):
    """A single position within a client portfolio."""

    ticker: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    quantity: float = Field(..., ge=0)
    price: float = Field(..., ge=0)
    asset_class: AssetClass
    sector: str = Field(..., min_length=1)

    @property
    def market_value(self) -> float:
        """Compute current market value of the holding in USD."""
        return self.quantity * self.price


class Portfolio(BaseModel):
    """Client portfolio containing a list of holdings."""

    client_id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    holdings: list[Holding] = Field(default_factory=list)

    @property
    def total_value(self) -> float:
        """Compute total market value of all holdings in the portfolio."""
        return sum(h.market_value for h in self.holdings)


class IPSClause(BaseModel):
    """A single enforceable rule within an Investment Policy Statement."""

    id: str = Field(..., min_length=1)
    type: ClauseType
    description: str = Field(..., min_length=1)
    limit: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    min: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    max: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    asset_class: Optional[AssetClass] = None
    severity_if_breached: Severity

    @model_validator(mode="after")
    def validate_bounds(self) -> IPSClause:
        """Ensure required threshold fields are present for the clause type."""
        if self.type == "asset_class_range":
            if self.asset_class is None:
                raise ValueError("asset_class_range clause requires 'asset_class'")
            if self.min is None or self.max is None:
                raise ValueError("asset_class_range clause requires both 'min' and 'max'")
            if self.min > self.max:
                raise ValueError("asset_class_range 'min' cannot exceed 'max'")
        elif self.limit is None:
            raise ValueError(f"{self.type} clause requires 'limit'")
        return self


class IPSPolicy(BaseModel):
    """An Investment Policy Statement composed of structured clauses."""

    policy_name: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    clauses: list[IPSClause] = Field(default_factory=list)

    @property
    def clause_ids(self) -> list[str]:
        """Return all clause IDs defined in this policy."""
        return [c.id for c in self.clauses]


class Violation(BaseModel):
    """A single IPS violation flagged during portfolio diligence."""

    holding: str = Field(..., min_length=1)
    ips_clause_id: str = Field(..., min_length=1)
    ips_clause_text: str = Field(..., min_length=1)
    severity: Severity
    observed_value: float
    limit_value: float
    explanation: str = Field(..., min_length=1)
    suggested_action: str = Field(..., min_length=1)


def sort_violations(violations: list[Violation]) -> list[Violation]:
    """Return violations ordered critical > moderate > informational."""
    return sorted(violations, key=lambda v: SEVERITY_ORDER[v.severity])


class DiligenceReport(BaseModel):
    """Structured diligence report produced for a client portfolio and IPS."""

    client_id: str = Field(..., min_length=1)
    ips_name: str = Field(..., min_length=1)
    violations: list[Violation] = Field(default_factory=list)
    summary: str = Field(..., min_length=1)
    disclaimer: str = Field(
        default=(
            "This report is generated for portfolio diligence review only and does not "
            "constitute investment advice. All flagged violations require human advisor review."
        )
    )
    requires_human_review: bool = Field(default=True)
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @model_validator(mode="after")
    def validate_clause_ids(self, info: ValidationInfo) -> DiligenceReport:
        """Reject any violation whose ips_clause_id is absent from validation context."""
        if info.context and "valid_clause_ids" in info.context:
            valid_ids = set(info.context["valid_clause_ids"] or [])
            invalid = [v.ips_clause_id for v in self.violations if v.ips_clause_id not in valid_ids]
            if invalid:
                raise ValueError(
                    f"Unknown IPS clause id(s) in violations: {', '.join(sorted(set(invalid)))}"
                )
        return self
