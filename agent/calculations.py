"""Pure-Python portfolio math and IPS rule checks (no LLM arithmetic)."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Callable

from agent.schemas import IPSClause, Portfolio


def position_weight(holding_value: float, total_value: float) -> float:
    """Return holding_value / total_value (0.0 if either is <= 0)."""
    return holding_value / total_value if total_value > 0 and holding_value > 0 else 0.0


def _group_weights(portfolio: Portfolio, attr: str) -> dict[str, float]:
    total = portfolio.total_value
    if total <= 0:
        return {}
    totals: dict[str, float] = {}
    for h in portfolio.holdings:
        key = getattr(h, attr)
        totals[key] = totals.get(key, 0.0) + h.market_value
    return {k: v / total for k, v in totals.items()}


def sector_weights(portfolio: Portfolio) -> dict[str, float]:
    """Compute portfolio weight per sector."""
    return _group_weights(portfolio, "sector")


def asset_class_weights(portfolio: Portfolio) -> dict[str, float]:
    """Compute portfolio weight per asset class."""
    return _group_weights(portfolio, "asset_class")


def days_to_liquidate(position_value: float, avg_daily_volume_value: float, participation_rate: float = 0.2) -> float:
    """Estimate trading days to exit a position: value / (ADV * participation_rate)."""
    if position_value <= 0:
        return 0.0
    if avg_daily_volume_value <= 0 or participation_rate <= 0:
        return math.inf
    return position_value / (avg_daily_volume_value * participation_rate)


def liquidity_score(days: float) -> float:
    """Convert days-to-liquidate into a 0..1 score (1 = most liquid)."""
    return 0.0 if (math.isinf(days) or days < 0) else 1.0 / (1.0 + days)


def _effective_days(position_value: float, fs: dict[str, Any]) -> float:
    tier = str(fs.get("liquidity_tier", "medium")).lower()
    guidance = float(fs.get("days_to_liquidate", 90.0 if tier == "illiquid" else 0.0) or 0.0)
    if tier == "illiquid":
        return guidance
    adv = float(fs.get("avg_daily_volume", 0.0) or 0.0)
    vol_days = days_to_liquidate(position_value, adv) if adv > 0 else math.inf
    return max(vol_days, guidance)


def liquid_share(portfolio: Portfolio, factsheets: dict[str, dict[str, Any]], max_days: int = 5) -> float:
    """Fraction of portfolio value liquidatable within max_days trading days."""
    total = portfolio.total_value
    if total <= 0:
        return 0.0
    liquid_val = sum(
        h.market_value
        for h in portfolio.holdings
        if str(factsheets.get(h.ticker, {}).get("liquidity_tier", "medium")).lower() != "illiquid"
        and _effective_days(h.market_value, factsheets.get(h.ticker, {})) <= max_days
    )
    return liquid_val / total


def illiquid_share(portfolio: Portfolio, factsheets: dict[str, dict[str, Any]]) -> float:
    """Fraction of portfolio value in illiquid holdings."""
    total = portfolio.total_value
    if total <= 0:
        return 0.0
    return sum(
        h.market_value
        for h in portfolio.holdings
        if str(factsheets.get(h.ticker, {}).get("liquidity_tier", "")).lower() == "illiquid"
    ) / total


def parse_factsheet_markdown(text: str) -> dict[str, Any]:
    """Extract avg_daily_volume, liquidity_tier, and days_to_liquidate from markdown."""
    data: dict[str, Any] = {}
    if m := re.search(r"\*\*Average Daily Volume:\*\*\s*\$?([\d,]+(?:\.\d+)?)", text):
        data["avg_daily_volume"] = float(m.group(1).replace(",", ""))
    if m := re.search(r"\*\*Liquidity Tier:\*\*\s*(\w+)", text, re.IGNORECASE):
        data["liquidity_tier"] = m.group(1).lower()
    if m := re.search(r"\*\*Days-to-Liquidate Guidance:\*\*\s*([\d.]+)", text):
        data["days_to_liquidate"] = float(m.group(1))
    return data


def load_factsheets_from_dir(directory: str | Path) -> dict[str, dict[str, Any]]:
    """Load and parse all *.md factsheets in a directory, keyed by ticker."""
    return {p.stem: parse_factsheet_markdown(p.read_text(encoding="utf-8")) for p in sorted(Path(directory).glob("*.md"))}


def _violation(holding: str, clause: IPSClause, observed: float, limit: float, explanation: str, action: str) -> dict[str, Any]:
    return {
        "holding": holding,
        "ips_clause_id": clause.id,
        "ips_clause_text": clause.description,
        "severity": clause.severity_if_breached.value,
        "observed_value": round(observed, 6),
        "limit_value": round(limit, 6),
        "explanation": explanation,
        "suggested_action": action,
    }


def _eval_single_position_cap(clause: IPSClause, portfolio: Portfolio, _fs: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    total, limit = portfolio.total_value, float(clause.limit or 0.0)
    out = []
    for h in portfolio.holdings:
        w = position_weight(h.market_value, total)
        if w > limit + 1e-9:
            out.append(_violation(
                h.ticker, clause, w, limit,
                f"{h.ticker} ({h.name}) is {w:.2%} of portfolio, above {limit:.2%} cap.",
                f"Consider reducing {h.ticker} by at least {w - limit:.2%} to <= {limit:.2%}.",
            ))
    return out


def _eval_sector_cap(clause: IPSClause, portfolio: Portfolio, _fs: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    limit = float(clause.limit or 0.0)
    return [
        _violation(
            f"SECTOR:{sec}", clause, w, limit,
            f"Sector '{sec}' is {w:.2%}, above {limit:.2%} sector cap.",
            f"Consider reducing {sec} exposure by {w - limit:.2%}.",
        )
        for sec, w in sector_weights(portfolio).items()
        if w > limit + 1e-9
    ]


def _eval_asset_class_range(clause: IPSClause, portfolio: Portfolio, _fs: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    ac = clause.asset_class or ""
    min_w = float(clause.min if clause.min is not None else 0.0)
    max_w = float(clause.max if clause.max is not None else 1.0)
    w = asset_class_weights(portfolio).get(ac, 0.0)
    if w < min_w - 1e-9:
        return [_violation(f"ASSET_CLASS:{ac}", clause, w, min_w, f"{ac} is {w:.2%}, below {min_w:.2%} min.", f"Consider increasing {ac} by {min_w - w:.2%}.")]
    if w > max_w + 1e-9:
        return [_violation(f"ASSET_CLASS:{ac}", clause, w, max_w, f"{ac} is {w:.2%}, above {max_w:.2%} max.", f"Consider reducing {ac} by {w - max_w:.2%}.")]
    return []


def _eval_liquidity_min(clause: IPSClause, portfolio: Portfolio, fs: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    limit, obs = float(clause.limit or 0.0), liquid_share(portfolio, fs, max_days=5)
    if obs < limit - 1e-9:
        return [_violation("PORTFOLIO", clause, obs, limit, f"5-day liquid share is {obs:.2%}, below {limit:.2%}.", f"Consider shifting {limit - obs:.2%} into liquid assets.")]
    return []


def _eval_illiquid_max(clause: IPSClause, portfolio: Portfolio, fs: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    limit, obs = float(clause.limit or 0.0), illiquid_share(portfolio, fs)
    if obs > limit + 1e-9:
        return [_violation("PORTFOLIO", clause, obs, limit, f"Illiquid share is {obs:.2%}, above {limit:.2%}.", f"Consider reducing illiquid holdings by {obs - limit:.2%}.")]
    return []


_CLAUSE_EVALUATORS: dict[str, Callable[[IPSClause, Portfolio, dict[str, dict[str, Any]]], list[dict[str, Any]]]] = {
    "single_position_cap": _eval_single_position_cap,
    "sector_cap": _eval_sector_cap,
    "asset_class_range": _eval_asset_class_range,
    "liquidity_min": _eval_liquidity_min,
    "illiquid_max": _eval_illiquid_max,
}


def evaluate_clause(clause: IPSClause, portfolio: Portfolio, factsheets: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Run the deterministic evaluator for a single IPS clause."""
    fn = _CLAUSE_EVALUATORS.get(clause.type)
    if fn is None:
        raise ValueError(f"Unsupported IPS clause type: {clause.type}")
    return fn(clause, portfolio, factsheets)
