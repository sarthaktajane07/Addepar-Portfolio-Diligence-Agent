"""Streamlit UI for the Addepar Portfolio Diligence Agent (3 tabs + sidebar)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import altair as alt
import pandas as pd
import streamlit as st
import yaml
from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver

from agent.calculations import position_weight, sector_weights
from agent.graph import resume_review, run_diligence
from agent.guardrails import ADVICE_DISCLAIMER
from agent.schemas import DiligenceReport, IPSPolicy, Portfolio, Severity

PORTFOLIOS_DIR = PROJECT_ROOT / "mcp_server" / "data" / "portfolios"
IPS_DIR = PROJECT_ROOT / "mcp_server" / "data" / "ips"
SEVERITY_COLORS = {"critical": "#D32F2F", "moderate": "#F57C00", "informational": "#1976D2"}


def _load_portfolios() -> dict[str, Portfolio]:
    return {
        f"{p.client_id} — {p.name}": p
        for path in sorted(PORTFOLIOS_DIR.glob("*.json"))
        for p in [Portfolio.model_validate(json.loads(path.read_text(encoding="utf-8")))]
    }


def _load_ips_templates() -> dict[str, str]:
    return {
        yaml.safe_load(raw)["policy_name"]: raw
        for path in sorted(IPS_DIR.glob("*.yaml"))
        for raw in [path.read_text(encoding="utf-8")]
    }


def _parse_portfolio_upload(uploaded: Any) -> Portfolio:
    if uploaded.name.lower().endswith(".csv"):
        df = pd.read_csv(uploaded)
        req = {"ticker", "name", "quantity", "price", "asset_class", "sector"}
        if missing := req - set(df.columns):
            raise ValueError(f"CSV missing columns: {', '.join(sorted(missing))}")
        return Portfolio.model_validate({
            "client_id": Path(uploaded.name).stem.upper(),
            "name": f"Uploaded ({uploaded.name})",
            "holdings": df[list(req)].to_dict(orient="records"),
        })
    return Portfolio.model_validate(json.loads(uploaded.getvalue().decode("utf-8")))


def _report_markdown(report: DiligenceReport) -> str:
    lines = [
        f"# Portfolio Diligence Report: {report.client_id}",
        f"- **IPS Policy:** {report.ips_name}",
        f"- **Generated At:** {report.generated_at.isoformat()}",
        f"\n## Summary\n{report.summary}\n\n## Violations ({len(report.violations)})",
    ]
    for i, v in enumerate(report.violations, 1):
        lines.append(
            f"### {i}. [{v.severity.value.upper()}] {v.holding} — {v.ips_clause_id}\n"
            f"- **Clause:** {v.ips_clause_text}\n- **Observed vs Limit:** {v.observed_value:.2%} vs {v.limit_value:.2%}\n"
            f"- **Explanation:** {v.explanation}\n- **Suggested Action:** {v.suggested_action}\n"
        )
    lines.append(f"\n---\n**Disclaimer:** {report.disclaimer}")
    return "\n".join(lines)


def main() -> None:
    st.set_page_config(page_title="Addepar Portfolio Diligence Agent", layout="wide")
    for k, default in [("checkpointer", MemorySaver()), ("thread_id", None), ("graph_state", None), ("active_portfolio", None), ("active_ips", None)]:
        st.session_state.setdefault(k, default)

    load_dotenv(PROJECT_ROOT / ".env")
    if not os.getenv("GOOGLE_API_KEY") and not os.getenv("OPENAI_API_KEY"):
        os.environ.setdefault("USE_FAKE_LLM", "1")

    st.title("Addepar Portfolio Diligence Agent")
    with st.sidebar:
        st.header("Diligence Controls")
        mode = "FakeLLM (offline)" if os.getenv("USE_FAKE_LLM", "0") == "1" else f"{os.getenv('LLM_PROVIDER', 'gemini')} / {os.getenv('LLM_MODEL', 'default')}"
        st.caption(f"LLM Mode: `{mode}`")
        user_query = st.text_area("Diligence Request", value="Run IPS concentration and liquidity diligence check.")
        st.divider()
        st.info(ADVICE_DISCLAIMER)

    tab1, tab2, tab3 = st.tabs(["Portfolio", "IPS Config", "Violation Review"])

    with tab1:
        st.subheader("Client Portfolio")
        samples = _load_portfolios()
        portfolio = samples[st.selectbox("Select Client Portfolio", list(samples.keys()))] if st.radio("Source", ["Sample Client", "Upload JSON/CSV"], horizontal=True) == "Sample Client" else None
        if portfolio is None:
            if up := st.file_uploader("Upload Portfolio (.json or .csv)", type=["json", "csv"]):
                try:
                    portfolio = _parse_portfolio_upload(up)
                except Exception as exc:
                    st.error(f"Invalid portfolio file: {exc}")

        if portfolio is not None:
            st.session_state["active_portfolio"] = portfolio
            total = portfolio.total_value
            st.metric("Total Market Value (USD)", f"${total:,.2f}")
            rows = [{
                "Ticker": h.ticker, "Name": h.name, "Asset Class": h.asset_class, "Sector": h.sector,
                "Quantity": h.quantity, "Price ($)": h.price, "Market Value ($)": round(h.market_value, 2),
                "Weight (%)": round(position_weight(h.market_value, total) * 100, 2),
            } for h in portfolio.holdings]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            sec_df = pd.DataFrame([{"Sector": s, "Weight (%)": round(w * 100, 2)} for s, w in sector_weights(portfolio).items()])
            st.altair_chart(
                alt.Chart(sec_df).mark_arc(innerRadius=45).encode(
                    theta="Weight (%):Q", color="Sector:N", tooltip=["Sector", "Weight (%)"]
                ).properties(title="Sector Allocation (%)", height=320),
                use_container_width=True,
            )

    with tab2:
        st.subheader("Investment Policy Statement (IPS) Configuration")
        templates = _load_ips_templates()
        if st.radio("IPS Source", ["Template", "Upload / Edit YAML"], horizontal=True) == "Template":
            yaml_text = templates[st.selectbox("Select IPS Template", list(templates.keys()))]
        else:
            up_y = st.file_uploader("Upload IPS YAML", type=["yaml", "yml"])
            yaml_text = st.text_area("Edit IPS YAML", value=up_y.getvalue().decode("utf-8") if up_y else templates["Conservative"], height=260)

        try:
            ips = IPSPolicy.model_validate(yaml.safe_load(yaml_text))
            st.success(f"Valid IPS: **{ips.policy_name}** ({len(ips.clauses)} clauses)")
            df = pd.DataFrame([{
                "id": c.id, "type": c.type, "asset_class": c.asset_class or "", "limit": c.limit,
                "min": c.min, "max": c.max, "severity_if_breached": c.severity_if_breached.value, "description": c.description,
            } for c in ips.clauses])
            edited = st.data_editor(df, use_container_width=True, hide_index=True, num_rows="fixed")
            rebuilt = []
            for r in edited.to_dict(orient="records"):
                item = {k: r[k] for k in ("id", "type", "description", "severity_if_breached")}
                if r["asset_class"]:
                    item["asset_class"] = r["asset_class"]
                for bound in ("limit", "min", "max"):
                    if pd.notna(r[bound]):
                        item[bound] = float(r[bound])
                rebuilt.append(item)
            st.session_state["active_ips"] = IPSPolicy.model_validate({"policy_name": ips.policy_name, "description": ips.description, "clauses": rebuilt})
        except Exception as exc:
            st.error(f"IPS validation error: {exc}")
            st.session_state["active_ips"] = None

    with tab3:
        st.subheader("Violation Review & Advisor Sign-Off")
        active_p, active_i = st.session_state["active_portfolio"], st.session_state["active_ips"]
        if not active_p or not active_i:
            st.warning("Select a valid Portfolio (Tab 1) and IPS Policy (Tab 2) first.")
        elif st.button("Run Diligence", type="primary"):
            with st.spinner("Running MCP fetch, RAG retrieval, parallel checks, and guardrails..."):
                tid, state = run_diligence(active_p.client_id, active_i.policy_name, user_query, checkpointer=st.session_state["checkpointer"])
                st.session_state["thread_id"], st.session_state["graph_state"] = tid, state

        if state := st.session_state.get("graph_state"):
            if state.get("guardrail_error"):
                st.error(state["guardrail_error"])
            else:
                interrupts = state.get("__interrupt__", [])
                report = state.get("report") or (DiligenceReport.model_validate(interrupts[0].value["report"]) if interrupts else None)
                if report:
                    st.markdown(f"**Summary:** {report.summary}")
                    if not report.violations:
                        st.success("No IPS violations flagged.")
                    for sev in (Severity.CRITICAL, Severity.MODERATE, Severity.INFORMATIONAL):
                        if group := [v for v in report.violations if v.severity == sev]:
                            st.markdown(f"<h4 style='color:{SEVERITY_COLORS[sev.value]};'>{sev.value.upper()} ({len(group)})</h4>", unsafe_allow_html=True)
                            for v in group:
                                with st.container(border=True):
                                    st.markdown(f"**{v.holding}** | `{v.ips_clause_id}` — {v.ips_clause_text}")
                                    st.caption(f"Observed: {v.observed_value:.2%} | Limit: {v.limit_value:.2%}")
                                    st.write(f"{v.explanation}\n\n**Suggested Action:** {v.suggested_action}")

                    st.divider()
                    notes = st.text_input("Reviewer Notes", value=state.get("reviewer_notes", ""))
                    if interrupts:
                        c1, c2, c3 = st.columns(3)
                        for col, label, dec in [(c1, "Approve", "approved"), (c2, "Reject", "rejected")]:
                            if col.button(label, type="primary" if dec == "approved" else "secondary"):
                                st.session_state["graph_state"] = resume_review(st.session_state["thread_id"], dec, notes, checkpointer=st.session_state["checkpointer"])
                                st.rerun()
                        edited_sum = c3.text_input("Edited Summary (optional)", value=report.summary)
                        if c3.button("Edit & Approve"):
                            st.session_state["graph_state"] = resume_review(st.session_state["thread_id"], "edit", notes, edited_sum, checkpointer=st.session_state["checkpointer"])
                            st.rerun()

                    if state.get("review_status") == "approved":
                        st.success("Report approved and finalized.")
                        d1, d2 = st.columns(2)
                        d1.download_button("Download Report (JSON)", report.model_dump_json(indent=2), f"{report.client_id}_{report.ips_name}_report.json", "application/json")
                        d2.download_button("Download Report (Markdown)", _report_markdown(report), f"{report.client_id}_{report.ips_name}_report.md", "text/markdown")
                    elif state.get("review_status") == "rejected":
                        st.warning("Report was rejected by reviewer. Download is disabled.")

        st.divider()
        st.caption(ADVICE_DISCLAIMER)


if __name__ == "__main__":
    main()
