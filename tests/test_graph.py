"""Integration tests for the LangGraph diligence workflow."""

from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver

from agent.graph import resume_review, run_diligence


def test_full_graph_parallel_fanout_and_human_review(monkeypatch) -> None:
    monkeypatch.setenv("USE_FAKE_LLM", "1")
    checkpointer = MemorySaver()

    # Portfolio 1: CLI-001 (Conservative Clean, 14 holdings)
    tid1, paused1 = run_diligence(
        client_id="CLI-001",
        ips_name="Conservative",
        user_query="Run IPS diligence review for CLI-001 under Conservative.",
        checkpointer=checkpointer,
    )
    assert "__interrupt__" in paused1
    assert len(paused1["checked_holdings"]) == len(paused1["holdings"])
    assert len(paused1["aggregated_violations"]) == 0

    final1 = resume_review(
        thread_id=tid1,
        decision="approved",
        notes="Looks clean.",
        checkpointer=checkpointer,
    )
    assert final1["review_status"] == "approved"
    assert final1["report"].requires_human_review is False
    assert final1["report"].violations == []

    # Portfolio 2: CLI-005 (Heavy Illiquid, 9 holdings)
    tid2, paused2 = run_diligence(
        client_id="CLI-005",
        ips_name="Conservative",
        user_query="Check CLI-005 concentration and liquidity against Conservative IPS.",
        checkpointer=checkpointer,
    )
    assert "__interrupt__" in paused2
    assert len(paused2["checked_holdings"]) == len(paused2["holdings"])
    assert set(paused2["checked_holdings"]) == {h["ticker"] for h in paused2["holdings"]}
    assert len(paused2["aggregated_violations"]) > 0

    final2 = resume_review(
        thread_id=tid2,
        decision="approved",
        notes="Approved for advisor follow-up.",
        checkpointer=checkpointer,
    )
    assert final2["review_status"] == "approved"
    assert final2["report"].requires_human_review is False
    assert len(final2["report"].violations) == len(paused2["aggregated_violations"])
