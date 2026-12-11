"""End-to-end demo script running the LangGraph diligence workflow with human review."""

from __future__ import annotations

import json
import os

from langgraph.checkpoint.memory import MemorySaver

from agent.graph import resume_review, run_diligence


def main() -> None:
    os.environ.setdefault("USE_FAKE_LLM", "1")
    checkpointer = MemorySaver()

    print("=== Step 1: Running diligence for CLI-005 under Conservative IPS ===")
    thread_id, paused_state = run_diligence(
        client_id="CLI-005",
        ips_name="Conservative",
        user_query="Check CLI-005 portfolio for Conservative IPS violations.",
        checkpointer=checkpointer,
    )
    interrupts = paused_state.get("__interrupt__", [])
    print(f"Thread ID: {thread_id}")
    print(f"Paused at human_review: {bool(interrupts)}")
    if interrupts:
        payload = interrupts[0].value
        print(
            f"Pending review -> client={payload['client_id']}, "
            f"ips={payload['ips_name']}, violations={payload['violation_count']}"
        )

    print("\n=== Step 2: Auto-approving human_review and finalizing ===")
    final_state = resume_review(
        thread_id=thread_id,
        decision="approved",
        notes="Auto-approved in demo_run.",
        checkpointer=checkpointer,
    )
    report = final_state["report"]
    print(f"Review status: {final_state['review_status']}")
    print(json.dumps(report.model_dump(mode="json"), indent=2))


if __name__ == "__main__":
    main()
