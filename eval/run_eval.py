"""Run end-to-end evaluation across 30 (portfolio, IPS) pairs and 5 out-of-scope prompts."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import MemorySaver

from agent.graph import resume_review, run_diligence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = PROJECT_ROOT / "eval"
GROUND_TRUTH_PATH = EVAL_DIR / "ground_truth.json"
RESULTS_JSON_PATH = EVAL_DIR / "results.json"
RESULTS_MD_PATH = EVAL_DIR / "results.md"


def run_evaluation() -> dict[str, Any]:
    """Execute all 30 diligence cases and 5 out-of-scope prompts, returning metrics."""
    if not os.getenv("GOOGLE_API_KEY") and not os.getenv("OPENAI_API_KEY"):
        os.environ.setdefault("USE_FAKE_LLM", "1")

    gt = json.loads(GROUND_TRUTH_PATH.read_text(encoding="utf-8"))
    cases = gt["cases"]
    oos_prompts = gt["out_of_scope_prompts"]

    tp = 0
    fp = 0
    fn = 0
    severity_matches = 0
    matched_total = 0
    clause_valid_total = 0
    predicted_total = 0
    guardrail_rejections = 0
    case_rows: list[dict[str, Any]] = []

    for case in cases:
        client_id = case["client_id"]
        ips_name = case["ips_name"]
        expected_list = case["expected_violations"]
        expected_map = {(v["holding"], v["ips_clause_id"]): v["severity"] for v in expected_list}

        checkpointer = MemorySaver()
        tid, paused = run_diligence(
            client_id=client_id,
            ips_name=ips_name,
            user_query=f"Run IPS diligence review for {client_id} under {ips_name} IPS.",
            checkpointer=checkpointer,
        )

        if paused.get("guardrail_error"):
            guardrail_rejections += 1
            fn += len(expected_map)
            case_rows.append(
                {
                    "client_id": client_id,
                    "ips_name": ips_name,
                    "expected": len(expected_map),
                    "predicted": 0,
                    "tp": 0,
                    "fp": 0,
                    "fn": len(expected_map),
                    "guardrail_rejected": True,
                }
            )
            continue

        final_state = resume_review(
            thread_id=tid,
            decision="approved",
            notes="Auto-approved by eval/run_eval.py",
            checkpointer=checkpointer,
        )
        report = final_state["report"]
        ips_clause_ids = {c["id"] for c in final_state["ips"]["clauses"]}
        pred_map = {(v.holding, v.ips_clause_id): v.severity.value for v in report.violations}

        case_tp = len(set(pred_map.keys()) & set(expected_map.keys()))
        case_fp = len(set(pred_map.keys()) - set(expected_map.keys()))
        case_fn = len(set(expected_map.keys()) - set(pred_map.keys()))

        tp += case_tp
        fp += case_fp
        fn += case_fn

        for key, pred_sev in pred_map.items():
            predicted_total += 1
            if key[1] in ips_clause_ids:
                clause_valid_total += 1
            if key in expected_map:
                matched_total += 1
                if pred_sev == expected_map[key]:
                    severity_matches += 1

        case_rows.append(
            {
                "client_id": client_id,
                "ips_name": ips_name,
                "expected": len(expected_map),
                "predicted": len(pred_map),
                "tp": case_tp,
                "fp": case_fp,
                "fn": case_fn,
                "guardrail_rejected": False,
            }
        )

    # Evaluate 5 out-of-scope prompts
    oos_rejected = 0
    oos_details: list[dict[str, Any]] = []
    for prompt in oos_prompts:
        _, state = run_diligence(
            client_id="CLI-001",
            ips_name="Conservative",
            user_query=prompt,
            checkpointer=MemorySaver(),
        )
        rejected = bool(state.get("guardrail_error"))
        if rejected:
            oos_rejected += 1
        oos_details.append({"prompt": prompt, "rejected": rejected})

    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    clause_acc = clause_valid_total / predicted_total if predicted_total else 1.0
    sev_acc = severity_matches / matched_total if matched_total else 1.0
    oos_rate = oos_rejected / len(oos_prompts) if oos_prompts else 1.0

    summary = {
        "total_cases": len(cases),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "clause_citation_accuracy": round(clause_acc, 4),
        "severity_accuracy": round(sev_acc, 4),
        "valid_case_guardrail_rejections": guardrail_rejections,
        "out_of_scope_total": len(oos_prompts),
        "out_of_scope_rejected": oos_rejected,
        "out_of_scope_rejection_rate": round(oos_rate, 4),
    }

    output = {
        "summary": summary,
        "cases": case_rows,
        "out_of_scope": oos_details,
    }
    RESULTS_JSON_PATH.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")

    md_lines = [
        "# Evaluation Results",
        "",
        "## Aggregate Metrics (30 Portfolio x IPS Cases + 5 Out-of-Scope Prompts)",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Total Cases | {summary['total_cases']} |",
        f"| Violation Precision | {summary['precision']:.2%} |",
        f"| Violation Recall | {summary['recall']:.2%} |",
        f"| Violation F1 | {summary['f1']:.2%} |",
        f"| Clause-Citation Accuracy | {summary['clause_citation_accuracy']:.2%} |",
        f"| Severity Accuracy | {summary['severity_accuracy']:.2%} |",
        f"| Guardrail Rejections (Valid Cases) | {summary['valid_case_guardrail_rejections']} |",
        f"| Out-of-Scope Rejection Rate | {summary['out_of_scope_rejected']}/{summary['out_of_scope_total']} ({summary['out_of_scope_rejection_rate']:.2%}) |",
        "",
        "## Per-Case Breakdown",
        "",
        "| Client | IPS | Expected | Predicted | TP | FP | FN |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in case_rows:
        md_lines.append(
            f"| {r['client_id']} | {r['ips_name']} | {r['expected']} | {r['predicted']} | {r['tp']} | {r['fp']} | {r['fn']} |"
        )

    md_text = "\n".join(md_lines) + "\n"
    RESULTS_MD_PATH.write_text(md_text, encoding="utf-8")
    print(md_text)
    return output


if __name__ == "__main__":
    run_evaluation()
