# Addepar Portfolio Diligence Graph

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	input_guardrail(input_guardrail)
	load_portfolio(load_portfolio)
	load_ips(load_ips)
	check_holding(check_holding)
	aggregate_violations(aggregate_violations)
	draft_report(draft_report)
	output_guardrail(output_guardrail)
	human_review(human_review)
	finalize(finalize)
	__end__([<p>__end__</p>]):::last
	__start__ --> input_guardrail;
	aggregate_violations --> draft_report;
	check_holding --> aggregate_violations;
	draft_report --> output_guardrail;
	human_review -.-> __end__;
	human_review -.-> finalize;
	input_guardrail -.-> __end__;
	input_guardrail -.-> load_portfolio;
	load_ips -.-> aggregate_violations;
	load_ips -.-> check_holding;
	load_portfolio --> load_ips;
	output_guardrail --> human_review;
	finalize --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc

```
