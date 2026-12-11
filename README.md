# Addepar Portfolio Diligence Agent

An LLM & RAG portfolio diligence agent that reads client portfolios via a custom MCP server, retrieves holding factsheets from ChromaDB (RAG), evaluates concentration and liquidity rules against a configurable Investment Policy Statement (IPS) using deterministic Python calculations, enforces input/output compliance guardrails, produces typed Pydantic AI reports, and pauses for human advisor review in LangGraph and Streamlit.

---

## Architecture & LangGraph Flow

```mermaid
flowchart TD
    A([START]) --> B[input_guardrail]
    B -->|Out-of-scope / Injection| Z([END])
    B -->|In-scope| C[load_portfolio via MCP]
    C --> D[load_ips via MCP]
    D -->|Send per holding| E[check_holding - Parallel]
    E -->|RAG factsheet + deterministic cap| F[aggregate_violations]
    F --> G[draft_report - Pydantic AI]
    G --> H[output_guardrail]
    H --> I[human_review - LangGraph interrupt]
    I -->|Rejected| Z
    I -->|Approved / Edited| J[finalize]
    J --> Z
```

### How Course Concepts Are Applied
- **RAG (Day 4):** [rag/ingest.py](rag/ingest.py) chunks all 22 markdown factsheets by section, embeds them offline with `sentence-transformers` (`all-MiniLM-L6-v2`), and stores them in persistent `./chroma_db` with `ticker`, `sector`, and `liquidity_tier` metadata. `retrieve_factsheet(ticker, query)` filters by `ticker` metadata first and optionally runs semantic search.
- **Pydantic AI (Day 6):** [agent/graph.py](agent/graph.py) (`draft_report_node`) uses `pydantic_ai.Agent` with `output_type=DiligenceReport`, `retries=2`, and `validation_context={"valid_clause_ids": ips.clause_ids}` to guarantee typed, clause-validated reports (using `TestModel` when `USE_FAKE_LLM=1`).
- **LangGraph + MCP (Day 8):** [mcp_server/server.py](mcp_server/server.py) exposes portfolios, IPS policies, and RAG factsheets over stdio via `FastMCP`. [agent/tools.py](agent/tools.py) connects via `langchain-mcp-adapters` (`MultiServerMCPClient`). [agent/graph.py](agent/graph.py) fans out per-holding checks in parallel with `Send`, merges violations with `operator.add`, and pauses at `human_review` via `interrupt()` + `MemorySaver`.
- **Guardrails (Day 9):** [agent/guardrails.py](agent/guardrails.py) implements a two-layer input scope/injection filter (`validate_input`), an output validator (`enforce_output_guardrails`) checking clause IDs, exact clause text, valid severities, and neutral non-directive phrasing, plus a mandatory `ADVICE_DISCLAIMER`.

---

## Setup Instructions

```bash
# 1. Create virtual environment and install dependencies
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# 2. Configure environment variables (optional; FakeLLM works without keys)
cp .env.example .env
# Edit .env to set LLM_PROVIDER=gemini|openai, LLM_MODEL, and API key
# Or set USE_FAKE_LLM=1 for offline deterministic runs

# 3. Build the ChromaDB vector store
python rag/ingest.py

# 4. Run tests
pytest -q

# 5. (Optional) Start the MCP server standalone over stdio
python -m mcp_server.server

# 6. Launch the Streamlit UI
streamlit run app/streamlit_app.py
```

Shortcuts are also available in [Makefile](Makefile): `make setup`, `make ingest`, `make mcp`, `make app`, `make test`, `make eval`.

---

## IPS Format Specification

IPS policies are defined in YAML (examples in [mcp_server/data/ips/](mcp_server/data/ips/)).

### Top-Level Fields
| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `policy_name` | `string` | Yes | Human-readable mandate name (e.g., `Conservative`, `Balanced`, `Aggressive`). |
| `description` | `string` | Yes | Summary of the investment mandate and risk posture. |
| `clauses` | `list[IPSClause]` | Yes | Ordered list of enforceable IPS rules. |

### Clause Fields
| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `id` | `string` | Yes | Unique clause identifier cited in every violation (e.g., `IPS-1.1`). |
| `type` | `enum` | Yes | One of `single_position_cap`, `sector_cap`, `asset_class_range`, `liquidity_min`, `illiquid_max`. |
| `description` | `string` | Yes | Exact human-readable rule text; copied verbatim into `Violation.ips_clause_text`. |
| `limit` | `float` (`0.0–1.0`) | For cap/min/max types | Threshold fraction (required for all types except `asset_class_range`). |
| `min` / `max` | `float` (`0.0–1.0`) | For `asset_class_range` | Inclusive lower and upper allocation bounds (`min <= max`). |
| `asset_class` | `enum` | For `asset_class_range` | One of `equity`, `fixed_income`, `cash`, `alternative`. |
| `severity_if_breached` | `enum` | Yes | `critical`, `moderate`, or `informational`. |

### Supported Clause Types (Examples)
```yaml
- id: IPS-1.1
  type: single_position_cap
  description: No single holding may exceed 8% of total portfolio market value.
  limit: 0.08
  severity_if_breached: critical

- id: IPS-2.1
  type: sector_cap
  description: No single GICS or thematic sector may exceed 25% of total portfolio market value.
  limit: 0.25
  severity_if_breached: moderate

- id: IPS-3.1
  type: asset_class_range
  asset_class: equity
  description: Total equity allocation must remain between 15% and 40% of total portfolio value.
  min: 0.15
  max: 0.40
  severity_if_breached: critical

- id: IPS-4.1
  type: liquidity_min
  description: At least 85% of the portfolio must be liquidatable within 5 trading days under normal market volume.
  limit: 0.85
  severity_if_breached: critical

- id: IPS-4.2
  type: illiquid_max
  description: Illiquid holdings may not exceed 5% of total portfolio market value.
  limit: 0.05
  severity_if_breached: critical
```

### Severity Semantics & Clause Citation
- **`critical`**: Material mandate breach (e.g., single-position concentration or liquidity floor breach) requiring immediate advisor attention.
- **`moderate`**: Structural tilt or sector/asset-class drift outside policy bands.
- **`informational`**: Minor or cash-band variance for advisor awareness.
- **Citation & Ordering:** Every `Violation` records `ips_clause_id` and exact `ips_clause_text`. `DiligenceReport.validate_clause_ids` rejects any unknown clause ID, and `sort_violations` orders violations `critical > moderate > informational`.

### Adding a New Clause Type
1. Add the new type literal to `ClauseType` in [agent/schemas.py](agent/schemas.py) and update `IPSClause.validate_bounds` if it introduces new threshold fields.
2. Implement a pure-Python evaluator function `_eval_<new_type>(clause, portfolio, factsheets)` in [agent/calculations.py](agent/calculations.py) and register it in `_CLAUSE_EVALUATORS`.
3. Add passing and failing unit tests in [tests/test_calculations.py](tests/test_calculations.py).

---

## Evaluation Results

Executed via `USE_FAKE_LLM=1 python -m eval.run_eval` across 30 `(portfolio, IPS)` cases and 5 out-of-scope prompts (saved in [eval/results.md](eval/results.md) and [eval/results.json](eval/results.json)):

| Metric | Value |
| --- | --- |
| Total Cases | 30 |
| Violation Precision | 100.00% |
| Violation Recall | 100.00% |
| Violation F1 | 100.00% |
| Clause-Citation Accuracy | 100.00% |
| Severity Accuracy | 100.00% |
| Guardrail Rejections (Valid Cases) | 0 |
| Out-of-Scope Rejection Rate | 5/5 (100.00%) |

---

## Limitations & Future Work
- **Persistence:** `MemorySaver` stores checkpoints in memory; swap to `SqliteSaver` or `PostgresSaver` for multi-session durability.
- **Custom Portfolio/IPS in Graph:** Currently `load_portfolio` and `load_ips` fetch registered clients/policies from the MCP server by ID; supporting transient uploaded portfolios/edited IPS directly in graph state is a straightforward extension.
- **Live Market Data:** Portfolio prices and ADV values are static synthetic snapshots; integrating live market data feeds would enable real-time diligence.

---

## Deliverables Checklist
| Deliverable | Fulfilled By |
| --- | --- |
| Custom MCP Server (stdio, portfolios/IPS/factsheets) | [mcp_server/server.py](mcp_server/server.py) |
| RAG Factsheet Ingestion & Retrieval (ChromaDB) | [rag/ingest.py](rag/ingest.py) |
| Pydantic v2 Schemas & Clause-ID Validator | [agent/schemas.py](agent/schemas.py) |
| Deterministic Calculations (no LLM math) | [agent/calculations.py](agent/calculations.py) |
| LangChain Tools & LLM Factory (`FakeLLM` + Gemini/OpenAI) | [agent/tools.py](agent/tools.py), [agent/llm.py](agent/llm.py) |
| LangGraph State Machine (parallel `Send` + `interrupt` review) | [agent/state.py](agent/state.py), [agent/graph.py](agent/graph.py) |
| Guardrails (scope filter, output validator, advice disclaimer) | [agent/guardrails.py](agent/guardrails.py) |
| Streamlit UI (Portfolio, IPS Config, Violation Review) | [app/streamlit_app.py](app/streamlit_app.py) |
| Evaluation Set (30 cases + 5 out-of-scope) & Runner | [eval/ground_truth.json](eval/ground_truth.json), [eval/run_eval.py](eval/run_eval.py) |
| Unit & Integration Test Suite | [tests/](tests/) |
| README with IPS Format Spec & Architecture | [README.md](README.md) |
