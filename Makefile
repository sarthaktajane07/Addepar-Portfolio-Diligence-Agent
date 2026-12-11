.PHONY: setup ingest mcp app test eval

PYTHON ?= .venv/bin/python
PIP ?= .venv/bin/pip
PYTEST ?= .venv/bin/pytest
STREAMLIT ?= .venv/bin/streamlit

setup:
	python3.12 -m venv .venv
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

ingest:
	$(PYTHON) rag/ingest.py

mcp:
	$(PYTHON) -m mcp_server.server

app:
	$(STREAMLIT) run app/streamlit_app.py

test:
	$(PYTEST) -q

eval:
	USE_FAKE_LLM=1 $(PYTHON) -m eval.run_eval
