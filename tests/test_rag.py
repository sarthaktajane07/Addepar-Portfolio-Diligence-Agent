"""Unit tests for rag.ingest."""

from __future__ import annotations

from pathlib import Path

from rag.ingest import _get_collection, ingest_factsheets, retrieve_factsheet


def test_ingest_idempotent_and_metadata_filtering(tmp_path: Path) -> None:
    chroma_dir = tmp_path / "chroma_test"

    first_count = ingest_factsheets(persist_dir=chroma_dir)
    second_count = ingest_factsheets(persist_dir=chroma_dir)
    assert first_count > 0
    assert first_count == second_count

    collection = _get_collection(chroma_dir)
    assert collection.count() == first_count

    # Retrieve by ticker without query
    prvex_text = retrieve_factsheet("PRVEX", persist_dir=chroma_dir)
    assert "Horizon Private Equity Fund IV" in prvex_text
    assert "Apple Inc." not in prvex_text

    # Retrieve by ticker + semantic query
    risk_text = retrieve_factsheet("AAPL", query="supply chain concentration", persist_dir=chroma_dir)
    assert "Apple" in risk_text or "Supply chain" in risk_text

    # Verify metadata fields exist on stored chunks
    sample = collection.get(where={"ticker": "PRVEX"}, include=["metadatas"])
    assert len(sample["metadatas"]) >= 1
    meta = sample["metadatas"][0]
    assert meta["ticker"] == "PRVEX"
    assert meta["sector"] == "Private Markets"
    assert meta["liquidity_tier"] == "illiquid"
