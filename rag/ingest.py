"""Ingest markdown factsheets into persistent ChromaDB and retrieve by ticker/query."""

from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Any

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FACTSHEETS_DIR = PROJECT_ROOT / "mcp_server" / "data" / "factsheets"
DEFAULT_CHROMA_DIR = PROJECT_ROOT / "chroma_db"
COLLECTION_NAME = "factsheets"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

_CHROMA_LOCK = threading.Lock()
_COLLECTION_CACHE: dict[str, Any] = {}


def _parse_metadata(text: str, fallback_ticker: str) -> dict[str, str]:
    """Extract ticker, sector, and liquidity_tier metadata from a factsheet."""
    ticker_m = re.search(r"\*\*Ticker:\*\*\s*(\S+)", text)
    sector_m = re.search(r"\*\*Sector:\*\*\s*(.+)", text)
    tier_m = re.search(r"\*\*Liquidity Tier:\*\*\s*(\w+)", text, re.IGNORECASE)

    return {
        "ticker": (ticker_m.group(1).strip() if ticker_m else fallback_ticker).upper(),
        "sector": sector_m.group(1).strip() if sector_m else "Unknown",
        "liquidity_tier": tier_m.group(1).strip().lower() if tier_m else "unknown",
    }


def _chunk_markdown(text: str) -> list[str]:
    """Split a markdown factsheet into semantic section chunks."""
    sections = re.split(r"(?=^##\s+)", text.strip(), flags=re.MULTILINE)
    chunks = [s.strip() for s in sections if s.strip()]
    return chunks if chunks else [text.strip()]


def _get_collection(persist_dir: str | Path = DEFAULT_CHROMA_DIR) -> Any:
    """Return or create the persistent ChromaDB factsheets collection (thread-safe)."""
    key = str(Path(persist_dir).resolve())
    with _CHROMA_LOCK:
        if key not in _COLLECTION_CACHE:
            client = chromadb.PersistentClient(path=key)
            embedding_fn = SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL)
            _COLLECTION_CACHE[key] = client.get_or_create_collection(
                name=COLLECTION_NAME,
                embedding_function=embedding_fn,
            )
        return _COLLECTION_CACHE[key]


def ingest_factsheets(
    factsheets_dir: str | Path = DEFAULT_FACTSHEETS_DIR,
    persist_dir: str | Path = DEFAULT_CHROMA_DIR,
) -> int:
    """Load, chunk, embed, and upsert all markdown factsheets into ChromaDB.

    Idempotent: uses deterministic chunk IDs so re-running updates without duplicating.
    Returns the total number of chunks ingested.
    """
    factsheets_path = Path(factsheets_dir)
    collection = _get_collection(persist_dir)

    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict[str, Any]] = []

    for md_path in sorted(factsheets_path.glob("*.md")):
        text = md_path.read_text(encoding="utf-8")
        base_meta = _parse_metadata(text, md_path.stem)
        chunks = _chunk_markdown(text)
        for idx, chunk in enumerate(chunks):
            ids.append(f"{base_meta['ticker']}__chunk_{idx}")
            documents.append(chunk)
            metadatas.append({**base_meta, "chunk_index": idx})

    if ids:
        collection.upsert(ids=ids, documents=documents, metadatas=metadatas)

    return len(ids)


def retrieve_factsheet(
    ticker: str,
    query: str | None = None,
    persist_dir: str | Path = DEFAULT_CHROMA_DIR,
    n_results: int = 3,
) -> str:
    """Retrieve factsheet text for a ticker, optionally ranked by semantic query."""
    clean_ticker = ticker.strip().upper()
    if not clean_ticker:
        return ""

    collection = _get_collection(persist_dir)
    if collection.count() == 0:
        ingest_factsheets(persist_dir=persist_dir)

    if query and query.strip():
        results = collection.query(
            query_texts=[query.strip()],
            where={"ticker": clean_ticker},
            n_results=n_results,
        )
        docs = results.get("documents", [[]])[0]
        return "\n\n".join(docs)

    results = collection.get(where={"ticker": clean_ticker})
    docs = results.get("documents", []) or []
    metas = results.get("metadatas", []) or []
    if not docs:
        return ""

    paired = sorted(
        zip(docs, metas),
        key=lambda item: int(item[1].get("chunk_index", 0)) if item[1] else 0,
    )
    return "\n\n".join(doc for doc, _ in paired)


if __name__ == "__main__":
    count = ingest_factsheets()
    print(f"Ingested {count} factsheet chunks into {DEFAULT_CHROMA_DIR}")
