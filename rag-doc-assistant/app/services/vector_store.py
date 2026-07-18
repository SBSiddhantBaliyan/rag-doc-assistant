"""
Thin wrapper around a persistent Chroma collection.

Chosen over FAISS because it ships with built-in metadata filtering and
persistence to disk without extra plumbing, which matters for the
GET /documents endpoint (listing indexed sources) and for the /ingest
endpoint being able to add documents incrementally across restarts.
"""

from functools import lru_cache
from typing import Iterable

from langchain_chroma import Chroma
from langchain_core.documents import Document

from app.config import settings
from app.services.embeddings import get_embeddings


@lru_cache(maxsize=1)
def get_vector_store() -> Chroma:
    return Chroma(
        collection_name=settings.collection_name,
        embedding_function=get_embeddings(),
        persist_directory=settings.chroma_persist_dir,
    )


def add_documents(docs: Iterable[Document]) -> int:
    store = get_vector_store()
    docs = list(docs)
    if not docs:
        return 0
    store.add_documents(docs)
    return len(docs)


def similarity_search(query: str, k: int) -> list[tuple[Document, float]]:
    store = get_vector_store()
    # Chroma returns (Document, distance) — lower distance = more similar.
    return store.similarity_search_with_score(query, k=k)


def list_indexed_sources() -> list[dict]:
    """Return distinct source documents currently indexed, with chunk counts."""
    store = get_vector_store()
    raw = store.get(include=["metadatas"])
    counts: dict[str, int] = {}
    for meta in raw.get("metadatas", []) or []:
        source = (meta or {}).get("source", "unknown")
        counts[source] = counts.get(source, 0) + 1
    return [{"source": src, "chunks": n} for src, n in sorted(counts.items())]
