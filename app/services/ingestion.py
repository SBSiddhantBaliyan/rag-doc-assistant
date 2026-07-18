"""
Ingestion pipeline: load raw text -> chunk -> embed -> upsert into Chroma.

Chunking strategy: RecursiveCharacterTextSplitter with separators ordered to
prefer breaking on markdown headers and paragraph boundaries before falling
back to sentences/words. Technical docs mix prose with code blocks and
signatures; splitting mid-code-block produces chunks that are useless for
retrieval (a function signature without its explanation, or vice versa), so
the separator order below tries headers -> blank lines -> single newlines
-> sentence -> word, keeping code blocks intact where possible.

Chunk size (default 800 chars, ~150-200 tokens) with 120 char overlap:
small enough that each chunk stays topically focused (important for the
grading node to make a clean relevant/irrelevant call), large enough to hold
a complete explanation or short code sample without truncation. The overlap
prevents a definition and its explanation from being split across chunks
with no shared context.
"""

import re
import uuid
from pathlib import Path
from typing import Iterable

import requests
from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings

_splitter = RecursiveCharacterTextSplitter(
    chunk_size=settings.chunk_size,
    chunk_overlap=settings.chunk_overlap,
    separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " ", ""],
)


def load_local_files(paths: Iterable[Path]) -> list[Document]:
    docs = []
    for path in paths:
        text = Path(path).read_text(encoding="utf-8", errors="ignore")
        docs.append(Document(page_content=text, metadata={"source": Path(path).name}))
    return docs


def load_url(url: str, timeout: int = 15) -> Document:
    """Fetch a URL and strip it down to readable text (nav/script/style removed)."""
    resp = requests.get(url, timeout=timeout, headers={"User-Agent": "rag-doc-assistant/1.0"})
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    text = re.sub(r"\n{3,}", "\n\n", soup.get_text("\n"))
    return Document(page_content=text.strip(), metadata={"source": url})


def chunk_documents(docs: list[Document]) -> list[Document]:
    chunks = _splitter.split_documents(docs)
    for chunk in chunks:
        chunk.metadata["chunk_id"] = str(uuid.uuid4())[:8]
    return chunks


def ingest_documents(docs: list[Document]) -> int:
    from app.services.vector_store import add_documents

    chunks = chunk_documents(docs)
    return add_documents(chunks)
