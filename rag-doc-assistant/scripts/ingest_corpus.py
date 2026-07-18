"""
Standalone ingestion: load every .md/.txt file in corpus/, chunk, embed,
and upsert into the Chroma collection. Run once before starting the API
(or any time you add new files to corpus/).

Usage:
    python scripts/ingest_corpus.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services.ingestion import ingest_documents, load_local_files  # noqa: E402

CORPUS_DIR = Path(__file__).resolve().parent.parent / "corpus"


def main():
    paths = sorted(
        p for p in CORPUS_DIR.glob("*")
        if p.suffix.lower() in {".md", ".txt"}
    )
    if not paths:
        print(f"No .md/.txt files found in {CORPUS_DIR}")
        return

    print(f"Loading {len(paths)} file(s): {[p.name for p in paths]}")
    docs = load_local_files(paths)
    n_chunks = ingest_documents(docs)
    print(f"Indexed {n_chunks} chunks from {len(docs)} document(s).")


if __name__ == "__main__":
    main()
