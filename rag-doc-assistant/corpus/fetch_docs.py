"""
Optional: fetch additional documentation pages from the web and save them
as local markdown-ish text files in this corpus/ directory, so they can be
picked up by scripts/ingest_corpus.py alongside the hand-written docs.

The three corpus/*.md files in this repo are original write-ups and are
enough to run the assistant out of the box — this script exists to satisfy
the "or fetch from URLs" ingestion path and to let you extend the corpus
with real, larger doc sets.

Usage:
    python corpus/fetch_docs.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services.ingestion import load_url  # noqa: E402

URLS = [
    "https://fastapi.tiangolo.com/tutorial/query-params/",
    "https://docs.pydantic.dev/latest/concepts/models/",
]

OUT_DIR = Path(__file__).parent


def main():
    for url in URLS:
        try:
            doc = load_url(url)
        except Exception as e:
            print(f"skip {url}: {e}")
            continue
        name = url.rstrip("/").split("/")[-1] or "index"
        out_path = OUT_DIR / f"fetched_{name}.md"
        out_path.write_text(doc.page_content, encoding="utf-8")
        print(f"saved {url} -> {out_path}")


if __name__ == "__main__":
    main()
