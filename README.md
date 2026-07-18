# RAG Technical Documentation Assistant

A self-corrective RAG pipeline built with **LangGraph**, **FastAPI**, and **Chroma**, answering
questions over a small technical documentation corpus with query rewriting, document relevance
grading, and a bounded retry loop.

Built for the Express Analytics AI/ML Engineer Intern take-home assignment.

---

## Overview

The system takes a user's question, rewrites it for better retrieval, searches a vector store,
grades whether the retrieved chunks are actually relevant, and either generates a cited answer or
loops back with a different query rewrite (up to a retry limit) before falling back to an honest
"I don't know" response.

The corpus is three original technical write-ups (FastAPI dependency injection, Pydantic
validation, LangGraph state graphs) — deliberately chosen so the same documentation that explains
*how this project itself works* is also the corpus it answers questions about.

## Architecture

```
                 ┌─────────────────┐
   entry ──────▶ │  Query Analysis  │◀────────────────┐
                 └────────┬─────────┘                  │
                          ▼                             │
                 ┌─────────────────┐                    │
                 │    Retrieval     │                    │
                 └────────┬─────────┘                    │
                          ▼                             │
                 ┌─────────────────┐                    │
                 │ Document Grading │                    │
                 └────────┬─────────┘                    │
                          │                              │
         ┌────────────────┼──────────────────┐           │
         ▼                ▼                  ▼           │
   any relevant?     none relevant,     none relevant,    │
         │            retries left       retries used     │
         ▼                │                  │            │
   ┌───────────┐          ▼                  ▼            │
   │ Generate  │   ┌───────────────┐   ┌───────────┐      │
   └─────┬─────┘   │ Increment     │   │ No Answer │      │
         │          │ Retry Counter │   └─────┬─────┘      │
         ▼          └───────┬───────┘         │            │
        END                 └─────────────────┼────────────┘
                                               ▼
                                              END
```

| Node | Responsibility |
|---|---|
| **Query Analysis** | Rewrites the question for retrieval, classifies it (conceptual / how-to / troubleshooting / api-reference). On a retry pass, it's told the previous rewrite found nothing and prompted for a genuinely different angle. |
| **Retrieval** | Vector similarity search against Chroma using the rewritten query, top-k chunks with metadata. |
| **Document Grading** | One batched LLM call grades all retrieved chunks relevant/irrelevant at once (not one call per chunk — keeps latency and cost down). |
| **Generation** | Answers using only chunks graded relevant, with inline `[source]` citations. |
| **No Answer** (fallback) | Returned when no relevant chunks are found after exhausting retries — an honest "insufficient context" response instead of a hallucinated guess. |

Full state schema and design rationale live in `app/graph/state.py`.

## Design Decisions & Tradeoffs

- **Local embeddings (sentence-transformers) + Groq for generation**, instead of two hosted APIs.
  This means the whole system needs exactly **one** API key, ingestion has no external rate limits,
  and embedding quality is more than sufficient for a 3–5 document corpus — the bottleneck at this
  scale is grading/generation quality, not embedding quality. Tradeoff: a hosted embedding API would
  likely give marginally better retrieval on a much larger, more diverse corpus.
- **Chroma over FAISS**: built-in metadata filtering and disk persistence without extra plumbing,
  which the `GET /documents` endpoint and incremental `/ingest` calls rely on directly.
- **Batched grading (one LLM call for all chunks) over per-chunk grading**: an assignment note
  explicitly calls out prioritizing the grading logic under time pressure; batching keeps it fast
  and cheap while still being genuine per-chunk grading, not a rubber stamp.
- **Retry loop bounded by an explicit `retry_count`/`max_retries` pair in state** rather than a
  single boolean flag — the conditional edge is a plain comparison, and the cap is configurable
  per-request via the API (`max_retries` in `POST /query`).
- **`/ingest` accepts files and URLs in one multipart request** (URLs as a newline/comma-separated
  form field alongside file uploads) rather than splitting into two endpoints, since a single JSON
  body can't carry file bytes.

### Chunking Strategy

`RecursiveCharacterTextSplitter`, chunk size 800 characters (~150–200 tokens), overlap 120,
separators ordered `["\n## ", "\n### ", "\n\n", "\n", ". ", " ", ""]`. Technical docs mix prose with
code blocks and signatures; splitting mid-code-block produces chunks that are useless for retrieval
(a function signature without its explanation, or vice versa). Preferring header and paragraph
boundaries first keeps each chunk topically self-contained — important for the grading node to make
a clean relevant/irrelevant call — while the overlap prevents a definition and its explanation from
landing in separate chunks with no shared context.

### Assumptions

- A single Groq API key is sufficient (no OpenAI/Anthropic keys assumed).
- The corpus is small enough (3–5 docs) that a full-collection metadata scan in
  `list_indexed_sources()` is cheap; this wouldn't scale as-is to a large corpus.
- Feedback storage is a flat JSON file (`data/feedback.json`), appropriate for a take-home, not a
  production data store.

### What I'd improve with more time

- **Hallucination check** (bonus): a Self-RAG-style node verifying each claim in the generated
  answer is actually supported by the cited chunk, looping back to generation with a "be more
  conservative" instruction if not.
- **Web search fallback** (bonus): route to Tavily/Serper when the vector store has no relevant
  results at all, before falling back to "I don't know."
- **Conversation memory**: thread history through state so follow-up questions ("what about
  sub-dependencies?") resolve pronouns/context from the prior turn.
- **Per-chunk grading** as an option for larger corpora, where batching all top-k chunks into one
  prompt would eventually hit context limits.
- **Streaming responses** from `/query` via SSE, matching the pattern in my other RAG project.

## Project Structure

```
app/
├── main.py                 FastAPI app
├── config.py                Settings (env vars)
├── schemas.py                Request/response models
├── api/routes.py             /query /ingest /documents /feedback /health
├── graph/
│   ├── state.py               RAGState schema
│   ├── nodes.py                query_analysis, retrieve, grade_documents, generate, no_answer
│   ├── edges.py                 conditional routing + retry counter
│   └── workflow.py               graph assembly
└── services/
    ├── llm.py                   Groq wrapper
    ├── embeddings.py              local sentence-transformers wrapper
    ├── vector_store.py             Chroma wrapper
    └── ingestion.py                load/chunk/index (files + URLs)
corpus/                       sample doc corpus + fetch_docs.py (URL ingestion path)
scripts/ingest_corpus.py     standalone ingestion script
```

## Setup

**Prerequisites**: Python 3.11+, a [Groq API key](https://console.groq.com) (free tier).

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# edit .env and set GROQ_API_KEY
```

## Running

```bash
# 1. Index the sample corpus
python scripts/ingest_corpus.py

# Terminal 1: Spin up your FastAPI backend
uvicorn app.main:app --reload --port 8000

# Terminal 2: Run the Streamlit UI dashboard
streamlit run ui.py
```

Interactive docs at `http://localhost:8000/docs`.

## Example Requests

**Query:**
```bash
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How do dependencies with yield work in FastAPI?"}'
```
```json
{
  "question": "How do dependencies with yield work in FastAPI?",
  "rewritten_query": "FastAPI dependency yield generator setup teardown lifecycle",
  "query_type": "how-to",
  "answer": "A dependency using yield runs its setup code before the request is handled and its teardown code after the response is sent, even if an exception was raised... [fastapi_dependency_injection.md]",
  "sources": [
    {"source": "fastapi_dependency_injection.md", "chunk_id": "a1b2c3d4", "reason": "directly explains yield-based dependencies and DB session cleanup"}
  ],
  "retries_used": 0,
  "route": "generate"
}
```

**Ingest a URL:**
```bash
curl -X POST http://localhost:8000/api/ingest \
  -F "urls=https://fastapi.tiangolo.com/tutorial/dependencies/"
```

**Ingest files:**
```bash
curl -X POST http://localhost:8000/api/ingest \
  -F "files=@corpus/pydantic_validation.md"
```

**List indexed documents:**
```bash
curl http://localhost:8000/api/documents
```
```json
{"documents": [{"source": "fastapi_dependency_injection.md", "chunks": 6}], "total_chunks": 6}
```

**Feedback:**
```bash
curl -X POST http://localhost:8000/api/feedback \
  -H "Content-Type: application/json" \
  -d '{"question": "How do dependencies work?", "rating": "up", "comment": "Clear and cited well"}'
```

## API Reference

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/api/query` | Ask a question, returns answer + sources + retry/routing metadata |
| `POST` | `/api/ingest` | Ingest documents via file upload and/or URLs |
| `GET` | `/api/documents` | List indexed sources with chunk counts |
| `POST` | `/api/feedback` | Submit thumbs up/down + optional comment |
| `GET` | `/api/health` | Health check |
