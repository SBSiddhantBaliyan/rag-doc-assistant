"""
Node implementations for the RAG StateGraph.

Each node takes the full RAGState and returns a partial dict of updates
(standard LangGraph pattern — returned keys are merged into state).
"""

import json
import logging

from langchain_core.messages import HumanMessage, SystemMessage

from app.config import settings
from app.graph.state import GradedChunk, RAGState, SourceChunk
from app.services.llm import get_llm
from app.services.vector_store import similarity_search

logger = logging.getLogger("rag.nodes")

QUERY_TYPES = {"conceptual", "how-to", "troubleshooting", "api-reference"}


def query_analysis(state: RAGState) -> dict:
    """Rewrite the question for better retrieval and classify its type.

    On a retry pass (retry_count > 0), this also sees that the prior rewrite
    failed to surface relevant docs and is prompted to try a different
    angle rather than repeating the same rewrite.
    """
    llm = get_llm()
    is_retry = state.get("retry_count", 0) > 0

    system = SystemMessage(content=(
        "You rewrite user questions into better search queries for a technical "
        "documentation vector store, and classify the question type.\n"
        "Respond ONLY with JSON: "
        '{"rewritten_query": "...", "query_type": "conceptual|how-to|troubleshooting|api-reference"}\n'
        "The rewritten query should expand abbreviations, add likely synonyms, "
        "and be phrased the way it would appear in documentation prose."
    ))
    prompt = f"Original question: {state['question']}"
    if is_retry:
        prompt += (
            f"\n\nA previous search using the query \"{state.get('rewritten_query', '')}\" "
            "found no relevant documents. Try a meaningfully different rewrite "
            "(different terms, broader or narrower scope) rather than repeating it."
        )

    response = llm.invoke([system, HumanMessage(content=prompt)])
    parsed = _safe_json(response.content, fallback={
        "rewritten_query": state["question"],
        "query_type": "conceptual",
    })

    query_type = parsed.get("query_type", "conceptual")
    if query_type not in QUERY_TYPES:
        query_type = "conceptual"

    return {
        "rewritten_query": parsed.get("rewritten_query", state["question"]),
        "query_type": query_type,
    }


def retrieve(state: RAGState) -> dict:
    """Vector search using the rewritten query."""
    results = similarity_search(state["rewritten_query"], k=settings.top_k)

    documents: list[SourceChunk] = []
    for doc, score in results:
        documents.append({
            "chunk_id": doc.metadata.get("chunk_id", "unknown"),
            "content": doc.page_content,
            "source": doc.metadata.get("source", "unknown"),
            "score": float(score),
        })
    return {"documents": documents}


def grade_documents(state: RAGState) -> dict:
    """Grade each retrieved chunk as relevant/irrelevant in a single batched
    LLM call (one call for all top-k chunks, not one call per chunk) —
    keeps latency and cost down while still doing real per-chunk grading.
    """
    documents = state["documents"]
    if not documents:
        return {"graded_documents": []}

    llm = get_llm()
    chunk_block = "\n\n".join(
        f'[{i}] chunk_id={d["chunk_id"]}\n{d["content"][:600]}'
        for i, d in enumerate(documents)
    )
    system = SystemMessage(content=(
        "You grade retrieved document chunks for relevance to a user's question. "
        "For each chunk, decide if it contains information that would help answer "
        "the question. Be strict: a chunk that is only tangentially related is "
        "irrelevant.\n"
        'Respond ONLY with JSON: {"grades": [{"chunk_id": "...", "relevant": true|false, '
        '"reason": "one short sentence"}]} covering every chunk given.'
    ))
    prompt = f"Question: {state['question']}\n\nChunks:\n{chunk_block}"

    response = llm.invoke([system, HumanMessage(content=prompt)])
    parsed = _safe_json(response.content, fallback={"grades": []})
    grades = {g.get("chunk_id"): g for g in parsed.get("grades", [])}

    graded: list[GradedChunk] = []
    for d in documents:
        g = grades.get(d["chunk_id"], {"relevant": False, "reason": "no grade returned"})
        graded.append({**d, "relevant": bool(g.get("relevant", False)), "reason": g.get("reason", "")})

    return {"graded_documents": graded}


def generate(state: RAGState) -> dict:
    """Generate the final answer grounded in relevant chunks only."""
    relevant = [g for g in state["graded_documents"] if g["relevant"]]
    llm = get_llm()

    context_block = "\n\n".join(
        f'Source: {d["source"]} (chunk {d["chunk_id"]})\n{d["content"]}'
        for d in relevant
    )
    system = SystemMessage(content=(
        "Answer the user's question using ONLY the provided context. "
        "Cite sources inline like [source_name]. If the context is insufficient "
        "to fully answer, say what's missing rather than guessing."
    ))
    prompt = f"Question: {state['question']}\n\nContext:\n{context_block}"

    response = llm.invoke([system, HumanMessage(content=prompt)])

    sources = [
        {"source": d["source"], "chunk_id": d["chunk_id"], "reason": d["reason"]}
        for d in relevant
    ]
    return {"generation": response.content, "sources": sources, "route": "generate"}


def no_answer(state: RAGState) -> dict:
    """Fallback when no relevant documents were found after exhausting retries."""
    return {
        "generation": (
            "I don't have enough information in the indexed documentation to "
            f"answer \"{state['question']}\" confidently. Try rephrasing, or "
            "ingest documentation that covers this topic."
        ),
        "sources": [],
        "route": "no_answer",
    }


def _safe_json(raw: str, fallback: dict) -> dict:
    """LLMs occasionally wrap JSON in markdown fences or add stray text —
    strip fences and attempt to locate the JSON object before giving up."""
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[4:] if text.lower().startswith("json") else text
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end != -1:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                pass
        logger.warning("Failed to parse LLM JSON output, using fallback. Raw: %r", raw[:200])
        return fallback
