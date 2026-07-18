"""
Conditional edge: decides where to go after document grading.

- Any relevant docs found        -> "generate"
- None relevant, retries left    -> "retry"  (loop back for a fresh rewrite)
- None relevant, retries exhausted -> "no_answer"
"""

from app.graph.state import RAGState


def route_after_grading(state: RAGState) -> str:
    relevant = [g for g in state["graded_documents"] if g["relevant"]]
    if relevant:
        return "generate"
    if state.get("retry_count", 0) < state.get("max_retries", 2):
        return "retry"
    return "no_answer"


def increment_retry(state: RAGState) -> dict:
    """Small node placed on the retry path so the counter is bumped exactly
    once per loop, before control returns to query_analysis."""
    return {"retry_count": state.get("retry_count", 0) + 1}
