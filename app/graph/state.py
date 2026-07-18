"""
State schema for the RAG workflow.

Design notes:
- `rewritten_query` is kept separate from `question` so retrieval always uses
  the latest rewrite, while the original question is preserved for the final
  response and for logging what the user actually asked.
- `documents` (raw retrieval) and `graded_documents` (post-filter) are kept
  separate rather than mutating one list in place, so each stage's output is
  independently inspectable — useful for debugging and for surfacing
  "what got filtered out and why" if needed later.
- `retry_count` / `max_retries` are plain ints rather than a single boolean
  flag so the retry cap is configurable per-request and the conditional edge
  logic is a simple comparison.
"""

from typing import List, Optional, TypedDict


class SourceChunk(TypedDict):
    chunk_id: str
    content: str
    source: str          # document name / URL the chunk came from
    score: float          # similarity score from vector search


class GradedChunk(SourceChunk):
    relevant: bool
    reason: str            # short justification from the grading LLM


class RAGState(TypedDict):
    # Input
    question: str

    # Query Analysis node output
    rewritten_query: str
    query_type: str         # conceptual | how-to | troubleshooting | api-reference

    # Retrieval node output
    documents: List[SourceChunk]

    # Grading node output
    graded_documents: List[GradedChunk]

    # Generation node output
    generation: str
    sources: List[dict]      # citation metadata surfaced in the API response

    # Control flow
    retry_count: int
    max_retries: int
    route: Optional[str]     # set by grading for observability/logging
