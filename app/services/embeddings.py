"""
Embeddings run locally via sentence-transformers rather than a hosted API.

Design decision: this is a deliberate tradeoff. A hosted embedding API
(OpenAI, Gemini) would give marginally better retrieval quality, but running
embeddings locally means the whole system needs exactly one API key (Groq)
instead of two, ingestion has zero external rate limits, and the project is
fully runnable offline once the model is cached. For a 3-5 document corpus,
all-MiniLM-L6-v2 (384-dim, ~80MB) is more than sufficient — the bottleneck in
a system this size is grading/generation quality, not embedding quality.
"""

from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings

from app.config import settings


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=settings.embedding_model)
