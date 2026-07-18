"""
LLM provider. Groq is used for all three LLM-driven nodes (query analysis,
grading, generation) — it's free-tier friendly and fast enough that the
retry loop (query analysis -> retrieve -> grade, up to max_retries times)
doesn't add noticeable latency.

A single low-temperature instance is reused across nodes since none of them
need creative variance — query rewriting, grading, and grounded generation
all benefit from being deterministic-ish.
"""

from functools import lru_cache

from langchain_groq import ChatGroq

from app.config import settings


@lru_cache(maxsize=1)
def get_llm() -> ChatGroq:
    if not settings.groq_api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Copy .env.example to .env and add your key "
            "(https://console.groq.com)."
        )
    return ChatGroq(
        api_key=settings.groq_api_key,
        model=settings.groq_model,
        temperature=0.1,
    )
