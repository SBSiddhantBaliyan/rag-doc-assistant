import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.config import settings

logging.basicConfig(level=settings.log_level.upper())

app = FastAPI(
    title="RAG Technical Documentation Assistant",
    description="Self-corrective LangGraph RAG pipeline over technical docs.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api")


@app.get("/")
def root():
    return {
        "service": "rag-doc-assistant",
        "docs": "/docs",
        "endpoints": ["/api/query", "/api/ingest", "/api/documents", "/api/feedback", "/api/health"],
    }
