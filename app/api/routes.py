import json
import logging
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.graph.workflow import run_query
from app.schemas import (
    DocumentsResponse,
    FeedbackRequest,
    FeedbackResponse,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    SourceOut,
)
from app.services.ingestion import ingest_documents, load_local_files, load_url
from app.services.vector_store import list_indexed_sources

logger = logging.getLogger("rag.api")
router = APIRouter()

FEEDBACK_PATH = Path("data/feedback.json")

ALLOWED_UPLOAD_SUFFIXES = {".md", ".txt", ".html", ".htm"}


@router.get("/health")
def health():
    return {"status": "ok"}


@router.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    try:
        result = run_query(req.question, max_retries=req.max_retries)
    except RuntimeError as e:
        # e.g. missing GROQ_API_KEY
        raise HTTPException(status_code=503, detail=str(e))
    except Exception:
        logger.exception("Query failed")
        raise HTTPException(status_code=500, detail="Internal error processing query")

    return QueryResponse(
        question=req.question,
        rewritten_query=result.get("rewritten_query", ""),
        query_type=result.get("query_type", ""),
        answer=result.get("generation", ""),
        sources=[SourceOut(**s) for s in result.get("sources", [])],
        retries_used=result.get("retry_count", 0),
        route=result.get("route", "unknown"),
    )


@router.post("/ingest", response_model=IngestResponse)
async def ingest(
    files: list[UploadFile] = File(default=[]),
    urls: str = Form(default=""),
):
    """Accepts file uploads (multipart) and/or a list of URLs.

    `urls` is a newline- or comma-separated string of URLs sent as a form
    field alongside the files — a single JSON body can't carry both file
    bytes and structured fields in one multipart request, so this keeps the
    endpoint to one request type instead of splitting file vs. URL ingestion
    into two separate routes.
    """
    url_list = [u.strip() for u in urls.replace(",", "\n").splitlines() if u.strip()]

    if not files and not url_list:
        raise HTTPException(status_code=400, detail="Provide at least one file or URL")

    docs = []

    if files:
        with tempfile.TemporaryDirectory() as tmpdir:
            saved_paths = []
            for f in files:
                suffix = Path(f.filename or "").suffix.lower()
                if suffix not in ALLOWED_UPLOAD_SUFFIXES:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Unsupported file type '{suffix}'. Allowed: {sorted(ALLOWED_UPLOAD_SUFFIXES)}",
                    )
                dest = Path(tmpdir) / f.filename
                dest.write_bytes(await f.read())
                saved_paths.append(dest)
            docs.extend(load_local_files(saved_paths))

    for url in url_list:
        try:
            docs.append(load_url(url))
        except Exception as e:
            logger.warning("Failed to fetch %s: %s", url, e)
            raise HTTPException(status_code=422, detail=f"Failed to fetch {url}: {e}")

    if not docs:
        raise HTTPException(status_code=400, detail="No documents could be loaded")

    chunks_indexed = ingest_documents(docs)
    return IngestResponse(documents_loaded=len(docs), chunks_indexed=chunks_indexed)


@router.get("/documents", response_model=DocumentsResponse)
def documents():
    sources = list_indexed_sources()
    total = sum(s["chunks"] for s in sources)
    return DocumentsResponse(documents=sources, total_chunks=total)


@router.post("/feedback", response_model=FeedbackResponse)
def feedback(req: FeedbackRequest):
    FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)

    entries = []
    if FEEDBACK_PATH.exists():
        try:
            entries = json.loads(FEEDBACK_PATH.read_text())
        except json.JSONDecodeError:
            entries = []

    entry_id = str(uuid.uuid4())[:8]
    entries.append({
        "id": entry_id,
        "question": req.question,
        "rating": req.rating,
        "comment": req.comment,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    })
    FEEDBACK_PATH.write_text(json.dumps(entries, indent=2))

    return FeedbackResponse(status="recorded", feedback_id=entry_id)
