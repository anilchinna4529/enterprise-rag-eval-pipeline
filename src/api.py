"""FastAPI service exposing document ingestion, RBAC-filtered RAG Q&A, and health checks."""

from contextlib import asynccontextmanager
from pathlib import Path
import tempfile
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from src.config import settings
from src.rag_service import RagService

SAMPLE_DATA_DIR = Path(__file__).resolve().parent.parent / "sample_data"
DEFAULT_GROUP_MAP = {
    "hr_remote_work_policy.md": "all_employees",
    "finance_expense_policy.md": "finance",
    "security_access_policy.md": "engineering",
}

rag_service = RagService(settings=settings)


@asynccontextmanager
async def lifespan(_: FastAPI):
    if SAMPLE_DATA_DIR.exists():
        rag_service.ingest_directory(SAMPLE_DATA_DIR, group_map=DEFAULT_GROUP_MAP)
    yield


app = FastAPI(
    title="Enterprise RAG Evaluation Pipeline",
    version="0.1.0",
    description="Grounded multi-format RAG Q&A API with PII redaction and RBAC document filtering.",
    lifespan=lifespan,
)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    user_groups: list[str] = Field(default_factory=lambda: ["all_employees"])


class CitationModel(BaseModel):
    source: str
    page: int
    section: str
    score: float


class QueryResponse(BaseModel):
    answer: str
    refused: bool
    citations: list[CitationModel]
    redacted_entities: dict[str, int]


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "llm_provider": settings.llm_provider,
        "vector_store": settings.vector_store_backend,
        "indexed_documents": len(rag_service.store.list_sources()),
    }


@app.get("/documents")
def list_documents() -> dict[str, Any]:
    return {"documents": rag_service.store.list_sources()}


@app.post("/ingest")
async def ingest_document(
    file: UploadFile = File(...),
    access_group: str = Form("all_employees"),
    doc_date: str | None = Form(None),
) -> dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")
    suffix = Path(file.filename).suffix.lower()
    if suffix not in {".txt", ".md", ".pdf", ".docx", ".xlsx"}:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {suffix}")

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = Path(tmp.name)

    try:
        chunks_added = rag_service.ingest_file(
            file_path=tmp_path,
            access_group=access_group,
            doc_date=doc_date,
        )
    finally:
        tmp_path.unlink(missing_ok=True)

    return {"filename": file.filename, "access_group": access_group, "chunks_added": chunks_added}


@app.post("/query", response_model=QueryResponse)
def query_rag(payload: QueryRequest) -> QueryResponse:
    result = rag_service.answer(question=payload.question, user_groups=payload.user_groups)
    return QueryResponse(
        answer=result.answer,
        refused=result.refused,
        citations=[CitationModel(**c.__dict__) for c in result.citations],
        redacted_entities=result.redacted_entities,
    )
