"""Grounded RAG Q&A service with PII redaction, citations, and explicit refusal."""

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

from src.config import Settings
from src.ingestion import DocumentChunk, chunk_document
from src.pii import redact_pii
from src.vectorstore import VectorStoreBackend, build_vector_store

REFUSAL_MESSAGE = (
    "I cannot answer this question based on the authorized policy documents available to you."
)

SYSTEM_PROMPT = (
    "You are a grounded enterprise policy assistant. Answer ONLY using the provided context. "
    "Cite every claim inline using [source p.page]. If the context is insufficient, reply with: "
    f"'{REFUSAL_MESSAGE}'"
)


@dataclass(frozen=True)
class Citation:
    source: str
    page: int
    section: str
    score: float


@dataclass(frozen=True)
class RagResponse:
    answer: str
    refused: bool
    citations: list[Citation]
    redacted_entities: dict[str, int]
    retrieved_contexts: list[str]


def _extract_best_sentences(query: str, chunks: list[tuple[DocumentChunk, float]], limit: int = 3) -> str:
    """Deterministic extractive synthesis used in offline/mock mode."""
    query_terms = set(re.findall(r"[a-z0-9]+", query.lower()))
    candidates: list[tuple[int, str, str]] = []
    for chunk, _ in chunks:
        citation_tag = f"[{chunk.metadata['source']} p.{chunk.metadata['page']}]"
        cleaned = re.sub(r"^\[[^\]]+\]\s*", "", chunk.text)
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", cleaned):
            sent = sentence.strip(" -*")
            if len(sent) < 20:
                continue
            terms = set(re.findall(r"[a-z0-9]+", sent.lower()))
            overlap = len(query_terms & terms)
            if overlap > 0:
                candidates.append((overlap, sent, citation_tag))

    candidates.sort(key=lambda item: item[0], reverse=True)
    selected = candidates[:limit]
    if not selected:
        return REFUSAL_MESSAGE
    return " ".join(f"{sent} {tag}" for _, sent, tag in selected)


class RagService:
    def __init__(self, settings: Settings, store: VectorStoreBackend | None = None) -> None:
        self.settings = settings
        self.store = store or build_vector_store(
            settings.vector_store_backend, chroma_persist_dir=settings.chroma_persist_dir
        )

    def ingest_file(
        self,
        file_path: Path,
        access_group: str = "all_employees",
        doc_date: str | None = None,
    ) -> int:
        chunks = chunk_document(
            file_path=file_path,
            access_group=access_group,
            doc_date=doc_date,
            max_chars=self.settings.chunk_max_chars,
            overlap_chars=self.settings.chunk_overlap_chars,
        )
        # Redact PII at ingestion time as defense-in-depth
        sanitized_chunks = [
            DocumentChunk(
                chunk_id=chunk.chunk_id,
                text=redact_pii(chunk.text).text,
                metadata=chunk.metadata,
            )
            for chunk in chunks
        ]
        return self.store.add_chunks(sanitized_chunks)

    def ingest_directory(self, directory: Path, group_map: dict[str, str] | None = None) -> int:
        group_map = group_map or {}
        total = 0
        for file_path in sorted(directory.iterdir()):
            if file_path.is_file() and file_path.suffix.lower() in {".txt", ".md", ".pdf", ".docx", ".xlsx"}:
                access_group = group_map.get(file_path.name, "all_employees")
                total += self.ingest_file(file_path, access_group=access_group)
        return total

    def answer(self, question: str, user_groups: list[str] | None = None) -> RagResponse:
        redaction = redact_pii(question)
        groups = set(user_groups or ["all_employees"])

        results = self.store.search(
            query=redaction.text,
            user_groups=groups,
            top_k=self.settings.top_k,
        )
        strong_results = [
            (chunk, score) for chunk, score in results if score >= self.settings.min_relevance_score
        ]

        if not strong_results:
            return RagResponse(
                answer=REFUSAL_MESSAGE,
                refused=True,
                citations=[],
                redacted_entities=redaction.redacted_counts,
                retrieved_contexts=[],
            )

        citations = [
            Citation(
                source=chunk.metadata["source"],
                page=chunk.metadata["page"],
                section=chunk.metadata["section"],
                score=round(score, 4),
            )
            for chunk, score in strong_results
        ]
        contexts = [chunk.text for chunk, _ in strong_results]

        if self.settings.llm_provider.lower() == "mock":
            answer_text = _extract_best_sentences(redaction.text, strong_results)
            refused = answer_text == REFUSAL_MESSAGE
        else:
            answer_text = self._call_langchain_llm(redaction.text, strong_results)
            refused = REFUSAL_MESSAGE in answer_text

        return RagResponse(
            answer=answer_text,
            refused=refused,
            citations=[] if refused else citations,
            redacted_entities=redaction.redacted_counts,
            retrieved_contexts=contexts,
        )

    def _call_langchain_llm(self, sanitized_question: str, results: list[tuple[DocumentChunk, float]]) -> str:
        """Low-temperature LangChain invocation (OpenAI or Azure OpenAI)."""
        from langchain_openai import AzureChatOpenAI, ChatOpenAI

        context_block = "\n\n".join(
            f"[{chunk.metadata['source']} p.{chunk.metadata['page']}]\n{chunk.text}"
            for chunk, _ in results
        )
        messages = [
            ("system", SYSTEM_PROMPT),
            ("human", f"Context:\n{context_block}\n\nQuestion: {sanitized_question}"),
        ]

        if self.settings.llm_provider.lower() == "azure":
            llm: Any = AzureChatOpenAI(
                azure_endpoint=self.settings.azure_openai_endpoint,
                api_key=self.settings.azure_openai_api_key,
                azure_deployment=self.settings.azure_openai_deployment,
                api_version=self.settings.azure_openai_api_version,
                temperature=0.0,
            )
        else:
            llm = ChatOpenAI(
                api_key=self.settings.openai_api_key,
                model=self.settings.openai_model,
                temperature=0.0,
            )

        return str(llm.invoke(messages).content).strip()
