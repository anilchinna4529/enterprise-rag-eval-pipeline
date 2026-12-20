"""Pluggable vector store abstraction with RBAC metadata filtering."""

from abc import ABC, abstractmethod
from collections import Counter
import math
import re
from typing import Any

from src.ingestion import DocumentChunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "can", "will", "what", "when", "where",
    "who", "how", "why", "into", "about", "our", "your", "their", "its", "per",
}


def _tokenize(text: str) -> Counter[str]:
    tokens = [tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in _STOPWORDS and len(tok) > 1]
    return Counter(tokens)


def _cosine_similarity(vec_a: Counter[str], vec_b: Counter[str]) -> float:
    if not vec_a or not vec_b:
        return 0.0
    common = set(vec_a.keys()) & set(vec_b.keys())
    numerator = sum(vec_a[k] * vec_b[k] for k in common)
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return numerator / (norm_a * norm_b)


class VectorStoreBackend(ABC):
    @abstractmethod
    def add_chunks(self, chunks: list[DocumentChunk]) -> int:
        """Index document chunks and return count added."""

    @abstractmethod
    def search(
        self,
        query: str,
        user_groups: set[str],
        top_k: int = 4,
    ) -> list[tuple[DocumentChunk, float]]:
        """Retrieve top-k chunks permitted by the caller's RBAC groups."""

    @abstractmethod
    def list_sources(self) -> list[dict[str, Any]]:
        """Return unique indexed documents and metadata."""


class InMemoryVectorStore(VectorStoreBackend):
    """Lightweight deterministic store for local dev, tests, and CI regression runs."""

    def __init__(self) -> None:
        self._records: list[tuple[DocumentChunk, Counter[str]]] = []

    def add_chunks(self, chunks: list[DocumentChunk]) -> int:
        for chunk in chunks:
            self._records.append((chunk, _tokenize(chunk.text)))
        return len(chunks)

    def search(
        self,
        query: str,
        user_groups: set[str],
        top_k: int = 4,
    ) -> list[tuple[DocumentChunk, float]]:
        query_vec = _tokenize(query)
        allowed = user_groups | {"all_employees"}
        scored: list[tuple[DocumentChunk, float]] = []
        for chunk, doc_vec in self._records:
            if chunk.metadata.get("access_group", "all_employees") not in allowed:
                continue
            score = _cosine_similarity(query_vec, doc_vec)
            if score > 0.0:
                scored.append((chunk, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]

    def list_sources(self) -> list[dict[str, Any]]:
        seen: dict[str, dict[str, Any]] = {}
        for chunk, _ in self._records:
            source = chunk.metadata["source"]
            if source not in seen:
                seen[source] = {
                    "source": source,
                    "access_group": chunk.metadata.get("access_group", "all_employees"),
                    "date": chunk.metadata.get("date"),
                    "chunks": 0,
                }
            seen[source]["chunks"] += 1
        return list(seen.values())


def build_vector_store(backend: str) -> VectorStoreBackend:
    """Factory supporting pluggable enterprise vector backends."""
    normalized = backend.lower()
    if normalized == "local_memory":
        return InMemoryVectorStore()
    if normalized in {"faiss", "chroma", "pinecone", "azure_ai_search"}:
        raise NotImplementedError(
            f"Backend '{normalized}' requires provider credentials and optional SDK setup. "
            "Set VECTOR_STORE_BACKEND=local_memory for offline/CI execution."
        )
    raise ValueError(f"Unknown VECTOR_STORE_BACKEND: {backend}")
