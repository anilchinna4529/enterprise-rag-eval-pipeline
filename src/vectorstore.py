"""Pluggable vector store abstraction with RBAC metadata filtering."""

from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Iterable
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
        return _source_counts(chunk.metadata for chunk, _ in self._records)


def _source_counts(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: dict[str, dict[str, Any]] = {}
    for metadata in records:
        source = metadata["source"]
        if source not in seen:
            seen[source] = {
                "source": source,
                "access_group": metadata.get("access_group", "all_employees"),
                "date": metadata.get("date"),
                "chunks": 0,
            }
        seen[source]["chunks"] += 1
    return list(seen.values())


class ChromaVectorStore(VectorStoreBackend):
    """Local persistent collection with access filtering before nearest-neighbor ranking."""

    def __init__(self, persist_dir: str = "./chroma_db") -> None:
        import chromadb

        client = chromadb.PersistentClient(path=persist_dir)
        self._collection = client.get_or_create_collection(
            name="policy_chunks", metadata={"hnsw:space": "cosine"}
        )

    def add_chunks(self, chunks: list[DocumentChunk]) -> int:
        if not chunks:
            return 0
        self._collection.upsert(
            ids=[chunk.chunk_id for chunk in chunks],
            documents=[chunk.text for chunk in chunks],
            metadatas=[{"access_group": "all_employees", **chunk.metadata} for chunk in chunks],
        )
        return len(chunks)

    def search(
        self, query: str, user_groups: set[str], top_k: int = 4,
    ) -> list[tuple[DocumentChunk, float]]:
        if top_k <= 0:
            return []
        allowed = user_groups | {"all_employees"}
        result = self._collection.query(
            query_texts=[query],
            n_results=top_k,
            where={"access_group": {"$in": sorted(allowed)}},
            include=["documents", "metadatas", "distances"],
        )
        matches = []
        for chunk_id, text, metadata, distance in zip(
            result["ids"][0], result["documents"][0],
            result["metadatas"][0], result["distances"][0], strict=True,
        ):
            if metadata and metadata.get("access_group") in allowed:
                # The service applies its relevance threshold to cosine similarity.
                matches.append((DocumentChunk(chunk_id, text, metadata), 1.0 - distance))
        return matches

    def list_sources(self) -> list[dict[str, Any]]:
        return _source_counts(self._collection.get(include=["metadatas"])["metadatas"])


def build_vector_store(backend: str, *, chroma_persist_dir: str = "./chroma_db") -> VectorStoreBackend:
    """Factory supporting pluggable enterprise vector backends."""
    normalized = backend.lower()
    if normalized == "local_memory":
        return InMemoryVectorStore()
    if normalized == "chroma":
        return ChromaVectorStore(chroma_persist_dir)
    if normalized in {"faiss", "pinecone", "azure_ai_search"}:
        raise NotImplementedError(
            f"Backend '{normalized}' requires provider credentials and optional SDK setup. "
            "Set VECTOR_STORE_BACKEND=local_memory for offline/CI execution."
        )
    raise ValueError(f"Unknown VECTOR_STORE_BACKEND: {backend}")
