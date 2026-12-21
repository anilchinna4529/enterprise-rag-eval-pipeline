"""Exercise the optional backend without installing Chroma or downloading embeddings."""

import sys
from unittest.mock import Mock

import pytest

from src.config import Settings
from src.ingestion import DocumentChunk
from src.rag_service import RagService
from src.vectorstore import InMemoryVectorStore, build_vector_store


def test_local_memory_needs_no_chroma(monkeypatch):
    monkeypatch.setitem(sys.modules, "chromadb", None)
    assert isinstance(build_vector_store("local_memory"), InMemoryVectorStore)


@pytest.fixture
def store_and_collection(monkeypatch, tmp_path):
    module = Mock()
    monkeypatch.setitem(sys.modules, "chromadb", module)
    settings = Settings(vector_store_backend="chroma", chroma_persist_dir=str(tmp_path))
    store = RagService(settings).store
    module.PersistentClient.assert_called_once_with(path=str(tmp_path))
    factory = module.PersistentClient.return_value.get_or_create_collection
    factory.assert_called_once_with(name="policy_chunks", metadata={"hnsw:space": "cosine"})
    return store, factory.return_value


def test_upsert_and_list_sources(store_and_collection):
    store, collection = store_and_collection
    assert store.add_chunks([]) == 0
    collection.upsert.assert_not_called()
    shared = {"source": "public.md"}
    team = {"source": "budget.md", "access_group": "finance", "date": "2025-01-02"}
    chunks = [
        DocumentChunk("a", "One", shared),
        DocumentChunk("b", "Two", shared),
        DocumentChunk("c", "Three", team),
    ]
    assert store.add_chunks(chunks) == 3
    public = {**shared, "access_group": "all_employees"}
    metadata = [public, public, team]
    collection.upsert.assert_called_once_with(
        ids=["a", "b", "c"], documents=["One", "Two", "Three"], metadatas=metadata
    )
    assert "access_group" not in shared
    collection.get.return_value = {"metadatas": metadata}
    assert store.list_sources() == [
        {**public, "date": None, "chunks": 2},
        {**team, "chunks": 1},
    ]
    collection.get.assert_called_once_with(include=["metadatas"])


def test_group_filter_and_cosine_scores(store_and_collection):
    store, collection = store_and_collection
    shared = {"access_group": "all_employees", "source": "public.md"}
    team = {"access_group": "finance", "source": "budget.md"}
    collection.query.return_value = {
        "ids": [["a", "b", "c", "d"]],
        "documents": [["One", "Two", "Restricted", "Unlabelled"]],
        "metadatas": [[team, shared, {"access_group": "engineering"}, {}]],
        "distances": [[0.125, 0.5, 0.1, 0.2]],
    }
    assert store.search("allowance", {"finance"}, top_k=4) == [
        (DocumentChunk("a", "One", team), 0.875),
        (DocumentChunk("b", "Two", shared), 0.5),
    ]
    collection.query.assert_called_once_with(
        query_texts=["allowance"], n_results=4,
        where={"access_group": {"$in": ["all_employees", "finance"]}},
        include=["documents", "metadatas", "distances"],
    )


def test_empty_results_and_public_only_filter(store_and_collection):
    store, collection = store_and_collection
    assert store.search("policy", set(), top_k=0) == []
    collection.query.assert_not_called()
    collection.query.return_value = {
        "ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]],
    }
    assert store.search("policy", set()) == []
    assert collection.query.call_args.kwargs["where"] == {
        "access_group": {"$in": ["all_employees"]}
    }
