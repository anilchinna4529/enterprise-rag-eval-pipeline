"""Application settings loaded from environment variables."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    llm_provider: str = "mock"  # mock | openai | azure
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_temperature: float = 0.0

    azure_openai_endpoint: str = ""
    azure_openai_api_key: str = ""
    azure_openai_deployment: str = "gpt-4o-mini"
    azure_openai_api_version: str = "2024-06-01"

    vector_store_backend: str = "local_memory"  # local_memory | faiss | chroma | pinecone | azure_ai_search
    chroma_persist_dir: str = "./chroma_db"
    faiss_index_dir: str = "./data/vectorstore/faiss"
    pinecone_api_key: str = ""
    pinecone_index_name: str = "enterprise-policies"
    azure_search_endpoint: str = ""
    azure_search_api_key: str = ""
    azure_search_index: str = "enterprise-policies"

    langsmith_tracing: bool = False
    langsmith_api_key: str = ""
    langsmith_project: str = "enterprise-rag-eval-pipeline"

    chunk_max_chars: int = 900
    chunk_overlap_chars: int = 120
    top_k: int = 4
    min_relevance_score: float = 0.18


settings = Settings()
