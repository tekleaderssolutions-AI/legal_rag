"""
config.py — Application settings loaded from .env
"""
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # PostgreSQL
    db_host: str = "localhost"
    db_port: int = 5432
    db_user: str = "postgres"
    db_pass: str = "121414"
    db_name: str = "Legal_acts"

    # OpenAI
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_max_tokens: int = 1024
    openai_temperature: float = 0.1

    # FAISS
    faiss_index_path: str = "output/faiss_index.bin"
    heading_faiss_index_path: str = "output/faiss_heading_index.bin"
    chunk_metadata_path: str = "output/chunk_metadata.json"

    # Retrieval
    bm25_top_k: int = 20
    faiss_top_k: int = 20
    rrf_k: int = 60
    final_top_k: int = 5

    # Embedding
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_batch_size: int = 64

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    log_level: str = "INFO"

    # Local LLM support
    local_llm_backend: str = "ollama"
    local_llm_model: str = "qwen2.5-7b-instruct"
    suggested_local_models: list[str] = [
        "Qwen2.5-7B-Instruct",
        "Mistral-7B-Instruct",
        "Phi-3 Medium",
        "Gemma 2B",
        "Gemma 7B",
    ]

    @property
    def db_url(self) -> str:
        return (
            f"postgresql://{self.db_user}:{self.db_pass}"
            f"@{self.db_host}:{self.db_port}/{self.db_name}"
        )


settings = Settings()
