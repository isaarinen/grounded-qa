"""Environment-backed configuration for grounded-qa."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or a local `.env` file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    groq_api_key: str = ""
    llm_api_key: str = ""
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_model: str = "qwen/qwen3-32b"
    llm_small_model: str = "llama-3.1-8b-instant"
    llm_timeout_seconds: float = 30.0
    llm_max_retries: int = 3

    embedding_model: str = "BAAI/bge-small-en-v1.5"

    data_dir: Path = Path("data")
    index_db_path: Path = Path("data/index.sqlite")
    embeddings_path: Path = Path("data/processed/embeddings.npz")
    raw_docs_dir: Path = Path("data/raw")

    retrieval_top_k: int = Field(default=5, gt=0)
    rrf_k: int = Field(default=60, gt=0)
    quote_similarity_threshold: float = Field(default=0.85, ge=0.0, le=1.0)

    @property
    def resolved_llm_api_key(self) -> str:
        """Prefer explicit LLM_API_KEY, falling back to GROQ_API_KEY."""
        return self.llm_api_key or self.groq_api_key


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
