from functools import lru_cache

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Gemini (called through the OpenAI-compatible endpoint using the Agents SDK client)
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash-lite"
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    embedding_model: str = "gemini-embedding-001"
    embedding_batch_size: int = Field(default=32, ge=1, le=512)
    model_timeout_seconds: float = Field(default=60.0, gt=0)
    max_output_tokens: int = Field(default=700, ge=64)

    # Pinecone cloud vector database. If the configured index does not exist,
    # the backend creates a serverless cosine index with these settings.
    pinecone_api_key: str = ""
    pinecone_index_name: str = Field(default="ragbot", min_length=1, max_length=512)
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"
    embedding_dimension: int = Field(default=3072, ge=1)

    # Retrieval
    top_k: int = Field(default=4, ge=1, le=20)
    chunk_size: int = Field(default=1000, ge=100, le=8000)
    chunk_overlap: int = Field(default=150, ge=0)
    max_file_bytes: int = Field(default=10 * 1024 * 1024, ge=1)
    max_upload_files: int = Field(default=10, ge=1, le=100)

    # API limits
    api_key: str = ""
    rate_limit_per_minute: int = Field(default=60, ge=1)
    max_keys: int = Field(default=100_000, ge=100)
    max_concurrent_requests: int = Field(default=128, ge=1)
    queue_timeout_seconds: float = Field(default=2.0, ge=0)
    max_question_chars: int = Field(default=2000, ge=1)
    max_history_messages: int = Field(default=12, ge=0, le=100)
    max_history_chars: int = Field(default=4000, ge=1)
    cache_ttl_seconds: float = Field(default=300.0, gt=0)
    cache_max_entries: int = Field(default=2048, ge=1)

    @model_validator(mode="after")
    def validate_chunking(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
