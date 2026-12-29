import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

DOMAIN_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


def normalize_domain(value: str) -> str:
    domain = value.strip().lower()
    if not DOMAIN_PATTERN.fullmatch(domain):
        raise ValueError(
            "Domain must be 1-64 characters using letters, numbers, '-' or '_', "
            "and start with a letter or number."
        )
    return domain


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=8000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    domain: str = "general"
    history: list[HistoryMessage] = Field(default_factory=list, max_length=100)
    user_id: str | None = Field(default=None, max_length=64)

    @field_validator("question")
    @classmethod
    def clean_question(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Question cannot be blank")
        return value

    @field_validator("domain")
    @classmethod
    def clean_domain(cls, value: str) -> str:
        return normalize_domain(value)

    @field_validator("user_id")
    @classmethod
    def clean_user_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        return value[:64] or None


class SourceInfo(BaseModel):
    index: int
    source: str
    page: int | None = None
    chunk_index: int
    score: float


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceInfo] = Field(default_factory=list)
    cached: bool = False


class IngestResponse(BaseModel):
    domain: str
    files: int
    chunks: int


class DomainStatsResponse(BaseModel):
    domain: str
    chunks: int
    files: int


class HealthResponse(BaseModel):
    status: str
    collection: str
