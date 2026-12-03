"""
Query and Generation API models.
"""
import math
from typing import Any

from pydantic import BaseModel, Field, field_validator


class Citation(BaseModel):
    """Citation back-reference to evidence source."""

    document_id: str
    file_name: str | None = None
    manual_title: str | None = None
    page_number: int
    printed_page_number: str | int | None = None
    pdf_page_number: int | None = None
    section: str | None = None
    chunk_id: str
    snippet: str


class EvidenceSnippet(BaseModel):
    """Snippet of evidence provided to LLM."""

    chunk_id: str
    content: str
    page_number: int
    score: float


class SourceRef(BaseModel):
    """Source reference summarizing document level context."""

    document_id: str
    file_name: str | None = None
    manual_title: str | None = None
    page_number: int
    printed_page_number: str | int | None = None
    pdf_page_number: int | None = None


class ImageEvidence(BaseModel):
    """A relevant figure/diagram associated with retrieved evidence."""

    url: str = Field(..., description="HTTP-accessible URL via /api/v1/images/")
    page: int = Field(..., description="Page number the figure appears on")
    source: str | None = Field(default=None, description="Original document filename")
    caption: str | None = Field(default=None, description="Figure caption or vision summary")
    chunk_id: str = Field(default="", description="Source chunk identifier")


class QueryRequest(BaseModel):
    """POST /api/v1/chat or /search request body."""

    query: str = Field(..., description="User prompt or question")
    top_k: int = Field(default=10, ge=1, le=50, description="Max evidence chunks to retrieve")
    retrieval_profile: str = Field(default="default", description="Retrieval strategy profile")
    document_group_ids: list[str] = Field(default_factory=list, description="Document group UUIDs to filter retrieval")


class QueryResponse(BaseModel):
    """Structured evidence-backed response from Enterprise-RAG."""

    answer: str
    intent: str = Field(default="GENERAL_QA")
    intent_confidence: float = Field(default=1.0)
    citations: list[Citation] = Field(default_factory=list)
    confidence: str = Field(default="HIGH", description="HIGH | MEDIUM | LOW | NOT_ASSESSED")
    confidence_score: float = Field(default=1.0, ge=0.0, le=1.0)
    confidence_percentage: int | None = Field(default=None, ge=0, le=100)
    quality_metrics: dict[str, float | int | str | None] = Field(default_factory=dict)
    evidence: list[EvidenceSnippet] = Field(default_factory=list)
    sources: list[SourceRef] = Field(default_factory=list)
    images: list[ImageEvidence] = Field(default_factory=list)
    tables: list[dict[str, Any]] = Field(default_factory=list)
    pages: list[int] = Field(default_factory=list)
    retrieval_trace: dict[str, Any] = Field(default_factory=dict)
    verification_status: str = Field(default="SUPPORTED", description="SUPPORTED | PARTIALLY_SUPPORTED | UNSUPPORTED")
    trace_id: str
    retrieval_strategy: str
    latency_ms: int

    @field_validator("confidence_score")
    @classmethod
    def _validate_confidence_score(cls, v: float) -> float:
        if not math.isfinite(v) or v < 0.0 or v > 1.0:
            raise ValueError(f"confidence_score must be finite and within [0.0, 1.0], got {v!r}")
        return v

    @field_validator("confidence_percentage")
    @classmethod
    def _validate_confidence_percentage(cls, v: int | None) -> int | None:
        if v is not None and (v < 0 or v > 100):
            raise ValueError(f"confidence_percentage must be within [0, 100], got {v!r}")
        return v
