"""
LangGraph state definitions for the Query Workflow.
"""
from typing import Any, NotRequired, TypedDict

from app.models.query import Citation, SourceRef
from app.models.retrieval import SearchResult
from app.models.tenant import TenantContext


class QueryWorkflowState(TypedDict):
    """
    State shared across the query workflow graph.
    """
    query: str
    original_query: NotRequired[str]
    normalized_query: NotRequired[str]
    refined_query: NotRequired[str]
    tenant_context: TenantContext
    top_k: int
    document_group_ids: NotRequired[list[str]]

    # Internal state
    intent: str
    intent_confidence: float
    permitted_access_levels: list[str]
    policy_authorized: NotRequired[bool]
    cache_hit: bool
    retrieval_strategy: str

    # Evidence
    dense_results: list[SearchResult]
    bm25_results: list[SearchResult]
    graph_results: list[SearchResult]
    fused_results: list[SearchResult]
    reranked_results: list[SearchResult]
    retrieved_evidence: NotRequired[list[SearchResult]]

    # Validation & Refinement
    confidence_level: str
    confidence_score: float
    confidence_percentage: NotRequired[int | None]
    quality_metrics: NotRequired[dict[str, float | int | str | None]]
    retries: int

    # Generation
    answer: str
    citations: list[Citation]
    sources: list[SourceRef]
    verification_status: str
    refusal_reason: NotRequired[str | None]

    # Coverage & Strict Grounding
    evidence_coverage: str
    answerable: bool
    retrieval_trace: dict[str, Any]
    retrieval_diagnostics: NotRequired[dict[str, Any]]

    # Metadata
    trace_id: str
    latency_ms: int
    error_message: str | None
