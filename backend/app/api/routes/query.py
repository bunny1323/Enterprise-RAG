"""
Query and Chat API Routes.
POST /api/v1/chat   — Grounded RAG conversational endpoint
POST /api/v1/search — Raw search endpoint (Retrieval only)
POST /api/v1/rag/debug — RAG pipeline debug endpoint
"""

import asyncio
import time
import uuid
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request, status

from app.agents.query_workflow.graph import build_query_graph
from app.agents.query_workflow.nodes import QueryNodes
from app.agents.query_workflow.state import QueryWorkflowState
from app.agents.retrieval.agent import RetrievalAgent
from app.agents.retrieval.state import QueryState
from app.api.dependencies import (
    CheckpointerDep,
    PostgresDep,
    SettingsDep,
    TenantContextDep,
    require_authenticated_access,
)
from app.config.logging import get_logger
from app.infrastructure.opa.client import OPAClient
from app.infrastructure.redis.client import RedisClient
from app.models.query import (
    EvidenceSnippet,
    ImageEvidence,
    QueryRequest,
    QueryResponse,
)
from app.models.tenant import TenantContext
from app.services.cache.semantic import SemanticCacheService
from app.services.cache.service import CacheService
from app.services.confidence.service import ConfidenceScoringService
from app.services.embeddings.service import EmbeddingService
from app.services.generation.citations import CitationService
from app.services.generation.hallucination import (
    GroundednessVerificationService,
)
from app.services.generation.llm import LLMProvider, LLMProviderError
from app.services.query.normalization import QueryNormalizationService
from app.services.retrieval.bm25_search import BM25SearchService
from app.services.retrieval.dense_search import DenseSearchService
from app.services.retrieval.graph_search import GraphSearchService
from app.services.retrieval.hierarchical import HierarchicalRetrievalService
from app.services.retrieval.reranking import RRFRerankerService

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1", tags=["query"])


from app.services.retrieval.structure_search import StructureSearchService


def _image_path_to_url(image_path: str, processed_storage_path: str) -> str | None:
    """
    Safely convert an absolute image filesystem path to a web-accessible URL.
    Ensures the path resides within processed_storage_path to prevent path traversal,
    and checks that the file actually exists and has an allowed image extension.
    """
    if not image_path or not isinstance(image_path, str):
        return None

    try:
        raw_path = Path(image_path).resolve()
        base_dir = Path(processed_storage_path).resolve()

        # Check allowed image extensions
        if raw_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
            return None

        # Prevent directory traversal - path must be inside base_dir
        if not raw_path.is_relative_to(base_dir):
            return None

        # Ensure file exists on disk
        if not raw_path.is_file():
            return None

        rel_path = raw_path.relative_to(base_dir).as_posix()
        return f"/api/v1/images/{rel_path}"
    except Exception:
        return None


def _build_retrieval_agent(request: Request, postgres, cache_svc) -> RetrievalAgent:
    """Build the RetrievalAgent from app.state services."""
    embedder: EmbeddingService = request.app.state.embedder
    return RetrievalAgent(
        embedder=embedder,
        dense_svc=DenseSearchService(request.app.state.weaviate),
        bm25_svc=BM25SearchService(request.app.state.weaviate),
        graph_svc=GraphSearchService(request.app.state.neo4j, postgres),
        reranker=RRFRerankerService(),
        normalizer=QueryNormalizationService(),
        confidence_svc=ConfidenceScoringService(),
        hierarchical_svc=HierarchicalRetrievalService(postgres),
        cache_svc=cache_svc,
        weaviate_client=request.app.state.weaviate,
        structure_svc=StructureSearchService(postgres),
    )


async def _get_permitted_access_levels(
    request: Request,
    tenant_ctx: TenantContext,
) -> list[str]:
    """Evaluate the same retrieval policy used by the chat workflow."""
    opa_client = _get_opa_client(request)

    decision = await opa_client.evaluate_retrieval_policy(tenant_ctx)
    if not decision.allowed:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Access denied: {decision.denied_reason}",
        )
    return decision.permitted_access_levels


def _get_opa_client(request: Request) -> OPAClient:
    """Return the configured OPA client or fail explicitly when unavailable."""
    opa_client: OPAClient | None = getattr(request.app.state, "opa", None)
    if opa_client is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Retrieval policy service is unavailable.",
        )
    return opa_client


@router.post(
    "/chat",
    response_model=QueryResponse,
    summary="Grounded conversational RAG query",
)
async def chat_query(
    request: Request,
    body: QueryRequest,
    tenant_ctx: TenantContextDep,
    settings: SettingsDep,
    postgres: PostgresDep,
    checkpointer: CheckpointerDep,
) -> QueryResponse:
    """
    Full Enterprise RAG query execution pipeline:

    Query → Intent Detection → Retrieval Strategy Selection
    → Dense + BM25 + Graph → RRF Fusion → Optional Reranker
    → Evidence Selection → LLM → Intent-Aware Response
    """

    start_time = time.time()
    trace_id = f"tr_{uuid.uuid4().hex[:12]}"

    logger.info(
        "chat.request_received",
        trace_id=trace_id,
        query=body.query[:50],
        tenant=tenant_ctx.tenant_id,
    )

    opa_client = _get_opa_client(request)
    permitted_access_levels = await _get_permitted_access_levels(request, tenant_ctx)

    # 1. Build dependencies
    redis_client: RedisClient | None = getattr(request.app.state, "redis", None)
    cache_svc = CacheService(redis_client, postgres) if redis_client else None
    semantic_cache_svc = SemanticCacheService(redis_client) if redis_client else None
    embedder: EmbeddingService = request.app.state.embedder

    retrieval_agent = _build_retrieval_agent(request, postgres, cache_svc)

    llm_provider: LLMProvider = request.app.state.llm_provider
    citation_svc = CitationService()
    verifier = GroundednessVerificationService()

    # 2. Build LangGraph Nodes and Graph
    nodes = QueryNodes(
        retrieval_agent=retrieval_agent,
        llm_provider=llm_provider,
        citation_svc=citation_svc,
        verifier_svc=verifier,
        opa_client=opa_client,
        cache_svc=cache_svc,
        semantic_cache_svc=semantic_cache_svc,
        embedder=embedder,
    )

    # 3. Initialize workflow state with PII redaction if enabled
    query_text = body.query
    if getattr(settings, "pii_detection_enabled", True):
        from app.services.pii.interface import SimpleRegexPIIDetector
        pii_res = SimpleRegexPIIDetector().detect_and_redact(query_text)
        if pii_res.contains_pii:
            logger.info("query.pii_redacted", detected=pii_res.detected_types, trace_id=trace_id)
            query_text = pii_res.redacted_text

    initial_state = QueryWorkflowState(
        query=query_text,
        original_query=query_text,
        normalized_query="",
        refined_query="",
        tenant_context=tenant_ctx,
        top_k=body.top_k,
        document_group_ids=body.document_group_ids,
        intent="",
        intent_confidence=0.0,
        permitted_access_levels=permitted_access_levels,
        policy_authorized=True,
        cache_hit=False,
        retrieval_strategy="",
        dense_results=[],
        bm25_results=[],
        graph_results=[],
        fused_results=[],
        reranked_results=[],
        retrieved_evidence=[],
        confidence_level="LOW",
        confidence_score=0.0,
        retries=0,
        answer="",
        citations=[],
        sources=[],
        verification_status="UNSUPPORTED",
        refusal_reason=None,
        evidence_coverage="UNKNOWN",
        answerable=False,
        retrieval_trace={},
        trace_id=trace_id,
        latency_ms=0,
        error_message=None,
    )

    # 4. Execute LangGraph workflow
    try:
        graph = build_query_graph(nodes, checkpointer=checkpointer) if checkpointer else build_query_graph(nodes)
        if not checkpointer:
            logger.warning("chat.missing_postgres_checkpointer", trace_id=trace_id)

        config = {"configurable": {"thread_id": trace_id, "tenant_id": tenant_ctx.tenant_id}}
        final_state = await graph.ainvoke(initial_state, config=config)
    except LLMProviderError as err:
        logger.warning("chat.llm_unavailable", trace_id=trace_id, error=str(err))
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(err)) from err
    except Exception as err:
        import traceback
        tb = traceback.format_exc()
        logger.error("chat.unhandled_exception", trace_id=trace_id, error=str(err), traceback=tb)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Query processing failed. Reference trace ID: {trace_id}.",
        ) from err
    if final_state.get("error_message"):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=final_state["error_message"])

    latency_ms = int((time.time() - start_time) * 1000)

    # 5. Build structured multimodal response
    images_list: list[ImageEvidence] = []
    seen_image_urls: set[str] = set()
    tables_list = []
    pages_list: set[int] = set()

    for item in final_state["reranked_results"]:
        if item.page_number:
            pages_list.add(item.page_number)
        if item.chunk_type in ("IMAGE", "DIAGRAM"):
            img_path = getattr(item, "image_path", "") or (
                item.metadata.get("image_path", "") if isinstance(item.metadata, dict) else ""
            )
            url = _image_path_to_url(img_path, settings.processed_storage_path)
            if url and url not in seen_image_urls:
                seen_image_urls.add(url)
                images_list.append(
                    ImageEvidence(
                        url=url,
                        page=item.page_number or 1,
                        source=getattr(item, "file_name", None) or (
                            item.metadata.get("file_name") if isinstance(item.metadata, dict) else None
                        ),
                        caption=item.content[:300] if item.content else None,
                        chunk_id=item.chunk_id,
                    )
                )
        elif item.chunk_type == "TABLE":
            tables_list.append({
                "chunk_id": item.chunk_id,
                "content": item.content,
                "page_number": item.page_number,
            })

    response_data = QueryResponse(
        answer=final_state["answer"],
        intent=final_state.get("intent") or "GENERAL_QA",
        intent_confidence=final_state.get("intent_confidence", 0.95),
        citations=final_state["citations"],
        confidence=final_state["confidence_level"],
        confidence_score=final_state["confidence_score"],
        confidence_percentage=final_state.get("confidence_percentage"),
        quality_metrics=final_state.get("quality_metrics", {}),
        evidence=[
            EvidenceSnippet(
                chunk_id=item.chunk_id,
                content=item.content,
                page_number=item.page_number,
                score=item.score,
            )
            for item in final_state["reranked_results"]
        ],
        sources=final_state["sources"],
        images=images_list,
        tables=tables_list,
        pages=sorted(pages_list),
        retrieval_trace={
            "intent": final_state.get("intent") or "GENERAL_QA",
            "strategy": final_state.get("retrieval_strategy", ""),
            "dense_count": len(final_state.get("dense_results", [])),
            "bm25_count": len(final_state.get("bm25_results", [])),
            "graph_count": len(final_state.get("graph_results", [])),
            "fused_count": len(final_state.get("fused_results", [])),
            "final_count": len(final_state.get("reranked_results", [])),
            "structural_count": len(
                (final_state.get("retrieval_diagnostics") or {})
                .get("channels", {})
                .get("structural", [])
            ),
            "evidence_coverage": final_state.get("evidence_coverage", "COMPLETE"),
            "answerable": final_state.get("answerable", True),
            "retrieval_diagnostics": final_state.get("retrieval_diagnostics", {}),
            **(final_state.get("retrieval_trace") or {}),
            "latency_ms": latency_ms,
        },
        verification_status=final_state["verification_status"],
        trace_id=trace_id,
        retrieval_strategy=final_state["retrieval_strategy"],
        latency_ms=latency_ms,
    )

    logger.info("chat.request_complete", trace_id=trace_id, latency_ms=latency_ms)
    return response_data


@router.post(
    "/search",
    summary="Raw multi-channel retrieval search (No LLM generation)",
)
async def raw_search(
    request: Request,
    body: QueryRequest,
    tenant_ctx: TenantContextDep,
    settings: SettingsDep,
    postgres: PostgresDep,
) -> dict:
    """
    Execute multi-channel retrieval and reranking without LLM generation.
    Pipeline: Dense + BM25 + Graph → RRF Fusion → Reranker → Hierarchical Expansion → Confidence Scoring
    """
    start_time = time.time()
    trace_id = f"tr_{uuid.uuid4().hex[:12]}"

    redis_client: RedisClient | None = getattr(request.app.state, "redis", None)
    cache_svc = CacheService(redis_client, postgres) if redis_client else None

    retrieval_agent = _build_retrieval_agent(request, postgres, cache_svc)
    permitted_access_levels = await _get_permitted_access_levels(request, tenant_ctx)

    initial_qstate = QueryState(
        query=body.query,
        tenant_context=tenant_ctx,
        top_k=body.top_k,
        trace_id=trace_id,
    )

    retrieved_state = await retrieval_agent.retrieve(
        initial_qstate,
        permitted_access_levels=permitted_access_levels,
    )

    latency_ms = int((time.time() - start_time) * 1000)

    return {
        "query": body.query,
        "intent": retrieved_state.intent,
        "strategy": retrieved_state.strategy_used,
        "results": [result.model_dump() for result in retrieved_state.reranked_results],
        "confidence": retrieved_state.confidence_level,
        "confidence_score": retrieved_state.confidence_score,
        "dense_count": len(retrieved_state.dense_results),
        "bm25_count": len(retrieved_state.bm25_results),
        "graph_count": len(retrieved_state.graph_results),
        "latency_ms": latency_ms,
    }


@router.post(
    "/rag/debug",
    summary="RAG pipeline debug — safe operational information",
)
async def rag_debug(
    request: Request,
    body: QueryRequest,
    tenant_ctx: TenantContextDep,
    postgres: PostgresDep,
) -> dict:
    """
    Expose RAG pipeline trace without secrets or chain-of-thought.
    Returns: intent, strategy, retrieval counts, latency, source IDs.
    Does NOT expose: API keys, passwords, tokens, or internal reasoning.
    """
    start_time = time.time()
    trace_id = f"tr_{uuid.uuid4().hex[:12]}"

    redis_client: RedisClient | None = getattr(request.app.state, "redis", None)
    cache_svc = CacheService(redis_client, postgres) if redis_client else None

    retrieval_agent = _build_retrieval_agent(request, postgres, cache_svc)
    permitted_access_levels = await _get_permitted_access_levels(request, tenant_ctx)

    # Just run the normalizer to detect intent before full retrieval
    from app.services.query.normalization import QueryNormalizationService
    normalizer = QueryNormalizationService()
    norm = normalizer.normalize(body.query)

    initial_qstate = QueryState(
        query=body.query,
        tenant_context=tenant_ctx,
        top_k=body.top_k,
        trace_id=trace_id,
    )

    retrieved_state = await retrieval_agent.retrieve(
        initial_qstate,
        permitted_access_levels=permitted_access_levels,
    )

    latency_ms = int((time.time() - start_time) * 1000)

    # Observability: evaluate coverage and context metrics
    from app.services.generation.llm import get_context_summary
    from app.services.retrieval.coverage import EvidenceCoverageService
    coverage_svc = EvidenceCoverageService()
    cov = coverage_svc.evaluate_coverage(norm, retrieved_state.reranked_results)
    ctx_summary = get_context_summary(retrieved_state.reranked_results)

    llm_prov = getattr(request.app.state, "llm_provider", None)
    provider_name = getattr(llm_prov, "_provider_name", "groq") if llm_prov else "unknown"
    embedder = request.app.state.embedder
    embedding_dimension = retrieved_state.retrieval_diagnostics.get("embedding_dimension", 0)
    weaviate_dimension = None
    weaviate_distance_metric = None
    dimension_status = "unavailable"
    try:
        weaviate_client = getattr(request.app.state, "weaviate", None)
        if weaviate_client is not None:
            weaviate_dimension = await asyncio.to_thread(
                weaviate_client.get_collection_dimension
            )
            weaviate_distance_metric = await asyncio.to_thread(
                weaviate_client.get_collection_distance_metric
            )
            dimension_status = (
                "unknown"
                if weaviate_dimension is None or not embedding_dimension
                else (
                    "compatible"
                    if embedding_dimension == weaviate_dimension
                    else "mismatch"
                )
            )
    except Exception as err:
        logger.warning(
            "rag_debug.weaviate_dimension_check_failed",
            trace_id=trace_id,
            error_type=type(err).__name__,
        )

    return {
        "trace_id": trace_id,
        "query_normalization": {
            "normalized_query": retrieved_state.normalized_query,
            "retrieval_query": retrieved_state.retrieval_diagnostics.get("retrieval_query"),
            "typo_query": retrieved_state.retrieval_diagnostics.get("typo_query"),
            "intent": norm.intent,
        },
        "detected_intent": norm.intent,
        "extracted_entities": norm.extracted_entities,
        "selected_retrieval_strategy": retrieved_state.strategy_used,
        "embedding_provider": getattr(embedder, "provider_name", "local"),
        "embedding_model": getattr(embedder, "_model_name", "unknown"),
        "embedding_dimension": embedding_dimension,
        "configured_embedding_dimension": getattr(embedder, "EMBEDDING_DIM", None),
        "weaviate_vector_dimension": weaviate_dimension,
        "weaviate_distance_metric": weaviate_distance_metric,
        "vector_dimension_status": dimension_status,
        "weaviate_collection": "DocumentChunk",
        "llm_provider": provider_name,
        "dense_result_count": len(retrieved_state.dense_results),
        "bm25_result_count": len(retrieved_state.bm25_results),
        "graph_result_count": len(retrieved_state.graph_results),
        "structural_result_count": len(
            retrieved_state.retrieval_diagnostics.get("channels", {}).get("structural", [])
        ),
        "fused_result_count": len(retrieved_state.fused_results),
        "results_after_rrf": retrieved_state.retrieval_diagnostics.get("fused_candidates", []),
        "results_after_reranking": retrieved_state.retrieval_diagnostics.get("reranked_candidates", []),
        "reranker_status": "cross_encoder" if "rerank" in retrieved_state.strategy_used else "rrf_fusion",
        "final_evidence_count": len(retrieved_state.reranked_results),
        "context_chunks_count": ctx_summary.get("context_chunks_count", 0),
        "context_char_count": ctx_summary.get("context_char_count", 0),
        "context_truncated": ctx_summary.get("context_truncated", False),
        "answerability": {
            "answerable": cov.answerable,
            "coverage_status": cov.coverage_status,
            "reason": cov.reason,
            "entities_required": cov.entities_required,
            "entities_found": cov.entities_found,
            "relationship_supported": cov.relationship_supported,
        },
        "access_level_filters": permitted_access_levels,
        "tenant_scope": tenant_ctx.tenant_id,
        "knowledge_base_scope": tenant_ctx.knowledge_base_id,
        "verification_status": "NOT_RUN_DEBUG_ONLY",
        "source_ids": [r.chunk_id for r in retrieved_state.reranked_results],
        "page_numbers": list({r.page_number for r in retrieved_state.reranked_results if r.page_number}),
        "retrieval_diagnostics": retrieved_state.retrieval_diagnostics,
        "confidence": retrieved_state.confidence_level,
        "confidence_score": retrieved_state.confidence_score,
        "retrieval_latency_ms": latency_ms,
        "reranking_latency_ms": 0,
        "total_latency_ms": latency_ms,
    }


@router.get(
    "/trace",
    summary="Deep trace of retrieval stages",
)
async def trace_retrieval(
    request: Request,
    q: str,
    tenant_ctx: TenantContextDep,
    postgres: PostgresDep,
) -> dict:
    permitted_access_levels = await _get_permitted_access_levels(request, tenant_ctx)
    try:
        redis_client: RedisClient | None = getattr(request.app.state, "redis", None)
        cache_svc = CacheService(redis_client, postgres) if redis_client else None
        retrieval_agent = _build_retrieval_agent(request, postgres, cache_svc)

        norm = retrieval_agent._normalizer.normalize(q)
        retrieved_state = await retrieval_agent.retrieve(
            QueryState(query=q, tenant_context=tenant_ctx, top_k=10),
            permitted_access_levels=permitted_access_levels,
        )
        diagnostics = retrieved_state.retrieval_diagnostics
        channels = diagnostics.get("channels", {})
        from app.services.generation.llm import get_context_summary
        from app.services.retrieval.coverage import EvidenceCoverageService
        cov = EvidenceCoverageService().evaluate_coverage(norm, retrieved_state.reranked_results)
        ctx_summary = get_context_summary(retrieved_state.reranked_results)

        return {
            "norm": {
                "original": norm.raw_query,
                "clean": norm.clean_query,
                "retrieval": norm.retrieval_query,
                "typo": norm.typo_query,
                "intent": norm.intent,
            },
            "dense": channels.get("dense", []),
            "bm25": channels.get("bm25", []),
            "bm25_morph": channels.get("bm25_morph", []),
            "bm25_typo": channels.get("bm25_typo", []),
            "rrf": diagnostics.get("fused_candidates", []),
            "reranked": diagnostics.get("reranked_candidates", []),
            "selected_evidence": diagnostics.get("selected_evidence", []),
            "retrieval_diagnostics": diagnostics,
            "context_summary": ctx_summary,
            "coverage": {
                "answerable": cov.answerable,
                "coverage_status": cov.coverage_status,
                "reason": cov.reason,
            },
            "direct_search": None,
        }
    except Exception as e:
        logger.error("query.trace_failed", error=str(e), tenant=tenant_ctx.tenant_id)
        return {"error": "Retrieval trace failed."}


from pydantic import BaseModel, Field


class FeedbackRequest(BaseModel):
    query_id: str
    rating: int = Field(..., description="1 for helpful, -1 for unhelpful, 0 for neutral")
    comment: str | None = None


@router.post(
    "/feedback",
    summary="Record user feedback on answer quality",
)
async def submit_feedback(
    body: FeedbackRequest,
    tenant_ctx: TenantContextDep,
) -> dict:
    """Record user feedback (thumbs up / thumbs down) for answer quality tracking."""
    require_authenticated_access(tenant_ctx, "Feedback submission")
    logger.info(
        "query.feedback_recorded",
        query_id=body.query_id,
        rating=body.rating,
        comment=body.comment,
    )
    return {"status": "ok", "message": "Feedback recorded successfully"}


@router.get(
    "/evaluation",
    summary="RAGAS evaluation metrics summary",
)
async def get_evaluation_metrics() -> dict:
    """Return latest recorded RAGAS evaluation metrics if available, or clearly indicate unrecorded."""
    import json
    from pathlib import Path
    eval_path = Path("data/evaluations/latest.json")
    if eval_path.exists():
        try:
            with open(eval_path, encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.warning("evaluation.load_failed", error=str(e))
    return {
        "status": "unrecorded",
        "message": "No offline evaluation benchmark run has been persisted yet.",
        "faithfulness": None,
        "context_precision": None,
        "context_recall": None,
        "layout_extraction_accuracy": None,
    }
