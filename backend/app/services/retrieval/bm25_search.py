"""
BM25 Keyword Search Service backed by Weaviate BM25 inverted index.
"""

from app.config.logging import get_logger
from app.infrastructure.weaviate.client import WeaviateClient
from app.models.retrieval import SearchResult

logger = get_logger(__name__)


class BM25SearchService:
    """
    Stateless service for sparse BM25 keyword search in Weaviate.
    """

    def __init__(self, weaviate: WeaviateClient) -> None:
        self._weaviate = weaviate

    async def search(
        self,
        query_text: str,
        top_k: int = 15,
        tenant_id: str = "default",
        knowledge_base_id: str = "default",
        permitted_access_levels: list[str] | None = None,
        document_group_ids: list[str] | None = None,
    ) -> list[SearchResult]:
        """
        Execute BM25 keyword search.
        """
        if not query_text.strip():
            return []
        if permitted_access_levels == []:
            return []

        raw_results = self._weaviate.bm25_search(
            query_text=query_text,
            top_k=top_k,
            tenant_id=tenant_id,
            knowledge_base_id=knowledge_base_id,
            permitted_access_levels=(
                permitted_access_levels
                if permitted_access_levels is not None
                else ["PUBLIC", "INTERNAL"]
            ),
            document_group_ids=document_group_ids,
        )

        results: list[SearchResult] = []
        for r in raw_results:
            results.append(
                SearchResult(
                    chunk_id=r.get("chunk_id", ""),
                    score=float(r.get("score", 0.0)),
                    content=r.get("content", ""),
                    page_number=int(r.get("page_number", 0)),
                    printed_page_number=r.get("printed_page_number") or r.get("manual_page_number") or None,
                    document_id=r.get("document_id", ""),
                    chunk_type=r.get("chunk_type", "TEXT"),
                    parent_id=r.get("parent_id") or None,
                    section=r.get("section") or None,
                    section_number=r.get("section_number"),
                    section_title=r.get("section_title") or None,
                    file_name=r.get("file_name") or None,
                    context_prefix=r.get("context_prefix"),
                    image_path=r.get("image_path") or "",
                    metadata=r,
                )
            )

        logger.info("bm25_search.complete", hits=len(results), tenant=tenant_id)
        return results
