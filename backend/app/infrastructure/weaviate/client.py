"""
Weaviate Cloud infrastructure client.
Manages connection, schema initialization, vector upsert, and tenant-isolated searches.
Uses weaviate-client v4 API.
"""
import json
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid5

import weaviate
import weaviate.classes as wvc
from weaviate.client import WeaviateClient as _WeaviateSDKClient

from app.config.logging import get_logger
from app.models.chunk import Chunk

logger = get_logger(__name__)

_COLLECTION_NAME = "DocumentChunk"


def _access_classification_filter(levels: list[str]) -> Any:
    """Build exact-match filters for the scalar classification property."""
    filters = [
        wvc.query.Filter.by_property("access_classification").equal(level)
        for level in levels
    ]
    combined = filters[0]
    for level_filter in filters[1:]:
        combined = combined | level_filter
    return combined


def _chunk_object_uuid(chunk_id: str) -> UUID:
    """Derive a stable Weaviate object UUID so replayed writes replace the same chunk."""
    return uuid5(NAMESPACE_URL, f"enterprise-rag:chunk:{chunk_id}")


class WeaviateClient:
    """Wrapper around the Weaviate v4 Python client for WCS clusters."""

    def __init__(self, url: str, api_key: str) -> None:
        self._url = url
        self._api_key = api_key
        self._client: _WeaviateSDKClient | None = None

    # ── Lifecycle ──────────────────────────────────────────────────────────────

    def connect(self) -> None:
        """Open a synchronous connection to Weaviate Cloud."""
        self._client = weaviate.connect_to_weaviate_cloud(
            cluster_url=self._url,
            auth_credentials=wvc.init.Auth.api_key(self._api_key),
            additional_config=wvc.init.AdditionalConfig(
                timeout=wvc.init.Timeout(init=10, query=30, insert=60),
            ),
        )
        logger.info("weaviate.connected", url=self._url)

    def is_connected(self) -> bool:
        """Return True if the client has an open connection."""
        if self._client is None:
            return False
        try:
            return self._client.is_connected()
        except Exception:
            return False

    def close(self) -> None:
        """Close the Weaviate connection."""
        if self._client:
            self._client.close()
            logger.info("weaviate.closed")

    # ── Schema ─────────────────────────────────────────────────────────────────

    def init_schema(self) -> None:
        """Create the DocumentChunk collection if it does not already exist.
        If it exists, safely add any new properties that may be missing.
        """
        client = self._require_client()
        if client.collections.exists(_COLLECTION_NAME):
            logger.info("weaviate.collection_exists", name=_COLLECTION_NAME)
            # Add any new properties to the existing collection without recreating it
            self._ensure_properties(client.collections.get(_COLLECTION_NAME))
            return

        client.collections.create(
            name=_COLLECTION_NAME,
            description="Hierarchical document chunks with BAAI/bge-small-en-v1.5 embeddings",
            vectorizer_config=wvc.config.Configure.Vectorizer.none(),  # BYO vectors
            vector_index_config=wvc.config.Configure.VectorIndex.hnsw(
                distance_metric=wvc.config.VectorDistances.COSINE,
            ),
            properties=[
                wvc.config.Property(
                    name="chunk_id",
                    data_type=wvc.config.DataType.TEXT,
                    description="Unique chunk identifier",
                ),
                wvc.config.Property(
                    name="parent_id",
                    data_type=wvc.config.DataType.TEXT,
                    description="Parent chunk ID for hierarchical retrieval",
                    skip_vectorization=True,
                ),
                wvc.config.Property(
                    name="document_id",
                    data_type=wvc.config.DataType.TEXT,
                    description="Parent document UUID",
                ),
                wvc.config.Property(
                    name="tenant_id",
                    data_type=wvc.config.DataType.TEXT,
                    description="Tenant ID for data isolation",
                ),
                wvc.config.Property(
                    name="assistant_id",
                    data_type=wvc.config.DataType.TEXT,
                    description="Assistant ID",
                ),
                wvc.config.Property(
                    name="knowledge_base_id",
                    data_type=wvc.config.DataType.TEXT,
                    description="Knowledge base ID",
                ),
                wvc.config.Property(
                    name="content",
                    data_type=wvc.config.DataType.TEXT,
                    description="Raw chunk text",
                ),
                wvc.config.Property(
                    name="context_prefix",
                    data_type=wvc.config.DataType.TEXT,
                    description="Section & Document contextual prefix",
                ),
                wvc.config.Property(
                    name="page_number",
                    data_type=wvc.config.DataType.INT,
                    description="Source page number",
                ),
                wvc.config.Property(
                    name="chunk_type",
                    data_type=wvc.config.DataType.TEXT,
                    description="TEXT | TABLE | IMAGE | DIAGRAM",
                ),
                wvc.config.Property(
                    name="industry_domain",
                    data_type=wvc.config.DataType.TEXT,
                    description="Industry domain label",
                ),
                wvc.config.Property(
                    name="access_classification",
                    data_type=wvc.config.DataType.TEXT,
                    description="PUBLIC | INTERNAL | RESTRICTED",
                ),
                wvc.config.Property(
                    name="bounding_box",
                    data_type=wvc.config.DataType.TEXT,
                    description="JSON-serialized [x0,y0,x1,y1] bbox",
                    skip_vectorization=True,
                ),
                wvc.config.Property(
                    name="hierarchy_path",
                    data_type=wvc.config.DataType.TEXT,
                    description="Dot-separated hierarchy path",
                    skip_vectorization=True,
                ),
                wvc.config.Property(
                    name="section",
                    data_type=wvc.config.DataType.TEXT,
                    description="Human-readable section label",
                ),
                wvc.config.Property(
                    name="section_number",
                    data_type=wvc.config.DataType.INT,
                    description="Parsed section number (e.g. 3 for SECTION 3)",
                    skip_vectorization=True,
                ),
                wvc.config.Property(
                    name="section_title",
                    data_type=wvc.config.DataType.TEXT,
                    description="Canonical section title e.g. HYDRAULIC SYSTEM",
                ),
                wvc.config.Property(
                    name="file_name",
                    data_type=wvc.config.DataType.TEXT,
                    description="Original uploaded filename",
                    skip_vectorization=True,
                ),
                wvc.config.Property(
                    name="image_path",
                    data_type=wvc.config.DataType.TEXT,
                    description="Absolute filesystem path to extracted figure image",
                    skip_vectorization=True,
                ),
                wvc.config.Property(
                    name="document_group_id",
                    data_type=wvc.config.DataType.TEXT,
                    description="Document group UUID for group-based retrieval",
                    skip_vectorization=True,
                ),
            ],
        )
        logger.info("weaviate.collection_created", name=_COLLECTION_NAME)


    def _ensure_properties(self, collection: Any) -> None:
        """Add missing properties to an existing collection without recreating it."""
        try:
            existing = {p.name for p in collection.config.get().properties}
        except Exception:
            existing = set()

        additions = [
            ("section",              wvc.config.DataType.TEXT, "Human-readable section label",     False),
            ("section_title",        wvc.config.DataType.TEXT, "Canonical section title",           False),
            ("file_name",            wvc.config.DataType.TEXT, "Original uploaded filename",        True),
            ("section_number",       wvc.config.DataType.INT,  "Parsed section number",             True),
            ("image_path",           wvc.config.DataType.TEXT, "Filesystem path to figure image",  True),
            ("document_group_id",    wvc.config.DataType.TEXT, "Document group UUID for group-based retrieval", True),
        ]
        for name, dtype, desc, skip_vec in additions:
            if name not in existing:
                try:
                    collection.config.add_property(
                        wvc.config.Property(
                            name=name,
                            data_type=dtype,
                            description=desc,
                            skip_vectorization=skip_vec,
                        )
                    )
                    logger.info("weaviate.property_added", name=name)
                except Exception as e:
                    logger.warning("weaviate.property_add_failed", name=name, error=str(e))

    def get_collection_dimension(self) -> int | None:
        """Fetch one object with its vector to determine the actual vector dimension."""
        client = self._require_client()
        if not client.collections.exists(_COLLECTION_NAME):
            return None
        collection = client.collections.get(_COLLECTION_NAME)
        # Fetch 1 object with its vector
        response = collection.query.fetch_objects(limit=1, include_vector=True)
        if response.objects and response.objects[0].vector:
            # Handle potential multiple vector keys depending on Weaviate setup, but usually it's default
            vec = response.objects[0].vector
            if isinstance(vec, dict):
                # Weaviate v4 returns a dict of named vectors if named vectors are used, or 'default'
                for v in vec.values():
                    return len(v)
            elif isinstance(vec, list):
                return len(vec)
        return None

    def get_collection_distance_metric(self) -> str | None:
        """Return the configured vector distance metric without reading document content."""
        client = self._require_client()
        if not client.collections.exists(_COLLECTION_NAME):
            return None
        collection = client.collections.get(_COLLECTION_NAME)
        config = collection.config.get()
        vector_config = config.vector_index_config
        distance_metric = getattr(vector_config, "distance_metric", None)
        if distance_metric is None:
            return None
        return str(getattr(distance_metric, "value", distance_metric))

    def get_object_count(self) -> int:
        """Return total object count in the collection."""
        client = self._require_client()
        if not client.collections.exists(_COLLECTION_NAME):
            return 0

        collection = client.collections.get(_COLLECTION_NAME)
        agg = collection.aggregate.over_all(total_count=True)
        return agg.total_count

    def recreate_collection(self) -> None:
        """DANGER: Drops and recreates the collection."""
        client = self._require_client()
        if client.collections.exists(_COLLECTION_NAME):
            client.collections.delete(_COLLECTION_NAME)
            logger.warning("weaviate.collection_deleted", name=_COLLECTION_NAME)
        self.init_schema()

    # ── Write operations ───────────────────────────────────────────────────────

    def upsert_chunks(
        self,
        chunks: list[Chunk],
        vectors: list[list[float]],
    ) -> None:
        """Batch-upsert chunks with pre-computed BGE (BAAI/bge-small-en-v1.5) vectors."""
        if len(chunks) != len(vectors):
            raise ValueError(
                f"Chunk/vector count mismatch: {len(chunks)} chunks vs {len(vectors)} vectors"
            )

        client = self._require_client()
        collection = client.collections.get(_COLLECTION_NAME)

        with collection.batch.dynamic() as batch:
            for chunk, vector in zip(chunks, vectors):
                properties: dict[str, Any] = {
                    "chunk_id": chunk.chunk_id,
                    "parent_id": chunk.parent_id or "",
                    "document_id": str(chunk.document_id),
                    "tenant_id": chunk.tenant_id,
                    "assistant_id": chunk.assistant_id,
                    "knowledge_base_id": chunk.knowledge_base_id,
                    "content": chunk.content,
                    "context_prefix": chunk.context_prefix or "",
                    "page_number": chunk.page_number,
                    "chunk_type": chunk.chunk_type.value,
                    "industry_domain": chunk.industry_domain,
                    "access_classification": chunk.access_classification,
                    "bounding_box": json.dumps(chunk.bounding_box) if chunk.bounding_box else "[]",
                    "hierarchy_path": chunk.hierarchy_path,
                    "section": chunk.section or "",
                    "section_number": chunk.section_number,
                    "section_title": chunk.section_title or "",
                    "file_name": chunk.file_name or "",
                    "image_path": chunk.image_path or "",
                    "document_group_id": chunk.document_group_id or "",
                }
                batch.add_object(
                    properties=properties,
                    vector=vector,
                    uuid=_chunk_object_uuid(chunk.chunk_id),
                )

        logger.info("weaviate.chunks_upserted", count=len(chunks))

    def delete_by_document(self, document_id: str, tenant_id: str = "default") -> None:
        """Delete all chunks belonging to a document under tenant isolation."""
        client = self._require_client()
        if not client.collections.exists(_COLLECTION_NAME):
            return
        collection = client.collections.get(_COLLECTION_NAME)
        flt = wvc.query.Filter.by_property("document_id").equal(str(document_id))
        if tenant_id and tenant_id not in ("all", "*"):
            flt = flt & wvc.query.Filter.by_property("tenant_id").equal(tenant_id)
        collection.data.delete_many(where=flt)
        logger.info("weaviate.chunks_deleted", document_id=document_id, tenant_id=tenant_id)

    def update_document_access_classification(
        self,
        document_id: str,
        tenant_id: str,
        knowledge_base_id: str,
        access_classification: str,
        expected_chunk_count: int,
    ) -> dict[str, str]:
        """Update a document's indexed chunks and return their prior classifications."""
        client = self._require_client()
        collection = client.collections.get(_COLLECTION_NAME)
        filters = (
            wvc.query.Filter.by_property("document_id").equal(str(document_id))
            & wvc.query.Filter.by_property("tenant_id").equal(tenant_id)
            & wvc.query.Filter.by_property("knowledge_base_id").equal(knowledge_base_id)
        )

        objects = []
        after = None
        while True:
            page = collection.query.fetch_objects(
                filters=filters,
                limit=1000,
                after=after,
                return_properties=["access_classification"],
            )
            if not page.objects:
                break
            objects.extend(page.objects)
            after = page.objects[-1].uuid

        if len(objects) != expected_chunk_count:
            raise RuntimeError(
                "PostgreSQL and Weaviate chunk counts differ; classification update was not applied."
            )
        previous = {
            str(obj.uuid): str(obj.properties.get("access_classification") or "")
            for obj in objects
        }

        updated_ids: list[str] = []
        try:
            for object_id in previous:
                collection.data.update(
                    uuid=UUID(object_id),
                    properties={"access_classification": access_classification},
                )
                updated_ids.append(object_id)
        except Exception as update_error:
            try:
                for object_id in updated_ids:
                    collection.data.update(
                        uuid=UUID(object_id),
                        properties={"access_classification": previous[object_id]},
                    )
            except Exception as rollback_error:
                logger.critical(
                    "weaviate.classification_rollback_failed",
                    document_id=document_id,
                    error=str(rollback_error),
                )
                raise RuntimeError(
                    "Weaviate classification update failed and rollback was incomplete."
                ) from update_error
            raise

        return previous

    def restore_document_access_classifications(
        self,
        previous_classifications: dict[str, str],
    ) -> None:
        """Restore classifications captured by update_document_access_classification."""
        client = self._require_client()
        collection = client.collections.get(_COLLECTION_NAME)
        for object_id, classification in previous_classifications.items():
            collection.data.update(
                uuid=UUID(object_id),
                properties={"access_classification": classification},
            )

    # ── Retrieval Operations ───────────────────────────────────────────────────

    def vector_search(
        self,
        query_vector: list[float],
        top_k: int = 10,
        tenant_id: str = "default",
        knowledge_base_id: str = "default",
        permitted_access_levels: list[str] | None = None,
        document_group_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Dense vector search filtered by tenant, knowledge_base, access levels, and document groups."""
        client = self._require_client()
        collection = client.collections.get(_COLLECTION_NAME)

        levels = (
            permitted_access_levels
            if permitted_access_levels is not None
            else ["PUBLIC", "INTERNAL"]
        )
        if not levels:
            return []

        filters = (
            wvc.query.Filter.by_property("tenant_id").equal(tenant_id)
            & wvc.query.Filter.by_property("knowledge_base_id").equal(knowledge_base_id)
            & _access_classification_filter(levels)
        )

        if document_group_ids:
            # Filter by document_group_id - Weaviate stores as comma-separated string
            group_filters = [
                wvc.query.Filter.by_property("document_group_id").like(f"*{gid}*")
                for gid in document_group_ids
            ]
            combined_group_filter = group_filters[0]
            for gf in group_filters[1:]:
                combined_group_filter = combined_group_filter | gf
            filters = filters & combined_group_filter

        response = collection.query.near_vector(
            near_vector=query_vector,
            limit=top_k,
            filters=filters,
            return_metadata=wvc.query.MetadataQuery(distance=True, score=True),
        )

        results: list[dict[str, Any]] = []
        for obj in response.objects:
            props = dict(obj.properties)
            dist = obj.metadata.distance if obj.metadata else 1.0
            props["score"] = 1.0 - (dist if dist is not None else 1.0)
            results.append(props)

        logger.info("weaviate.vector_search_complete", hits=len(results), tenant=tenant_id)
        return results

    def bm25_search(
        self,
        query_text: str,
        top_k: int = 10,
        tenant_id: str = "default",
        knowledge_base_id: str = "default",
        permitted_access_levels: list[str] | None = None,
        document_group_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """BM25 sparse keyword search filtered by tenant, access levels, and document groups."""
        client = self._require_client()
        collection = client.collections.get(_COLLECTION_NAME)

        levels = (
            permitted_access_levels
            if permitted_access_levels is not None
            else ["PUBLIC", "INTERNAL"]
        )
        if not levels:
            return []

        filters = (
            wvc.query.Filter.by_property("tenant_id").equal(tenant_id)
            & wvc.query.Filter.by_property("knowledge_base_id").equal(knowledge_base_id)
            & _access_classification_filter(levels)
        )

        if document_group_ids:
            group_filters = [
                wvc.query.Filter.by_property("document_group_id").like(f"*{gid}*")
                for gid in document_group_ids
            ]
            combined_group_filter = group_filters[0]
            for gf in group_filters[1:]:
                combined_group_filter = combined_group_filter | gf
            filters = filters & combined_group_filter

        response = collection.query.bm25(
            query=query_text,
            limit=top_k,
            filters=filters,
            return_metadata=wvc.query.MetadataQuery(score=True),
        )

        results: list[dict[str, Any]] = []
        for obj in response.objects:
            props = dict(obj.properties)
            props["score"] = obj.metadata.score if obj.metadata else 0.0
            results.append(props)

        logger.info("weaviate.bm25_search_complete", hits=len(results), tenant=tenant_id)
        return results

    def get_chunks_by_ids(
        self,
        chunk_ids: list[str],
        tenant_id: str = "default",
    ) -> list[dict[str, Any]]:
        """Fetch chunks by their chunk_id."""
        if not chunk_ids:
            return []

        client = self._require_client()
        collection = client.collections.get(_COLLECTION_NAME)

        # Weaviate v4 Filter using contains_any for list of IDs
        filters = (
            wvc.query.Filter.by_property("tenant_id").equal(tenant_id)
            & wvc.query.Filter.by_property("chunk_id").contains_any(chunk_ids)
        )

        response = collection.query.fetch_objects(
            filters=filters,
            limit=len(chunk_ids),
        )

        results: list[dict[str, Any]] = []
        for obj in response.objects:
            results.append(dict(obj.properties))

        return results

    # ── Private helpers ────────────────────────────────────────────────────────

    def _require_client(self) -> _WeaviateSDKClient:
        if self._client is None:
            raise RuntimeError("WeaviateClient.connect() must be called first")
        return self._client
