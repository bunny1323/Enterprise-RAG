"""
PostgreSQL infrastructure client using asyncpg.
Manages connection pool, schema initialization, and typed query helpers.
"""
import json
from typing import Any
from uuid import UUID

import asyncpg
from asyncpg import Pool, Record

from app.config.logging import get_logger

logger = get_logger(__name__)

# ── DDL ────────────────────────────────────────────────────────────────────────
_BASE_TABLES_SQL = """
CREATE TABLE IF NOT EXISTS documents (
    id                    UUID        PRIMARY KEY DEFAULT gen_random_uuid(),
    sha256                TEXT, 
    file_name             TEXT        NOT NULL,
    storage_path          TEXT        NOT NULL,
    industry              TEXT        NOT NULL DEFAULT 'manufacturing',
    tenant_id             TEXT        NOT NULL DEFAULT 'default',
    assistant_id          TEXT        NOT NULL DEFAULT 'default',
    knowledge_base_id     TEXT        NOT NULL DEFAULT 'default',
    content_hash          TEXT,
    version               INTEGER     DEFAULT 1,
    canonical_document_id UUID        REFERENCES documents(id) ON DELETE SET NULL,
    supersedes            UUID        REFERENCES documents(id) ON DELETE SET NULL,
    parser_version        TEXT,
    embedding_model       TEXT,
    embedding_model_version TEXT,
    page_count            INTEGER,
    status                TEXT        NOT NULL DEFAULT 'PENDING',
    progress_percent      INTEGER     DEFAULT 0,
    metadata              JSONB       DEFAULT '{}',
    created_at            TIMESTAMPTZ DEFAULT NOW(),
    completed_at          TIMESTAMPTZ,
    error_message         TEXT
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id              TEXT        PRIMARY KEY,
    parent_id             TEXT,
    document_id           UUID        REFERENCES documents(id) ON DELETE CASCADE,
    tenant_id             TEXT        NOT NULL DEFAULT 'default',
    assistant_id          TEXT        NOT NULL DEFAULT 'default',
    knowledge_base_id     TEXT        NOT NULL DEFAULT 'default',
    content               TEXT        NOT NULL,
    content_hash          TEXT,
    section               TEXT,
    subsection            TEXT,
    context_prefix        TEXT,
    embedding_representation TEXT     DEFAULT 'text',
    page_number           INTEGER,
    bounding_box          JSONB,
    chunk_type            TEXT,
    access_classification TEXT        DEFAULT 'INTERNAL',
    industry_domain       TEXT        DEFAULT 'manufacturing',
    hierarchy_path        TEXT,
    metadata              JSONB       DEFAULT '{}',
    created_at            TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS ingestion_jobs (
    job_id                UUID        PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id           UUID        REFERENCES documents(id) ON DELETE CASCADE,
    tenant_id             TEXT        NOT NULL DEFAULT 'default',
    assistant_id          TEXT        NOT NULL DEFAULT 'default',
    knowledge_base_id     TEXT        NOT NULL DEFAULT 'default',
    status                TEXT        NOT NULL DEFAULT 'RECEIVED',
    current_stage         TEXT,
    progress_percent      INTEGER     DEFAULT 0,
    retry_count           INTEGER     DEFAULT 0,
    attempt_count         INTEGER     NOT NULL DEFAULT 0,
    max_attempts          INTEGER     NOT NULL DEFAULT 3,
    worker_id             TEXT,
    lease_expires_at       TIMESTAMPTZ,
    heartbeat_at           TIMESTAMPTZ,
    last_successful_stage TEXT,
    stage_checkpoints     JSONB       DEFAULT '{}',
    error_message         TEXT,
    created_at            TIMESTAMPTZ DEFAULT NOW(),
    started_at            TIMESTAMPTZ,
    completed_at          TIMESTAMPTZ,
    timeout_at            TIMESTAMPTZ,
    cancelled_at          TIMESTAMPTZ,
    metadata              JSONB       DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS pipeline_checkpoints (
    job_id                UUID        PRIMARY KEY REFERENCES ingestion_jobs(job_id) ON DELETE CASCADE,
    last_successful_stage TEXT,
    stage_data            JSONB       DEFAULT '{}',
    retry_count           INTEGER     DEFAULT 0,
    updated_at            TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS indexing_state (
    document_id           UUID        PRIMARY KEY REFERENCES documents(id) ON DELETE CASCADE,
    weaviate_status       TEXT        DEFAULT 'PENDING',
    neo4j_status          TEXT        DEFAULT 'PENDING',
    postgres_chunks_status TEXT       DEFAULT 'PENDING',
    weaviate_chunk_count  INTEGER     DEFAULT 0,
    neo4j_node_count      INTEGER     DEFAULT 0,
    last_error            TEXT,
    updated_at            TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS embedding_cache (
    cache_key             TEXT        PRIMARY KEY,
    content_hash          TEXT        NOT NULL,
    embedding_model       TEXT        NOT NULL,
    embedding_model_version TEXT      NOT NULL,
    vector                JSONB       NOT NULL,
    created_at            TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS document_structure (
    id                    SERIAL      PRIMARY KEY,
    document_id           UUID        REFERENCES documents(id) ON DELETE CASCADE,
    tenant_id             TEXT        NOT NULL DEFAULT 'default',
    knowledge_base_id     TEXT        NOT NULL DEFAULT 'default',
    structure_type        TEXT        NOT NULL,  -- 'section' | 'page_format' | 'figure_ref' | 'table_ref'
    number                INTEGER,               -- section number (1-9 etc.)
    title                 TEXT,                  -- e.g. 'HYDRAULIC SYSTEM'
    raw_text              TEXT,                  -- verbatim source text
    page_number           INTEGER,
    metadata              JSONB       DEFAULT '{}',
    created_at            TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS knowledge_base_versions (
    knowledge_base_id     TEXT        NOT NULL,
    tenant_id             TEXT        NOT NULL,
    version               INTEGER     NOT NULL DEFAULT 1,
    document_count        INTEGER     DEFAULT 0,
    chunk_count           INTEGER     DEFAULT 0,
    updated_at            TIMESTAMPTZ DEFAULT NOW(),
    PRIMARY KEY (knowledge_base_id, tenant_id)
);

CREATE TABLE IF NOT EXISTS document_groups (
    id                    UUID        PRIMARY KEY DEFAULT gen_random_uuid(),
    name                  TEXT        NOT NULL,
    description           TEXT,
    industry              TEXT,
    tenant_id             TEXT        NOT NULL DEFAULT 'default',
    knowledge_base_id     TEXT        NOT NULL DEFAULT 'default',
    created_at            TIMESTAMPTZ DEFAULT NOW(),
    updated_at            TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS document_group_memberships (
    group_id              UUID        REFERENCES document_groups(id) ON DELETE CASCADE,
    document_id           UUID        REFERENCES documents(id) ON DELETE CASCADE,
    tenant_id             TEXT        NOT NULL DEFAULT 'default',
    knowledge_base_id     TEXT        NOT NULL DEFAULT 'default',
    assigned_at           TIMESTAMPTZ DEFAULT NOW(),
    PRIMARY KEY (group_id, document_id)
);
"""

_INDEXES_SQL = """
CREATE INDEX IF NOT EXISTS idx_docs_sha256 ON documents(sha256);
CREATE INDEX IF NOT EXISTS idx_docs_status  ON documents(status);
CREATE INDEX IF NOT EXISTS idx_docs_tenant  ON documents(tenant_id, knowledge_base_id);
CREATE INDEX IF NOT EXISTS idx_docs_content_hash ON documents(content_hash);

CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id);
CREATE INDEX IF NOT EXISTS idx_chunks_type     ON chunks(chunk_type);
CREATE INDEX IF NOT EXISTS idx_chunks_tenant   ON chunks(tenant_id, knowledge_base_id);
CREATE INDEX IF NOT EXISTS idx_chunks_content_hash ON chunks(content_hash);
CREATE INDEX IF NOT EXISTS idx_chunks_section_number ON chunks(section_number);

CREATE INDEX IF NOT EXISTS idx_jobs_document ON ingestion_jobs(document_id);
CREATE INDEX IF NOT EXISTS idx_jobs_tenant   ON ingestion_jobs(tenant_id, knowledge_base_id);
CREATE INDEX IF NOT EXISTS idx_jobs_status   ON ingestion_jobs(status);

CREATE INDEX IF NOT EXISTS idx_embed_cache_hash ON embedding_cache(content_hash, embedding_model);

CREATE INDEX IF NOT EXISTS idx_doc_struct_doc ON document_structure(document_id);
CREATE INDEX IF NOT EXISTS idx_doc_struct_type ON document_structure(structure_type);
CREATE INDEX IF NOT EXISTS idx_doc_struct_tenant ON document_structure(tenant_id, knowledge_base_id);
CREATE UNIQUE INDEX IF NOT EXISTS idx_doc_struct_unique ON document_structure(document_id, structure_type, number, title);

CREATE INDEX IF NOT EXISTS idx_doc_groups_tenant ON document_groups(tenant_id, knowledge_base_id);
CREATE INDEX IF NOT EXISTS idx_doc_group_memberships_group ON document_group_memberships(group_id);
CREATE INDEX IF NOT EXISTS idx_doc_group_memberships_document ON document_group_memberships(document_id);
CREATE INDEX IF NOT EXISTS idx_doc_group_memberships_tenant ON document_group_memberships(tenant_id, knowledge_base_id);
"""

class PostgresClient:
    """Async PostgreSQL client backed by an asyncpg connection pool."""

    def __init__(self, database_url: str) -> None:
        # asyncpg requires postgresql:// not postgres://
        self._url = database_url.replace("postgres://", "postgresql://", 1)
        self._pool: Pool | None = None

    # ── Lifecycle ──────────────────────────────────────────────────────────────

    async def init_pool(self, min_size: int = 2, max_size: int = 10) -> None:
        """Create the connection pool. Call once at application startup."""
        self._pool = await asyncpg.create_pool(
            self._url,
            min_size=min_size,
            max_size=max_size,
            command_timeout=30,
            # Use custom codec so JSONB columns return dicts, not strings
            init=self._init_connection,
        )
        logger.info("postgres.pool_created", min=min_size, max=max_size)

    @staticmethod
    async def _init_connection(conn: asyncpg.Connection) -> None:
        """Register JSON/JSONB codecs on each new connection."""
        await conn.set_type_codec(
            "jsonb",
            encoder=json.dumps,
            decoder=json.loads,
            schema="pg_catalog",
        )
        await conn.set_type_codec(
            "json",
            encoder=json.dumps,
            decoder=json.loads,
            schema="pg_catalog",
        )

    async def init_schema(self) -> None:
        """Create tables and indexes safely, supporting older existing schemas.
        
        The execution order is critical:
        1. Initialize base tables.
        2. Apply column migrations (adding missing columns to old tables).
        3. Create indexes that may depend on the newly added columns.
        """
        await self._initialize_base_schema()
        await self._apply_column_migrations()
        await self._apply_ingestion_queue_migrations()
        await self._apply_indexes_and_constraints()
        logger.info("postgres.schema_initialized")

    async def _apply_ingestion_queue_migrations(self) -> None:
        """Apply required lease columns and index; queue coordination fails closed."""
        for statement in (
            "ALTER TABLE ingestion_jobs ADD COLUMN IF NOT EXISTS attempt_count INTEGER NOT NULL DEFAULT 0",
            "ALTER TABLE ingestion_jobs ADD COLUMN IF NOT EXISTS max_attempts INTEGER NOT NULL DEFAULT 3",
            "ALTER TABLE ingestion_jobs ADD COLUMN IF NOT EXISTS worker_id TEXT",
            "ALTER TABLE ingestion_jobs ADD COLUMN IF NOT EXISTS lease_expires_at TIMESTAMPTZ",
            "ALTER TABLE ingestion_jobs ADD COLUMN IF NOT EXISTS heartbeat_at TIMESTAMPTZ",
            """
            CREATE INDEX IF NOT EXISTS idx_jobs_claimable
            ON ingestion_jobs (created_at, lease_expires_at)
            WHERE status NOT IN ('COMPLETED', 'DUPLICATE', 'CANCELLED', 'QUARANTINED')
            """,
        ):
            await self.execute(statement)

    async def register_ingestion(
        self,
        *,
        sha256: str,
        file_name: str,
        storage_path: str,
        industry: str,
        tenant_id: str,
        assistant_id: str,
        knowledge_base_id: str,
        max_attempts: int = 3,
    ) -> dict[str, UUID]:
        """Create a document and its required ingestion job atomically."""
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                doc_row = await conn.fetchrow(
                    """
                    INSERT INTO documents (
                        sha256, file_name, storage_path, industry,
                        tenant_id, assistant_id, knowledge_base_id, status
                    )
                    VALUES ($1, $2, $3, $4, $5, $6, $7, 'PENDING')
                    RETURNING id
                    """,
                    sha256,
                    file_name,
                    storage_path,
                    industry,
                    tenant_id,
                    assistant_id,
                    knowledge_base_id,
                )
                document_id = doc_row["id"]
                job_row = await conn.fetchrow(
                    """
                    INSERT INTO ingestion_jobs (
                        document_id, tenant_id, assistant_id, knowledge_base_id,
                        status, max_attempts
                    )
                    VALUES ($1, $2, $3, $4, 'RECEIVED', $5)
                    RETURNING job_id
                    """,
                    document_id,
                    tenant_id,
                    assistant_id,
                    knowledge_base_id,
                    max_attempts,
                )
                return {"document_id": document_id, "job_id": job_row["job_id"]}

    async def claim_ingestion_job(
        self,
        worker_id: str,
        lease_seconds: int,
    ) -> dict[str, Any] | None:
        """Atomically claim one available or lease-expired job using SKIP LOCKED."""
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute(
                    """
                    WITH exhausted AS (
                        UPDATE ingestion_jobs
                        SET status = 'FAILED',
                            error_message = COALESCE(
                                error_message,
                                'Worker lease expired after maximum attempts'
                            ),
                            completed_at = NOW(),
                            worker_id = NULL,
                            lease_expires_at = NULL,
                            heartbeat_at = NULL
                        WHERE attempt_count >= max_attempts
                          AND (
                              lease_expires_at <= NOW()
                              OR (
                                  lease_expires_at IS NULL
                                  AND status IN (
                                      'PROCESSING', 'VALIDATING', 'CHECKING_DUPLICATE',
                                      'PARSING', 'OCR', 'VISION', 'CHUNKING',
                                      'METADATA', 'EMBEDDING', 'INDEXING', 'PARTIAL'
                                  )
                              )
                          )
                          AND status NOT IN (
                              'COMPLETED', 'DUPLICATE', 'CANCELLED', 'QUARANTINED'
                          )
                        RETURNING document_id, error_message
                    )
                    UPDATE documents AS document
                    SET status = 'FAILED',
                        error_message = exhausted.error_message,
                        completed_at = NOW()
                    FROM exhausted
                    WHERE document.id = exhausted.document_id
                    """
                )
                return await conn.fetchrow(
                    """
                    WITH candidate AS (
                        SELECT job_id
                        FROM ingestion_jobs
                        WHERE attempt_count < max_attempts
                          AND (
                              status IN ('RECEIVED', 'RETRY_WAIT')
                              OR (
                                  status NOT IN (
                                      'COMPLETED', 'DUPLICATE',
                                      'CANCELLED', 'QUARANTINED'
                                  )
                                  AND (
                                      lease_expires_at <= NOW()
                                      OR (
                                          lease_expires_at IS NULL
                                          AND status IN (
                                              'PROCESSING', 'VALIDATING', 'CHECKING_DUPLICATE',
                                              'PARSING', 'OCR', 'VISION', 'CHUNKING',
                                              'METADATA', 'EMBEDDING', 'INDEXING', 'PARTIAL'
                                          )
                                      )
                                  )
                              )
                          )
                        ORDER BY created_at
                        FOR UPDATE SKIP LOCKED
                        LIMIT 1
                    ),
                    claimed AS (
                        UPDATE ingestion_jobs AS job
                        SET status = 'PROCESSING',
                            worker_id = $1,
                            attempt_count = attempt_count + 1,
                            heartbeat_at = NOW(),
                            lease_expires_at = NOW() + ($2 * INTERVAL '1 second'),
                            started_at = COALESCE(started_at, NOW()),
                            completed_at = NULL,
                            error_message = NULL
                        FROM candidate
                        WHERE job.job_id = candidate.job_id
                        RETURNING job.*
                    )
                    SELECT claimed.*, document.file_name, document.storage_path,
                           document.industry, document.status AS document_status
                    FROM claimed
                    JOIN documents AS document ON document.id = claimed.document_id
                    """,
                    worker_id,
                    lease_seconds,
                )

    async def renew_ingestion_lease(
        self,
        job_id: UUID,
        worker_id: str,
        lease_seconds: int,
    ) -> bool:
        """Extend a worker's lease only while it still owns the job."""
        updated = await self.fetchrow(
            """
            UPDATE ingestion_jobs
            SET heartbeat_at = NOW(),
                lease_expires_at = NOW() + ($3 * INTERVAL '1 second')
            WHERE job_id = $1 AND worker_id = $2
              AND status NOT IN ('COMPLETED', 'DUPLICATE', 'FAILED', 'CANCELLED', 'QUARANTINED')
            RETURNING job_id
            """,
            job_id,
            worker_id,
            lease_seconds,
        )
        return updated is not None

    async def release_ingestion_claim(self, job_id: UUID, worker_id: str) -> None:
        """Release a completed/cancelled claim without changing its final status."""
        await self.execute(
            """
            UPDATE ingestion_jobs
            SET worker_id = NULL, lease_expires_at = NULL, heartbeat_at = NULL
            WHERE job_id = $1 AND worker_id = $2
            """,
            job_id,
            worker_id,
        )

    async def record_ingestion_failure(
        self,
        job_id: UUID,
        document_id: UUID,
        worker_id: str,
        error_message: str,
        force_fail: bool = False,
    ) -> bool:
        """Persist a bounded retry transition or a final failure atomically."""
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                row = await conn.fetchrow(
                    """
                    UPDATE ingestion_jobs
                    SET status = CASE
                            WHEN attempt_count < max_attempts AND NOT $5 THEN 'RETRY_WAIT'
                            ELSE 'FAILED'
                        END,
                        error_message = $4,
                        completed_at = CASE
                            WHEN attempt_count < max_attempts AND NOT $5 THEN NULL
                            ELSE NOW()
                        END,
                        current_stage = CASE
                            WHEN attempt_count < max_attempts AND NOT $5 THEN NULL
                            ELSE current_stage
                        END,
                        progress_percent = CASE
                            WHEN attempt_count < max_attempts AND NOT $5 THEN 0
                            ELSE progress_percent
                        END,
                        worker_id = NULL,
                        lease_expires_at = NULL,
                        heartbeat_at = NULL,
                        retry_count = retry_count + 1
                    WHERE job_id = $1 AND document_id = $2 AND worker_id = $3
                    RETURNING status
                    """,
                    job_id,
                    document_id,
                    worker_id,
                    error_message[:2000],
                    force_fail,
                )
                if row is None:
                    return False

                retrying = row["status"] == "RETRY_WAIT"
                await conn.execute(
                    """
                    UPDATE documents
                    SET status = $2,
                        error_message = $3,
                        progress_percent = CASE WHEN $2 = 'PENDING' THEN 0 ELSE progress_percent END,
                        completed_at = CASE WHEN $2 = 'FAILED' THEN NOW() ELSE NULL END
                    WHERE id = $1
                    """,
                    document_id,
                    "PENDING" if retrying else "FAILED",
                    error_message[:2000],
                )
                return retrying

    async def _initialize_base_schema(self) -> None:
        """Create tables if they do not exist."""
        await self.execute(_BASE_TABLES_SQL)

    async def _apply_indexes_and_constraints(self) -> None:
        """Create indexes and constraints, which may depend on migrated columns."""
        await self.execute(_INDEXES_SQL)

    async def _apply_column_migrations(self) -> None:
        """
        Idempotent column migrations using ALTER TABLE ... ADD COLUMN IF NOT EXISTS.

        Runs after CREATE TABLE IF NOT EXISTS so existing tables from earlier
        schema versions get all new columns without data loss.
        
        Handles duplicate (tenant_id, sha256) rows gracefully without altering data:
        - Logs any duplicates for operational awareness
        - Defers the unique constraint if duplicates exist
        - Enforces the constraint for new documents via runtime checks
        """
        migrations = [
            # ── documents table ───────────────────────────────────────────────
            "ALTER TABLE documents ALTER COLUMN sha256 DROP NOT NULL",
            "ALTER TABLE documents DROP CONSTRAINT IF EXISTS documents_sha256_key",
            "ALTER TABLE documents ADD COLUMN IF NOT EXISTS tenant_id TEXT NOT NULL DEFAULT 'default'",
            "ALTER TABLE documents ADD COLUMN IF NOT EXISTS assistant_id TEXT NOT NULL DEFAULT 'default'",
            "ALTER TABLE documents ADD COLUMN IF NOT EXISTS knowledge_base_id TEXT NOT NULL DEFAULT 'default'",
            "ALTER TABLE documents ADD COLUMN IF NOT EXISTS content_hash TEXT",
            "ALTER TABLE documents ADD COLUMN IF NOT EXISTS version INTEGER DEFAULT 1",
            "ALTER TABLE documents ADD COLUMN IF NOT EXISTS canonical_document_id UUID",
            "ALTER TABLE documents ADD COLUMN IF NOT EXISTS supersedes UUID",
            # Fix FK constraints on documents self-references to allow deletion
            "ALTER TABLE documents DROP CONSTRAINT IF EXISTS documents_canonical_document_id_fkey",
            "ALTER TABLE documents ADD CONSTRAINT documents_canonical_document_id_fkey FOREIGN KEY (canonical_document_id) REFERENCES documents(id) ON DELETE SET NULL",
            "ALTER TABLE documents DROP CONSTRAINT IF EXISTS documents_supersedes_fkey",
            "ALTER TABLE documents ADD CONSTRAINT documents_supersedes_fkey FOREIGN KEY (supersedes) REFERENCES documents(id) ON DELETE SET NULL",
            # Neutralize stale uncompleted document hashes (TIMEOUT, FAILED) so they don't block new uploads
            "UPDATE documents SET sha256 = sha256 || '_cleaned_' || id::text WHERE status IN ('TIMEOUT', 'FAILED') AND sha256 NOT LIKE '%_failed_%' AND sha256 NOT LIKE '%_cleaned_%' AND sha256 NOT LIKE '%_inactive_%'",
            "ALTER TABLE documents ADD COLUMN IF NOT EXISTS parser_version TEXT",
            "ALTER TABLE documents ADD COLUMN IF NOT EXISTS embedding_model TEXT",
            "ALTER TABLE documents ADD COLUMN IF NOT EXISTS embedding_model_version TEXT",
            # ── chunks table ─────────────────────────────────────────────────
            "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS tenant_id TEXT NOT NULL DEFAULT 'default'",
            "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS assistant_id TEXT NOT NULL DEFAULT 'default'",
            "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS knowledge_base_id TEXT NOT NULL DEFAULT 'default'",
            "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS content_hash TEXT",
            "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS section TEXT",
            "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS subsection TEXT",
            "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS section_number INTEGER",
            "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS section_title TEXT",
            "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS file_name TEXT",
            "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS context_prefix TEXT",
            "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS embedding_representation TEXT DEFAULT 'text'",
            # ── ingestion_jobs table ─────────────────────────────────────────
            "ALTER TABLE ingestion_jobs ADD COLUMN IF NOT EXISTS tenant_id TEXT NOT NULL DEFAULT 'default'",
            "ALTER TABLE ingestion_jobs ADD COLUMN IF NOT EXISTS assistant_id TEXT NOT NULL DEFAULT 'default'",
            "ALTER TABLE ingestion_jobs ADD COLUMN IF NOT EXISTS knowledge_base_id TEXT NOT NULL DEFAULT 'default'",
            # ── document_structure table (new) ───────────────────────────────
            # Table is created by DDL above; these are safety guards for old deploys
            "ALTER TABLE document_structure ADD COLUMN IF NOT EXISTS metadata JSONB DEFAULT '{}'",
        ]
        for sql in migrations:
            try:
                await self.execute(sql)
            except Exception as err:
                # Log but don't fail — some may already exist or have different types
                logger.warning("postgres.migration_warning", sql=sql[:80], error=str(err))

        # ── Handle tenant-scoped uniqueness constraint ──────────────────────────
        await self._apply_tenant_uniqueness_constraint()
        logger.info("postgres.column_migrations_applied")

    async def _apply_tenant_uniqueness_constraint(self) -> None:
        """
        Apply or defer the tenant/knowledge-base uniqueness constraint on
        (tenant_id, knowledge_base_id, sha256).
        
        If duplicates exist, logs them and defers the constraint without modifying data.
        Runtime checks in ingestion pipeline enforce uniqueness for new uploads.
        """
        await self.execute(
            "ALTER TABLE documents DROP CONSTRAINT IF EXISTS documents_tenant_sha256_key"
        )
        try:
            # Check for existing constraint
            constraint_exists = await self.fetchval(
                """SELECT EXISTS(
                    SELECT 1 FROM information_schema.table_constraints 
                    WHERE table_name = 'documents' 
                    AND constraint_name = 'documents_tenant_kb_sha256_key'
                    AND constraint_type = 'UNIQUE'
                )"""
            )
            if constraint_exists:
                logger.info(
                    "postgres.constraint_already_exists",
                    constraint="documents_tenant_kb_sha256_key",
                )
                return
        except Exception as err:
            logger.warning("postgres.constraint_check_failed", error=str(err))

        # Check for duplicate (tenant_id, knowledge_base_id, sha256) tuples.
        try:
            duplicates = await self.fetch(
                """SELECT tenant_id, knowledge_base_id, sha256,
                          COUNT(*) as cnt, ARRAY_AGG(id::TEXT) as doc_ids
                   FROM documents 
                   GROUP BY tenant_id, knowledge_base_id, sha256
                   HAVING COUNT(*) > 1
                   ORDER BY cnt DESC"""
            )

            if duplicates:
                logger.warning(
                    "postgres.duplicate_tenant_sha256_found",
                    count=len(duplicates),
                    duplicates=[
                        {
                            "tenant_id": row["tenant_id"],
                            "knowledge_base_id": row["knowledge_base_id"],
                            "sha256": row["sha256"],
                            "num_documents": row["cnt"],
                            "document_ids": row["doc_ids"]
                        }
                        for row in duplicates
                    ]
                )
                logger.info(
                    "postgres.deferred_uniqueness_constraint",
                    reason="existing_duplicates",
                    mitigation="Runtime checks enforce uniqueness for new ingestion"
                )
                return
        except Exception as err:
            logger.warning("postgres.duplicate_check_failed", error=str(err))

        # No duplicates found — safe to add the hard constraint
        try:
            await self.execute("ALTER TABLE documents DROP CONSTRAINT IF EXISTS documents_sha256_key")
            await self.execute(
                "ALTER TABLE documents ADD CONSTRAINT documents_tenant_kb_sha256_key "
                "UNIQUE (tenant_id, knowledge_base_id, sha256)"
            )
            logger.info(
                "postgres.uniqueness_constraint_added",
                constraint="documents_tenant_kb_sha256_key",
            )
        except Exception as err:
            logger.error(
                "postgres.constraint_addition_failed",
                constraint="documents_tenant_kb_sha256_key",
                error=str(err),
                mitigation="Runtime ingestion checks will enforce uniqueness; operator must resolve duplicates"
            )

    # ── Document Structure Helpers ─────────────────────────────────────────────

    async def set_document_access_classification(
        self,
        document_id: UUID,
        tenant_id: str,
        knowledge_base_id: str,
        access_classification: str,
        expected_chunk_count: int,
    ) -> dict[str, str | None]:
        """Atomically classify all document chunks and return their prior levels."""
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                rows = await conn.fetch(
                    """
                    SELECT chunk_id, access_classification
                    FROM chunks
                    WHERE document_id = $1 AND tenant_id = $2 AND knowledge_base_id = $3
                    FOR UPDATE
                    """,
                    document_id,
                    tenant_id,
                    knowledge_base_id,
                )
                if len(rows) != expected_chunk_count:
                    raise RuntimeError(
                        "PostgreSQL and Weaviate chunk counts differ; classification update was not applied."
                    )
                previous = {
                    str(row["chunk_id"]): row["access_classification"]
                    for row in rows
                }
                await conn.execute(
                    """
                    UPDATE chunks
                    SET access_classification = $4
                    WHERE document_id = $1 AND tenant_id = $2 AND knowledge_base_id = $3
                    """,
                    document_id,
                    tenant_id,
                    knowledge_base_id,
                    access_classification,
                )
                await conn.execute(
                    """
                    INSERT INTO knowledge_base_versions (
                        knowledge_base_id, tenant_id, version, updated_at
                    )
                    VALUES ($1, $2, 1, NOW())
                    ON CONFLICT (knowledge_base_id, tenant_id) DO UPDATE
                    SET version = knowledge_base_versions.version + 1,
                        updated_at = NOW()
                    """,
                    knowledge_base_id,
                    tenant_id,
                )
                return previous

    async def restore_document_access_classification(
        self,
        document_id: UUID,
        tenant_id: str,
        knowledge_base_id: str,
        previous_classifications: dict[str, str | None],
    ) -> None:
        """Restore a prior per-chunk classification snapshot after a failed update."""
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                for chunk_id, classification in previous_classifications.items():
                    result = await conn.execute(
                        """
                        UPDATE chunks
                        SET access_classification = $4
                        WHERE chunk_id = $1 AND document_id = $2
                          AND tenant_id = $3 AND knowledge_base_id = $5
                        """,
                        chunk_id,
                        document_id,
                        tenant_id,
                        classification,
                        knowledge_base_id,
                    )
                    if result != "UPDATE 1":
                        raise RuntimeError(
                            "PostgreSQL classification rollback did not update every chunk."
                        )
                await conn.execute(
                    """
                    INSERT INTO knowledge_base_versions (
                        knowledge_base_id, tenant_id, version, updated_at
                    )
                    VALUES ($1, $2, 1, NOW())
                    ON CONFLICT (knowledge_base_id, tenant_id) DO UPDATE
                    SET version = knowledge_base_versions.version + 1,
                        updated_at = NOW()
                    """,
                    knowledge_base_id,
                    tenant_id,
                )

    async def get_sections(
        self,
        tenant_id: str,
        knowledge_base_id: str,
        document_id: str | None = None,
        permitted_access_levels: list[str] | None = None,
    ) -> list[dict]:
        """Return structure only for documents wholly within the allowed access scope."""
        access_levels = (
            permitted_access_levels
            if permitted_access_levels is not None
            else ["PUBLIC", "INTERNAL"]
        )
        if not access_levels:
            return []

        if document_id:
            return await self.fetch(
                """
                SELECT id, document_id, number, title, raw_text, page_number, metadata
                FROM document_structure
                WHERE structure_type = 'section'
                  AND tenant_id = $1
                  AND knowledge_base_id = $2
                  AND document_id = $3::uuid
                  AND document_id IN (
                      SELECT c.document_id
                      FROM chunks c
                      WHERE c.tenant_id = $1 AND c.knowledge_base_id = $2
                      GROUP BY c.document_id
                      HAVING COUNT(*) > 0
                         AND COUNT(*) FILTER (
                             WHERE c.access_classification IS NULL
                                OR NOT (c.access_classification = ANY($4::text[]))
                         ) = 0
                  )
                ORDER BY number ASC
                """,
                tenant_id,
                knowledge_base_id,
                document_id,
                access_levels,
            )
        return await self.fetch(
            """
            SELECT id, document_id, number, title, raw_text, page_number, metadata
            FROM document_structure
            WHERE structure_type = 'section'
              AND tenant_id = $1
              AND knowledge_base_id = $2
              AND document_id IN (
                  SELECT c.document_id
                  FROM chunks c
                  WHERE c.tenant_id = $1 AND c.knowledge_base_id = $2
                  GROUP BY c.document_id
                  HAVING COUNT(*) > 0
                     AND COUNT(*) FILTER (
                         WHERE c.access_classification IS NULL
                            OR NOT (c.access_classification = ANY($3::text[]))
                     ) = 0
              )
            ORDER BY number ASC
            """,
            tenant_id,
            knowledge_base_id,
            access_levels,
        )

    async def count_sections(
        self,
        tenant_id: str,
        knowledge_base_id: str,
        document_id: str | None = None,
        permitted_access_levels: list[str] | None = None,
    ) -> int:
        """Count sections only for documents wholly within the allowed scope."""
        access_levels = (
            permitted_access_levels
            if permitted_access_levels is not None
            else ["PUBLIC", "INTERNAL"]
        )
        if not access_levels:
            return 0

        if document_id:
            val = await self.fetchval(
                """
                SELECT COUNT(DISTINCT number)
                FROM document_structure
                WHERE structure_type = 'section'
                  AND tenant_id = $1
                  AND knowledge_base_id = $2
                  AND document_id = $3::uuid
                  AND number IS NOT NULL
                  AND document_id IN (
                      SELECT c.document_id
                      FROM chunks c
                      WHERE c.tenant_id = $1 AND c.knowledge_base_id = $2
                      GROUP BY c.document_id
                      HAVING COUNT(*) > 0
                         AND COUNT(*) FILTER (
                             WHERE c.access_classification IS NULL
                                OR NOT (c.access_classification = ANY($4::text[]))
                         ) = 0
                  )
                """,
                tenant_id,
                knowledge_base_id,
                document_id,
                access_levels,
            )
        else:
            val = await self.fetchval(
                """
                SELECT COUNT(DISTINCT number)
                FROM document_structure
                WHERE structure_type = 'section'
                  AND tenant_id = $1
                  AND knowledge_base_id = $2
                  AND number IS NOT NULL
                  AND document_id IN (
                      SELECT c.document_id
                      FROM chunks c
                      WHERE c.tenant_id = $1 AND c.knowledge_base_id = $2
                      GROUP BY c.document_id
                      HAVING COUNT(*) > 0
                         AND COUNT(*) FILTER (
                             WHERE c.access_classification IS NULL
                                OR NOT (c.access_classification = ANY($3::text[]))
                         ) = 0
                  )
                """,
                tenant_id,
                knowledge_base_id,
                access_levels,
            )
        return int(val or 0)

    async def get_page_format_entries(
        self,
        tenant_id: str,
        knowledge_base_id: str,
        notation: str | None = None,
        permitted_access_levels: list[str] | None = None,
    ) -> list[dict]:
        """Return page-format entries only for documents within the allowed scope."""
        access_levels = (
            permitted_access_levels
            if permitted_access_levels is not None
            else ["PUBLIC", "INTERNAL"]
        )
        if not access_levels:
            return []

        if notation:
            return await self.fetch(
                """
                SELECT id, document_id, raw_text, page_number, metadata
                FROM document_structure
                WHERE structure_type = 'page_format'
                  AND tenant_id = $1
                  AND knowledge_base_id = $2
                  AND (raw_text ILIKE $3 OR metadata::text ILIKE $3)
                  AND document_id IN (
                      SELECT c.document_id
                      FROM chunks c
                      WHERE c.tenant_id = $1 AND c.knowledge_base_id = $2
                      GROUP BY c.document_id
                      HAVING COUNT(*) > 0
                         AND COUNT(*) FILTER (
                             WHERE c.access_classification IS NULL
                                OR NOT (c.access_classification = ANY($4::text[]))
                         ) = 0
                  )
                ORDER BY page_number ASC
                """,
                tenant_id,
                knowledge_base_id,
                f"%{notation}%",
                access_levels,
            )
        return await self.fetch(
            """
            SELECT id, document_id, raw_text, page_number, metadata
            FROM document_structure
            WHERE structure_type = 'page_format'
              AND tenant_id = $1
              AND knowledge_base_id = $2
              AND document_id IN (
                  SELECT c.document_id
                  FROM chunks c
                  WHERE c.tenant_id = $1 AND c.knowledge_base_id = $2
                  GROUP BY c.document_id
                  HAVING COUNT(*) > 0
                     AND COUNT(*) FILTER (
                         WHERE c.access_classification IS NULL
                            OR NOT (c.access_classification = ANY($3::text[]))
                     ) = 0
              )
            ORDER BY page_number ASC
            """,
            tenant_id,
            knowledge_base_id,
            access_levels,
        )

    async def close(self) -> None:
        """Drain and close the connection pool."""
        if self._pool:
            await self._pool.close()
            logger.info("postgres.pool_closed")

    async def delete_document(self, document_id: Any) -> bool:
        """
        Completely delete a document from PostgreSQL, safely breaking self-referencing
        constraints and cleaning up all dependent tables (chunks, jobs, checkpoints, structure, state).
        Returns True if a document was deleted, False if it was not found.
        """
        doc_uuid = UUID(str(document_id))
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                # 1. Check if document exists
                row = await conn.fetchrow("SELECT id FROM documents WHERE id = $1", doc_uuid)
                if not row:
                    return False

                # 2. Delete any DUPLICATE placeholder documents that pointed to this canonical document
                await conn.execute(
                    "DELETE FROM documents WHERE canonical_document_id = $1 AND status = 'DUPLICATE'",
                    doc_uuid,
                )

                # 3. Break self-referencing foreign keys on documents table
                await conn.execute(
                    "UPDATE documents SET canonical_document_id = NULL WHERE canonical_document_id = $1",
                    doc_uuid,
                )
                await conn.execute(
                    "UPDATE documents SET supersedes = NULL WHERE supersedes = $1",
                    doc_uuid,
                )

                # 3. Explicitly delete from all child tables (safe even without ON DELETE CASCADE in DB)
                await conn.execute(
                    "DELETE FROM document_structure WHERE document_id = $1",
                    doc_uuid,
                )
                await conn.execute(
                    "DELETE FROM indexing_state WHERE document_id = $1",
                    doc_uuid,
                )
                await conn.execute(
                    """
                    DELETE FROM pipeline_checkpoints
                    WHERE job_id IN (SELECT job_id FROM ingestion_jobs WHERE document_id = $1)
                    """,
                    doc_uuid,
                )
                await conn.execute(
                    "DELETE FROM ingestion_jobs WHERE document_id = $1",
                    doc_uuid,
                )
                await conn.execute(
                    "DELETE FROM chunks WHERE document_id = $1",
                    doc_uuid,
                )

                # 4. Finally delete the document record itself
                await conn.execute(
                    "DELETE FROM documents WHERE id = $1",
                    doc_uuid,
                )
                return True

    # ── Document Group Helpers ────────────────────────────────────────────────────

    async def get_documents_in_group(
        self,
        group_id: UUID,
        tenant_id: str,
        knowledge_base_id: str,
    ) -> list[UUID]:
        """Return all document IDs belonging to a document group."""
        rows = await self.fetch(
            """
            SELECT document_id
            FROM document_group_memberships
            WHERE group_id = $1 AND tenant_id = $2 AND knowledge_base_id = $3
            """,
            group_id,
            tenant_id,
            knowledge_base_id,
        )
        return [UUID(r["document_id"]) for r in rows]

    async def get_groups_for_document(
        self,
        document_id: UUID,
        tenant_id: str,
        knowledge_base_id: str,
    ) -> list[dict[str, Any]]:
        """Return all groups a document belongs to."""
        return await self.fetch(
            """
            SELECT dg.id, dg.name, dg.description, dg.industry
            FROM document_groups dg
            JOIN document_group_memberships dgm ON dgm.group_id = dg.id
            WHERE dgm.document_id = $1 AND dg.tenant_id = $2 AND dg.knowledge_base_id = $3
            """,
            document_id,
            tenant_id,
            knowledge_base_id,
        )

    async def update_chunk_document_groups(
        self,
        document_id: UUID,
        tenant_id: str,
        knowledge_base_id: str,
        group_ids: list[str],
    ) -> int:
        """Update document_group_id for all chunks of a document."""
        if not group_ids:
            return 0
        # Store as comma-separated list for now (can be extended to array type later)
        group_ids_str = ",".join(group_ids)
        return await self.execute(
            """
            UPDATE chunks
            SET metadata = jsonb_set(
                COALESCE(metadata, '{}'::jsonb),
                '{document_group_ids}',
                $4::jsonb
            )
            WHERE document_id = $1 AND tenant_id = $2 AND knowledge_base_id = $3
            """,
            document_id,
            tenant_id,
            knowledge_base_id,
            f'"{group_ids_str}"',
        )

    # ── Query helpers ──────────────────────────────────────────────────────────

    @property
    def pool(self) -> Pool:
        if self._pool is None:
            raise RuntimeError("PostgresClient.init_pool() must be called first")
        return self._pool

    async def execute(self, query: str, *args: Any, timeout: float = 25.0) -> str:
        """Execute a write query (INSERT / UPDATE / DELETE / DDL). Returns status string."""
        async with self.pool.acquire() as conn:
            result: str = await conn.execute(query, *args, timeout=timeout)
            return result

    async def fetch(self, query: str, *args: Any, timeout: float = 25.0) -> list[dict[str, Any]]:
        """Execute a SELECT and return all rows as plain dicts."""
        async with self.pool.acquire() as conn:
            rows: list[Record] = await conn.fetch(query, *args, timeout=timeout)
            return [dict(row) for row in rows]

    async def fetchrow(self, query: str, *args: Any, timeout: float = 25.0) -> dict[str, Any] | None:
        """Execute a SELECT and return the first row as a plain dict, or None."""
        async with self.pool.acquire() as conn:
            row: Record | None = await conn.fetchrow(query, *args, timeout=timeout)
            return dict(row) if row else None

    async def fetchval(self, query: str, *args: Any, timeout: float = 25.0) -> Any:
        """Execute a SELECT and return the first column of the first row."""
        async with self.pool.acquire() as conn:
            return await conn.fetchval(query, *args, timeout=timeout)
