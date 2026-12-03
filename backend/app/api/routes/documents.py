"""
Document API routes.
POST /api/v1/documents      — persist PDF and register an asynchronous ingestion job
GET  /api/v1/documents/{id}/status — poll ingestion status
"""
import asyncio
import uuid
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Form, HTTPException, Request, UploadFile, status
from pydantic import BaseModel

from app.agents.supervisor.agent import IngestionSupervisor
from app.api.dependencies import (
    PostgresDep,
    TenantContextDep,
    get_supervisor,
    require_admin_access,
    require_authenticated_access,
)
from app.config.logging import get_logger
from app.models.document import DocumentStatusResponse

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1/documents", tags=["documents"])


class ClassificationRequest(BaseModel):
    access_classification: Literal["PUBLIC", "INTERNAL", "RESTRICTED"]


@router.post(
    "",
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload a PDF document for ingestion",
    response_description="Document ID, job ID, and initial RECEIVED status",
)
async def upload_document(
    file: UploadFile,
    industry: str = Form(default="manufacturing"),
    tenant_ctx: TenantContextDep = ...,  # type: ignore[assignment]
    supervisor: Annotated[IngestionSupervisor, Depends(get_supervisor)] = ...,  # type: ignore[assignment]
) -> dict:
    """
    Accept a PDF upload and queue it for asynchronous ingestion.

    Persists the upload and registers its document/job records before returning.
    Parsing and indexing run asynchronously; poll the document status or job
    endpoint for progress. No fixed response-latency guarantee is made.

    - **file**: Multipart PDF file (max 100 MB)
    - **industry**: Industry domain for metadata enrichment (default: manufacturing)
    """
    require_authenticated_access(tenant_ctx, "Document upload")
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Filename is required",
        )

    if not file.content_type or "pdf" not in file.content_type.lower():
        # Pre-flight MIME check — full validation happens in step 01
        logger.warning(
            "upload.suspicious_content_type",
            content_type=file.content_type,
            filename=file.filename,
        )

    try:
        result = await supervisor.handle_upload(
            file=file,
            industry=industry,
            tenant_id=tenant_ctx.tenant_id,
            assistant_id=tenant_ctx.assistant_id,
            knowledge_base_id=tenant_ctx.knowledge_base_id,
        )
        logger.info(
            "upload.accepted",
            document_id=result["document_id"],
            filename=file.filename,
            industry=industry,
        )
        return result
    except ValueError as val_err:
        logger.error("upload.rejected", error=str(val_err), filename=file.filename)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(val_err),
        ) from val_err
    except OSError as io_err:
        logger.error("upload.storage_io_error", error=str(io_err), filename=file.filename)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Storage write error: {str(io_err)}",
        ) from io_err
    except Exception as err:
        logger.error("upload.failed", error=str(err), filename=file.filename)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Upload failed: {str(err)}",
        ) from err


@router.patch(
    "/{document_id}/classification",
    summary="Set document access classification",
)
async def set_document_classification(
    document_id: str,
    body: ClassificationRequest,
    request: Request,
    postgres: PostgresDep,
    tenant_ctx: TenantContextDep,
) -> dict[str, Any]:
    """Set a document's classification across PostgreSQL and Weaviate."""
    require_admin_access(tenant_ctx, "Document classification")
    try:
        doc_uuid = uuid.UUID(document_id)
    except ValueError as err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid document_id format.",
        ) from err

    document = await postgres.fetchrow(
        """
        SELECT id, status
        FROM documents
        WHERE id = $1 AND tenant_id = $2 AND knowledge_base_id = $3
        """,
        doc_uuid,
        tenant_ctx.tenant_id,
        tenant_ctx.knowledge_base_id,
    )
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found in the authorized tenant and knowledge base.",
        )
    if document.get("status") != "COMPLETED":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Only fully indexed documents can be reclassified.",
        )

    chunk_count = await postgres.fetchval(
        """
        SELECT COUNT(*)
        FROM chunks
        WHERE document_id = $1 AND tenant_id = $2 AND knowledge_base_id = $3
        """,
        doc_uuid,
        tenant_ctx.tenant_id,
        tenant_ctx.knowledge_base_id,
    )
    if not chunk_count:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Document has no indexed chunks to classify.",
        )

    weaviate_client = getattr(request.app.state, "weaviate", None)
    if weaviate_client is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Classification storage is unavailable.",
        )

    previous_weaviate_classifications: dict[str, str] | None = None
    previous_postgres_classifications: dict[str, str | None] | None = None
    try:
        previous_postgres_classifications = await postgres.set_document_access_classification(
            document_id=doc_uuid,
            tenant_id=tenant_ctx.tenant_id,
            knowledge_base_id=tenant_ctx.knowledge_base_id,
            access_classification="PENDING",
            expected_chunk_count=int(chunk_count),
        )
        previous_weaviate_classifications = await asyncio.to_thread(
            weaviate_client.update_document_access_classification,
            str(doc_uuid),
            tenant_ctx.tenant_id,
            tenant_ctx.knowledge_base_id,
            body.access_classification,
            int(chunk_count),
        )
        await postgres.set_document_access_classification(
            document_id=doc_uuid,
            tenant_id=tenant_ctx.tenant_id,
            knowledge_base_id=tenant_ctx.knowledge_base_id,
            access_classification=body.access_classification,
            expected_chunk_count=int(chunk_count),
        )
    except Exception as err:
        rollback_errors: list[Exception] = []
        if previous_postgres_classifications is not None:
            try:
                await postgres.restore_document_access_classification(
                    document_id=doc_uuid,
                    tenant_id=tenant_ctx.tenant_id,
                    knowledge_base_id=tenant_ctx.knowledge_base_id,
                    previous_classifications=previous_postgres_classifications,
                )
            except Exception as rollback_error:
                rollback_errors.append(rollback_error)
        if previous_weaviate_classifications is not None:
            try:
                await asyncio.to_thread(
                    weaviate_client.restore_document_access_classifications,
                    previous_weaviate_classifications,
                )
            except Exception as rollback_error:
                rollback_errors.append(rollback_error)
        if rollback_errors:
            logger.critical(
                "documents.classification_rollback_failed",
                document_id=str(doc_uuid),
                errors=[str(error) for error in rollback_errors],
            )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Classification update failed and storage reconciliation is required.",
            ) from err
        logger.error(
            "documents.classification_update_failed",
            document_id=str(doc_uuid),
            tenant_id=tenant_ctx.tenant_id,
            error=str(err),
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Classification update could not be completed.",
        ) from err

    logger.info(
        "documents.classification_updated",
        document_id=str(doc_uuid),
        tenant_id=tenant_ctx.tenant_id,
        knowledge_base_id=tenant_ctx.knowledge_base_id,
        access_classification=body.access_classification,
        chunks=int(chunk_count),
    )
    return {
        "document_id": str(doc_uuid),
        "access_classification": body.access_classification,
        "updated_chunks": int(chunk_count),
    }


@router.get(
    "/{document_id}/status",
    response_model=DocumentStatusResponse,
    summary="Get document ingestion status",
)
async def get_document_status(
    document_id: str,
    postgres: PostgresDep,
    tenant_ctx: TenantContextDep,
) -> DocumentStatusResponse:
    """
    Poll the ingestion status of a document.

    Returns current status, progress percentage, and timestamps.
    """
    require_authenticated_access(tenant_ctx, "Document status")
    # Validate UUID format
    try:
        doc_uuid = uuid.UUID(document_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid document_id format: {document_id}",
        )

    row = await postgres.fetchrow(
        """
        SELECT id, status, progress_percent, created_at, completed_at, error_message, canonical_document_id
        FROM documents
        WHERE id = $1 AND tenant_id = $2 AND knowledge_base_id = $3
        """,
        doc_uuid,
        tenant_ctx.tenant_id,
        tenant_ctx.knowledge_base_id,
    )

    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document {document_id} not found",
        )

    is_dup = row["status"] == "DUPLICATE"
    canonical_id = row.get("canonical_document_id")
    completed_at = row.get("completed_at")

    if is_dup and canonical_id and not completed_at:
        canonical_row = await postgres.fetchrow(
            "SELECT completed_at FROM documents WHERE id = $1",
            canonical_id,
        )
        if canonical_row:
            completed_at = canonical_row.get("completed_at")

    return DocumentStatusResponse(
        document_id=row["id"],
        status=row["status"],
        progress_percent=row["progress_percent"],
        created_at=row["created_at"],
        completed_at=completed_at,
        error_message=row.get("error_message"),
        canonical_document_id=canonical_id,
        is_duplicate=is_dup,
    )


@router.get(
    "",
    summary="List documents with optional status filter",
)
async def list_documents(
    postgres: PostgresDep,
    tenant_ctx: TenantContextDep,
    status_filter: str | None = None,
    limit: int = 20,
    offset: int = 0,
) -> dict:
    """
    List ingested documents with optional status filtering.

    - **status_filter**: Filter by status (PENDING, COMPLETED, FAILED, etc.)
    - **limit**: Max results (default 20, max 100)
    - **offset**: Pagination offset
    """
    require_authenticated_access(tenant_ctx, "Document listing")
    limit = min(limit, 100)

    if status_filter:
        rows = await postgres.fetch(
            """
            SELECT id, file_name, industry, status, progress_percent,
                   page_count, created_at, completed_at
            FROM documents
            WHERE status = $1 AND tenant_id = $2 AND knowledge_base_id = $3
            ORDER BY created_at DESC
            LIMIT $4 OFFSET $5
            """,
            status_filter.upper(),
            tenant_ctx.tenant_id,
            tenant_ctx.knowledge_base_id,
            limit,
            offset,
        )
    else:
        rows = await postgres.fetch(
            """
            SELECT id, file_name, industry, status, progress_percent,
                   page_count, created_at, completed_at
            FROM documents
            WHERE tenant_id = $1 AND knowledge_base_id = $2
            ORDER BY created_at DESC
            LIMIT $3 OFFSET $4
            """,
            tenant_ctx.tenant_id,
            tenant_ctx.knowledge_base_id,
            limit,
            offset,
        )

    return {
        "documents": [
            {
                "document_id": str(r["id"]),
                "file_name": r["file_name"],
                "industry": r["industry"],
                "status": r["status"],
                "progress_percent": r["progress_percent"],
                "page_count": r["page_count"],
                "created_at": r["created_at"].isoformat() if r["created_at"] else None,
                "completed_at": r["completed_at"].isoformat() if r["completed_at"] else None,
            }
            for r in rows
        ],
        "count": len(rows),
        "limit": limit,
        "offset": offset,
    }


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_200_OK,
    summary="Delete document and purge from all storage backends",
)
async def delete_document(
    document_id: str,
    postgres: PostgresDep,
    tenant_ctx: TenantContextDep,
    request: Request,
) -> dict[str, Any]:
    """
    Completely delete a document:
    1. Cascading delete from PostgreSQL (documents, chunks, jobs, checkpoints, document_structure, indexing_state)
    2. Purge from Weaviate vector database
    3. Purge from Neo4j knowledge graph
    4. Purge uploaded raw file and extracted figure images from disk
    """
    require_authenticated_access(tenant_ctx, "Document deletion")
    try:
        doc_uuid = uuid.UUID(document_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid document_id format: {document_id}",
        )

    # 1. Fetch document to verify existence and retrieve storage_path & tenant
    doc = await postgres.fetchrow(
        "SELECT id, tenant_id, knowledge_base_id, storage_path, file_name FROM documents WHERE id = $1",
        doc_uuid,
    )
    if not doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document {document_id} not found",
        )

    # Multi-tenant check: caller must own document unless caller is a verified administrator
    is_admin = tenant_ctx.claims.get("is_admin", False)
    doc_tenant_id = doc.get("tenant_id") or "default"
    if doc_tenant_id != tenant_ctx.tenant_id and not is_admin:
        logger.warning(
            "security.cross_tenant_delete_prevented",
            document_id=document_id,
            doc_tenant=doc_tenant_id,
            caller_tenant=tenant_ctx.tenant_id,
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Forbidden: document belongs to a different tenant",
        )

    actual_tenant_id = doc_tenant_id

    # 2. Delete from Weaviate vector database
    try:
        weaviate_client = getattr(request.app.state, "weaviate", None)
        if weaviate_client:
            weaviate_client.delete_by_document(document_id=document_id, tenant_id=actual_tenant_id)
    except Exception as e:
        logger.warning("documents.weaviate_delete_warning", error=str(e), document_id=document_id)

    # 3. Delete from Neo4j knowledge graph
    try:
        neo4j_client = getattr(request.app.state, "neo4j", None)
        if neo4j_client:
            await neo4j_client.delete_document(document_id=document_id, tenant_id=actual_tenant_id)
    except Exception as e:
        logger.warning("documents.neo4j_delete_warning", error=str(e), document_id=document_id)

    # 4. Clean up disk files (raw uploaded file and extracted figure images)
    storage_path = doc.get("storage_path")
    if storage_path:
        try:
            import os
            if os.path.isfile(storage_path):
                os.remove(storage_path)
                logger.info("documents.storage_file_deleted", path=storage_path)
        except Exception as e:
            logger.warning("documents.storage_delete_warning", error=str(e), path=storage_path)

        try:
            import shutil
            from pathlib import Path

            settings = getattr(request.app.state, "settings", None)
            if settings:
                doc_stem = Path(storage_path).stem
                if doc_stem:
                    figures_dir = Path(settings.processed_storage_path) / "figures" / doc_stem
                    if figures_dir.exists() and figures_dir.is_dir():
                        shutil.rmtree(figures_dir, ignore_errors=True)
                        logger.info("documents.figures_directory_deleted", path=str(figures_dir))
        except Exception as e:
            logger.warning("documents.figures_delete_warning", error=str(e))

    # 5. Delete from PostgreSQL (safely handles FKs and all dependent tables)
    deleted = await postgres.delete_document(doc_uuid)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document {document_id} was not found or already deleted",
        )

    logger.info("documents.deleted_successfully", document_id=document_id, tenant=actual_tenant_id)

    return {
        "status": "deleted",
        "document_id": document_id,
        "detail": "Purged from PostgreSQL, Weaviate, Neo4j, and local storage.",
    }


# ── Document Group Endpoints ───────────────────────────────────────────────────

class DocumentGroupCreate(BaseModel):
    name: str
    description: str | None = None
    industry: str | None = None


class DocumentGroupUpdate(BaseModel):
    name: str | None = None
    description: str | None = None


class DocumentGroupResponse(BaseModel):
    group_id: str
    name: str
    description: str | None
    industry: str | None
    document_count: int
    created_at: str
    updated_at: str


@router.get(
    "/groups",
    summary="List document groups for the tenant/knowledge base",
)
async def list_document_groups(
    postgres: PostgresDep,
    tenant_ctx: TenantContextDep,
) -> dict:
    """List all document groups with document counts."""
    require_authenticated_access(tenant_ctx, "Document group listing")

    rows = await postgres.fetch(
        """
        SELECT dg.id, dg.name, dg.description, dg.industry, dg.created_at, dg.updated_at,
               COUNT(dgm.document_id) as document_count
        FROM document_groups dg
        LEFT JOIN document_group_memberships dgm ON dgm.group_id = dg.id
        WHERE dg.tenant_id = $1 AND dg.knowledge_base_id = $2
        GROUP BY dg.id
        ORDER BY dg.name
        """,
        tenant_ctx.tenant_id,
        tenant_ctx.knowledge_base_id,
    )

    return {
        "groups": [
            {
                "group_id": str(r["id"]),
                "name": r["name"],
                "description": r["description"],
                "industry": r["industry"],
                "document_count": r["document_count"],
                "created_at": r["created_at"].isoformat() if r["created_at"] else None,
                "updated_at": r["updated_at"].isoformat() if r["updated_at"] else None,
            }
            for r in rows
        ],
        "count": len(rows),
    }


@router.post(
    "/groups",
    status_code=status.HTTP_201_CREATED,
    summary="Create a new document group",
)
async def create_document_group(
    body: DocumentGroupCreate,
    postgres: PostgresDep,
    tenant_ctx: TenantContextDep,
) -> DocumentGroupResponse:
    """Create a new document group."""
    require_admin_access(tenant_ctx, "Document group creation")

    row = await postgres.fetchrow(
        """
        INSERT INTO document_groups (name, description, industry, tenant_id, knowledge_base_id)
        VALUES ($1, $2, $3, $4, $5)
        RETURNING id, name, description, industry, created_at, updated_at
        """,
        body.name,
        body.description,
        body.industry,
        tenant_ctx.tenant_id,
        tenant_ctx.knowledge_base_id,
    )

    return DocumentGroupResponse(
        group_id=str(row["id"]),
        name=row["name"],
        description=row["description"],
        industry=row["industry"],
        document_count=0,
        created_at=row["created_at"].isoformat() if row["created_at"] else None,
        updated_at=row["updated_at"].isoformat() if row["updated_at"] else None,
    )


@router.get(
    "/groups/{group_id}",
    summary="Get document group details with member documents",
)
async def get_document_group(
    group_id: str,
    postgres: PostgresDep,
    tenant_ctx: TenantContextDep,
) -> dict:
    """Get a document group with its member documents."""
    require_authenticated_access(tenant_ctx, "Document group retrieval")

    try:
        group_uuid = uuid.UUID(group_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid group_id format",
        )

    group = await postgres.fetchrow(
        """
        SELECT id, name, description, industry, created_at, updated_at
        FROM document_groups
        WHERE id = $1 AND tenant_id = $2 AND knowledge_base_id = $3
        """,
        group_uuid,
        tenant_ctx.tenant_id,
        tenant_ctx.knowledge_base_id,
    )

    if not group:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document group not found",
        )

    docs = await postgres.fetch(
        """
        SELECT d.id, d.file_name, d.industry, d.status, d.created_at
        FROM documents d
        JOIN document_group_memberships dgm ON dgm.document_id = d.id
        WHERE dgm.group_id = $1 AND d.tenant_id = $2 AND d.knowledge_base_id = $3
        ORDER BY d.created_at DESC
        """,
        group_uuid,
        tenant_ctx.tenant_id,
        tenant_ctx.knowledge_base_id,
    )

    return {
        "group_id": str(group["id"]),
        "name": group["name"],
        "description": group["description"],
        "industry": group["industry"],
        "created_at": group["created_at"].isoformat() if group["created_at"] else None,
        "updated_at": group["updated_at"].isoformat() if group["updated_at"] else None,
        "documents": [
            {
                "document_id": str(d["id"]),
                "file_name": d["file_name"],
                "industry": d["industry"],
                "status": d["status"],
                "created_at": d["created_at"].isoformat() if d["created_at"] else None,
            }
            for d in docs
        ],
        "document_count": len(docs),
    }


@router.patch(
    "/groups/{group_id}",
    summary="Update a document group",
)
async def update_document_group(
    group_id: str,
    body: DocumentGroupUpdate,
    postgres: PostgresDep,
    tenant_ctx: TenantContextDep,
) -> DocumentGroupResponse:
    """Update a document group's name and/or description."""
    require_admin_access(tenant_ctx, "Document group update")

    try:
        group_uuid = uuid.UUID(group_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid group_id format",
        )

    # Build dynamic update
    updates = []
    params = [group_uuid, tenant_ctx.tenant_id, tenant_ctx.knowledge_base_id]
    param_idx = 4

    if body.name is not None:
        updates.append(f"name = ${param_idx}")
        params.append(body.name)
        param_idx += 1
    if body.description is not None:
        updates.append(f"description = ${param_idx}")
        params.append(body.description)
        param_idx += 1

    if not updates:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No fields to update",
        )

    updates.append("updated_at = NOW()")

    row = await postgres.fetchrow(
        f"""
        UPDATE document_groups
        SET {", ".join(updates)}
        WHERE id = $1 AND tenant_id = $2 AND knowledge_base_id = $3
        RETURNING id, name, description, industry, created_at, updated_at
        """,
        *params,
    )

    if not row:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document group not found",
        )

    count = await postgres.fetchval(
        "SELECT COUNT(*) FROM document_group_memberships WHERE group_id = $1",
        group_uuid,
    )

    return DocumentGroupResponse(
        group_id=str(row["id"]),
        name=row["name"],
        description=row["description"],
        industry=row["industry"],
        document_count=count,
        created_at=row["created_at"].isoformat() if row["created_at"] else None,
        updated_at=row["updated_at"].isoformat() if row["updated_at"] else None,
    )


@router.delete(
    "/groups/{group_id}",
    summary="Delete a document group (must be empty or force with reassignment)",
)
async def delete_document_group(
    group_id: str,
    postgres: PostgresDep,
    tenant_ctx: TenantContextDep,
    force: bool = False,
) -> dict:
    """Delete a document group. Must be empty unless force=true."""
    require_admin_access(tenant_ctx, "Document group deletion")

    try:
        group_uuid = uuid.UUID(group_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid group_id format",
        )

    member_count = await postgres.fetchval(
        "SELECT COUNT(*) FROM document_group_memberships WHERE group_id = $1 AND tenant_id = $2 AND knowledge_base_id = $3",
        group_uuid,
        tenant_ctx.tenant_id,
        tenant_ctx.knowledge_base_id,
    )

    if member_count > 0 and not force:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Group has {member_count} documents. Remove them first or use force=true.",
        )

    deleted = await postgres.execute(
        """
        DELETE FROM document_groups
        WHERE id = $1 AND tenant_id = $2 AND knowledge_base_id = $3
        """,
        group_uuid,
        tenant_ctx.tenant_id,
        tenant_ctx.knowledge_base_id,
    )

    if deleted == "DELETE 0":
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document group not found",
        )

    return {"status": "deleted", "group_id": group_id}


@router.post(
    "/groups/{group_id}/documents",
    summary="Assign documents to a group",
)
async def assign_documents_to_group(
    group_id: str,
    body: dict,
    postgres: PostgresDep,
    tenant_ctx: TenantContextDep,
) -> dict:
    """Assign one or more documents to a document group."""
    require_admin_access(tenant_ctx, "Document group assignment")

    try:
        group_uuid = uuid.UUID(group_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid group_id format",
        )

    document_ids = body.get("document_ids", [])
    if not document_ids:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="document_ids array is required",
        )

    # Verify group exists
    group = await postgres.fetchrow(
        "SELECT id FROM document_groups WHERE id = $1 AND tenant_id = $2 AND knowledge_base_id = $3",
        group_uuid,
        tenant_ctx.tenant_id,
        tenant_ctx.knowledge_base_id,
    )
    if not group:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document group not found",
        )

    # Verify documents exist and belong to tenant
    doc_uuids = []
    for doc_id in document_ids:
        try:
            doc_uuids.append(uuid.UUID(doc_id))
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid document_id format: {doc_id}",
            )

    existing_docs = await postgres.fetch(
        """
        SELECT id FROM documents
        WHERE id = ANY($1) AND tenant_id = $2 AND knowledge_base_id = $3
        """,
        doc_uuids,
        tenant_ctx.tenant_id,
        tenant_ctx.knowledge_base_id,
    )

    if len(existing_docs) != len(doc_uuids):
        found = {str(d["id"]) for d in existing_docs}
        missing = [d for d in document_ids if d not in found]
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Documents not found: {missing}",
        )

    # Insert memberships (ON CONFLICT DO NOTHING to handle duplicates gracefully)
    for doc_uuid in doc_uuids:
        await postgres.execute(
            """
            INSERT INTO document_group_memberships (group_id, document_id, tenant_id, knowledge_base_id)
            VALUES ($1, $2, $3, $4)
            ON CONFLICT (group_id, document_id) DO NOTHING
            """,
            group_uuid,
            doc_uuid,
            tenant_ctx.tenant_id,
            tenant_ctx.knowledge_base_id,
        )

    return {"status": "assigned", "group_id": group_id, "document_count": len(doc_uuids)}


@router.delete(
    "/groups/{group_id}/documents/{document_id}",
    summary="Remove a document from a group",
)
async def remove_document_from_group(
    group_id: str,
    document_id: str,
    postgres: PostgresDep,
    tenant_ctx: TenantContextDep,
) -> dict:
    """Remove a document from a document group without deleting the document."""
    require_admin_access(tenant_ctx, "Document group membership removal")

    try:
        group_uuid = uuid.UUID(group_id)
        doc_uuid = uuid.UUID(document_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid group_id or document_id format",
        )

    deleted = await postgres.execute(
        """
        DELETE FROM document_group_memberships
        WHERE group_id = $1 AND document_id = $2 AND tenant_id = $3 AND knowledge_base_id = $4
        """,
        group_uuid,
        doc_uuid,
        tenant_ctx.tenant_id,
        tenant_ctx.knowledge_base_id,
    )

    if deleted == "DELETE 0":
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found in this group",
        )

    return {"status": "removed", "group_id": group_id, "document_id": document_id}
