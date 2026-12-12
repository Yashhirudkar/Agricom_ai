"""AI Knowledge Platform REST APIs: Documents CRUD, Search, Context, Reindex, Rebuild, Queue."""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, Depends, Header, Query, Request

from app.api.dependencies import (
    get_container,
    get_context_builder,
    get_document_ingestor,
    get_embedding_service,
    get_index_queue_worker,
    get_knowledge_indexer,
    get_knowledge_retriever,
)
from app.config.settings import AppEnvironment, Settings, get_settings
from app.core.security import require_api_key, require_internal_service
from app.database.migrations import AiMigrationRunner
from app.models.schemas.knowledge import (
    DocumentIngestRequest,
    ErpChangeEventRequest,
    IndexJobResponse,
    IndexStatusResponse,
    KnowledgeDocumentCreate,
    KnowledgeDocumentResponse,
    KnowledgeDocumentUpdate,
    KnowledgeSearchRequest,
    KnowledgeSearchResponse,
    ProcessQueueRequest,
    RebuildIndexRequest,
    ReindexRequest,
    RetrieveContextRequest,
    RetrieveContextResponse,
)
from app.rag.context_builder import ContextBuilder
from app.rag.document_ingestor import DocumentIngestor
from app.rag.retriever import KnowledgeRetriever
from app.tools.permissions import ToolExecutionContext, resolve_permission_levels_for_role
from app.vector.indexer import KnowledgeIndexer
from app.vector.queue_worker import IndexQueueWorker


async def _enforce_knowledge_security(
    request: Request,
    settings: Settings = Depends(get_settings),
    _api_key: str = Depends(require_api_key),
) -> None:
    """Enforce API Key always, plus internal service auth in production or when configured."""
    active_settings = getattr(request.app.state, "settings", None) or settings
    if (
        active_settings.require_internal_service_on_chat
        or active_settings.app_env == AppEnvironment.PRODUCTION
    ):
        await require_internal_service(
            request=request,
            settings=active_settings,
            x_internal_service_id=request.headers.get("X-Internal-Service-ID"),
            x_internal_service_secret=request.headers.get("X-Internal-Service-Secret"),
            x_internal_signature=request.headers.get("X-Internal-Signature"),
            x_internal_timestamp=request.headers.get("X-Internal-Timestamp"),
            x_company_id=request.headers.get("X-Company-ID"),
            x_user_id=request.headers.get("X-User-ID"),
            x_user_role=request.headers.get("X-User-Role"),
        )


knowledge_router = APIRouter(
    prefix="/knowledge",
    tags=["AI Knowledge Platform"],
    dependencies=[Depends(_enforce_knowledge_security)],
)


def _extract_exec_context(
    request: Request,
    company_id: int | None,
    x_company_id: str | None,
    x_user_id: str | None,
    x_user_role: str | None,
    authorization: str | None,
) -> ToolExecutionContext:
    resolved_company_id = company_id
    if resolved_company_id is None and x_company_id and x_company_id.isdigit():
        resolved_company_id = int(x_company_id)
    bearer = None
    if authorization and authorization.lower().startswith("bearer "):
        bearer = authorization[7:].strip() or None
    return ToolExecutionContext(
        company_id=resolved_company_id,
        user_id=int(x_user_id) if x_user_id and x_user_id.isdigit() else None,
        role_name=x_user_role,
        permission_levels=resolve_permission_levels_for_role(x_user_role),
        bearer_token=bearer,
        correlation_id=getattr(request.state, "request_id", None),
    )


def _apply_caller_rbac(
    payload: KnowledgeSearchRequest | RetrieveContextRequest,
    *,
    x_company_id: str | None,
    x_user_role: str | None,
    x_user_permissions: str | None,
) -> None:
    """Propagate optional caller company and permission headers into retrieval filters."""
    if payload.filters.company_id is None and x_company_id and x_company_id.isdigit():
        payload.filters.company_id = int(x_company_id)
    if x_user_role and not payload.filters.user_roles:
        payload.filters.user_roles = [x_user_role.strip().lower()]
    if payload.filters.user_permissions is None:
        perms: list[str] = []
        if x_user_permissions:
            perms.extend(p.strip() for p in x_user_permissions.split(",") if p.strip())
        if x_user_role:
            role_low = x_user_role.strip().lower()
            if role_low not in {"super_admin", "admin", "system-ai"}:
                perms.append(role_low)
        if perms:
            payload.filters.user_permissions = list(dict.fromkeys(perms))


@knowledge_router.post(
    "/ingest",
    response_model=KnowledgeDocumentResponse,
    summary="Ingest PDF, DOCX, XLSX, CSV, TXT, MD, EML, HTML, JSON, or OCR images into RAG",
)
async def ingest_knowledge_document(
    payload: DocumentIngestRequest,
    ingestor: DocumentIngestor = Depends(get_document_ingestor),
) -> KnowledgeDocumentResponse:
    return await ingestor.ingest(payload)


@knowledge_router.post(
    "/documents",
    response_model=KnowledgeDocumentResponse,
    summary="Create or deduplicate an AI knowledge document",
)
async def create_knowledge_document(
    payload: KnowledgeDocumentCreate,
    indexer: KnowledgeIndexer = Depends(get_knowledge_indexer),
) -> KnowledgeDocumentResponse:
    return await indexer.index_manual_document(payload)


@knowledge_router.put(
    "/documents/{document_id}",
    response_model=KnowledgeDocumentResponse,
    summary="Update an indexed AI knowledge document (incremental chunk re-embedding)",
)
async def update_knowledge_document(
    document_id: uuid.UUID,
    payload: KnowledgeDocumentUpdate,
    indexer: KnowledgeIndexer = Depends(get_knowledge_indexer),
) -> KnowledgeDocumentResponse:
    return await indexer.update_document(document_id, payload)


@knowledge_router.delete(
    "/documents/{document_id}",
    summary="Delete a knowledge document and deactivate its vector embeddings",
)
async def delete_knowledge_document(
    document_id: uuid.UUID,
    indexer: KnowledgeIndexer = Depends(get_knowledge_indexer),
) -> dict[str, Any]:
    await indexer.delete_document(document_id)
    return {"status": "deleted", "document_id": str(document_id)}


@knowledge_router.post(
    "/search",
    response_model=KnowledgeSearchResponse,
    summary="Semantic & Hybrid pgvector search across Agricom knowledge chunks",
)
async def search_knowledge(
    payload: KnowledgeSearchRequest,
    retriever: KnowledgeRetriever = Depends(get_knowledge_retriever),
    x_company_id: str | None = Header(default=None, alias="X-Company-ID"),
    x_user_role: str | None = Header(default=None, alias="X-User-Role"),
    x_user_permissions: str | None = Header(default=None, alias="X-User-Permissions"),
) -> KnowledgeSearchResponse:
    _apply_caller_rbac(
        payload,
        x_company_id=x_company_id,
        x_user_role=x_user_role,
        x_user_permissions=x_user_permissions,
    )
    return await retriever.search(payload)


@knowledge_router.post(
    "/retrieve-context",
    response_model=RetrieveContextResponse,
    summary="Retrieve ranked, deduplicated, token-budgeted RAG context with citations",
)
async def retrieve_context(
    payload: RetrieveContextRequest,
    retriever: KnowledgeRetriever = Depends(get_knowledge_retriever),
    context_builder: ContextBuilder = Depends(get_context_builder),
    x_company_id: str | None = Header(default=None, alias="X-Company-ID"),
    x_user_role: str | None = Header(default=None, alias="X-User-Role"),
    x_user_permissions: str | None = Header(default=None, alias="X-User-Permissions"),
) -> RetrieveContextResponse:
    _apply_caller_rbac(
        payload,
        x_company_id=x_company_id,
        x_user_role=x_user_role,
        x_user_permissions=x_user_permissions,
    )
    search_resp = await retriever.search(
        KnowledgeSearchRequest(
            query=payload.query,
            top_k=payload.top_k,
            score_threshold=payload.score_threshold,
            hybrid=payload.hybrid,
            filters=payload.filters,
        )
    )
    return context_builder.build(
        query=payload.query,
        hits=search_resp.hits,
        retrieval_latency_ms=search_resp.retrieval_latency_ms,
        max_context_tokens=payload.max_context_tokens,
    )


@knowledge_router.post(
    "/reindex",
    summary="Trigger single, incremental, or full ERP extraction & indexing (or enqueue job)",
)
async def reindex_knowledge(
    payload: ReindexRequest,
    request: Request,
    indexer: KnowledgeIndexer = Depends(get_knowledge_indexer),
    x_company_id: str | None = Header(default=None, alias="X-Company-ID"),
    x_user_id: str | None = Header(default=None, alias="X-User-ID"),
    x_user_role: str | None = Header(default=None, alias="X-User-Role"),
    authorization: str | None = Header(default=None, alias="Authorization"),
) -> dict[str, Any]:
    ctx = _extract_exec_context(
        request,
        payload.company_id,
        x_company_id,
        x_user_id,
        x_user_role,
        authorization,
    )
    return await indexer.reindex(payload, context=ctx)


@knowledge_router.post(
    "/rebuild",
    summary="Rebuild pgvector HNSW/IVFFLAT indexes and optionally re-embed all documents",
)
async def rebuild_knowledge_index(
    payload: RebuildIndexRequest,
    indexer: KnowledgeIndexer = Depends(get_knowledge_indexer),
) -> dict[str, Any]:
    return await indexer.rebuild_index(payload)


@knowledge_router.get(
    "/status",
    response_model=IndexStatusResponse,
    summary="Get AI Knowledge index statistics, latencies, and recent sync status",
)
async def get_knowledge_status(
    indexer: KnowledgeIndexer = Depends(get_knowledge_indexer),
) -> IndexStatusResponse:
    return await indexer.get_status()


@knowledge_router.get(
    "/jobs",
    response_model=list[IndexJobResponse],
    summary="List queued, processing, completed, or dead-letter indexing jobs",
)
async def list_index_jobs(
    status: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    worker: IndexQueueWorker = Depends(get_index_queue_worker),
) -> list[IndexJobResponse]:
    return await worker.list_jobs(status=status, limit=limit)


@knowledge_router.post(
    "/jobs/process",
    summary="Synchronously drain up to N due indexing jobs from the queue",
)
async def process_index_jobs(
    payload: ProcessQueueRequest,
    worker: IndexQueueWorker = Depends(get_index_queue_worker),
) -> dict[str, Any]:
    return await worker.process_pending_batch(limit=payload.limit)


@knowledge_router.post(
    "/jobs/{job_id}/retry-dlq",
    response_model=IndexJobResponse,
    summary="Move a dead-letter indexing job back to queued status",
)
async def retry_dead_letter_job(
    job_id: uuid.UUID,
    worker: IndexQueueWorker = Depends(get_index_queue_worker),
) -> IndexJobResponse:
    return await worker.retry_dead_letter_job(job_id)


@knowledge_router.post(
    "/migrations/upgrade",
    summary="Idempotently enable pgvector extension, ai schema tables, and vector indexes",
)
async def upgrade_ai_schema(
    request: Request,
    index_type: str | None = Query(default=None, pattern="^(hnsw|ivfflat)$"),
) -> dict[str, Any]:
    container = get_container(request)
    runner = AiMigrationRunner(container.database.engine, container.settings)
    res = await runner.upgrade(index_type=index_type)  # type: ignore[arg-type]
    return {
        "applied_versions": res.applied_versions,
        "vector_index_type": res.vector_index_type,
        "dimensions": res.dimensions,
    }


@knowledge_router.post(
    "/events/erp-change",
    response_model=IndexJobResponse,
    summary="Non-blocking ERP mutation webhook that queues automatic incremental re-indexing",
)
async def ingest_erp_change_event(
    payload: ErpChangeEventRequest,
    worker: IndexQueueWorker = Depends(get_index_queue_worker),
) -> IndexJobResponse:
    return await worker.handle_erp_change_event(
        module=payload.module,
        entity_id=payload.entity_id,
        action=payload.action,
        company_id=payload.company_id,
    )


@knowledge_router.get(
    "/metrics",
    summary="Knowledge observability metrics: counts, cache hit rate, latencies & worker health",
)
async def get_knowledge_metrics(
    request: Request,
    indexer: KnowledgeIndexer = Depends(get_knowledge_indexer),
    worker: IndexQueueWorker = Depends(get_index_queue_worker),
    embedding_service: Any = Depends(get_embedding_service),
) -> dict[str, Any]:
    index_status_payload: dict[str, Any]
    try:
        index_status = await indexer.get_status()
        index_status_payload = index_status.model_dump(mode="json")
    except Exception as exc:
        index_status_payload = {
            "status": "unavailable",
            "error": f"{type(exc).__name__}: {exc}",
        }
    db_status: dict[str, Any] = {}
    container = getattr(request.app.state, "container", None)
    if container is not None and hasattr(container, "database"):
        try:
            readiness = await container.database.check_readiness()
            db_status = (
                readiness.model_dump(mode="json")
                if hasattr(readiness, "model_dump")
                else dict(readiness)
            )
        except Exception as exc:
            db_status = {"status": "down", "error": f"{type(exc).__name__}: {exc}"}

    return {
        "index_status": index_status_payload,
        "embedding_telemetry": embedding_service.cache_stats(),
        "worker_health": worker.worker_health(),
        "database": db_status,
    }
