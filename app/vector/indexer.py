"""Knowledge indexer orchestrating processing, chunking, incremental embeddings, and rebuilds."""

from __future__ import annotations

import time
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any

from app.config.settings import Settings
from app.core.exceptions import NotFoundError, ValidationAppError
from app.core.logging import get_logger, log_ai_event
from app.database.migrations import AiMigrationRunner
from app.database.session import DatabaseManager
from app.embeddings.service import GeminiEmbeddingService
from app.models.schemas.knowledge import (
    ExtractedKnowledgeDocument,
    IndexStatusResponse,
    KnowledgeDocumentCreate,
    KnowledgeDocumentResponse,
    KnowledgeDocumentUpdate,
    RebuildIndexRequest,
    ReindexRequest,
)
from app.rag.chunker import ChunkPiece, RecursiveTextChunker
from app.rag.extractors import KnowledgeExtractorRegistry
from app.rag.processor import DocumentProcessor
from app.repositories.knowledge import (
    ChunkEmbeddingState,
    ChunkWriteInput,
    DocumentUpsertPayload,
    KnowledgeRepository,
)
from app.services.nestjs_client import NestJsClient
from app.tools.permissions import ToolExecutionContext

logger = get_logger("agricom.ai.indexer")


class KnowledgeIndexer:
    """Handles single, incremental, full, delete, and index-rebuild lifecycle operations."""

    def __init__(
        self,
        *,
        settings: Settings,
        database: DatabaseManager,
        repository: KnowledgeRepository,
        embedding_service: GeminiEmbeddingService,
        nestjs_client: NestJsClient,
        processor: DocumentProcessor | None = None,
        chunker: RecursiveTextChunker | None = None,
        index_rebuilder: Callable[[str], Awaitable[dict[str, Any]]] | None = None,
        metadata_registry: Any | None = None,
    ) -> None:
        self._settings = settings
        self._database = database
        self._repo = repository
        self._embeddings = embedding_service
        self._nestjs = nestjs_client
        self._processor = processor or DocumentProcessor()
        self._chunker = chunker or RecursiveTextChunker(
            chunk_size=settings.rag_chunk_size,
            chunk_overlap=settings.rag_chunk_overlap,
        )
        self._index_rebuilder = index_rebuilder
        self._metadata_registry = metadata_registry

    async def _embed_and_prepare_chunks(
        self,
        *,
        pieces: list[ChunkPiece],
        existing_states: dict[int, ChunkEmbeddingState],
        force_reembed: bool,
    ) -> tuple[list[ChunkWriteInput], int, float, int]:
        to_embed_pos: list[int] = []
        to_embed_texts: list[str] = []

        for idx, piece in enumerate(pieces):
            state = existing_states.get(piece.chunk_index)
            needs_embed = force_reembed or state is None or self._embeddings.needs_reembedding(
                existing_chunk_hash=state.chunk_hash if state else None,
                new_chunk_hash=piece.chunk_hash,
                existing_model=state.embedding_model if state else None,
                existing_dimensions=state.dimensions if state else None,
                has_active_embedding=state.has_active_embedding if state else False,
            )
            if needs_embed:
                to_embed_pos.append(idx)
                to_embed_texts.append(piece.chunk_text)

        vectors_by_pos: dict[int, list[float]] = {}
        embedding_latency_ms = 0.0
        tokens_used = 0
        if to_embed_texts:
            batch_res = await self._embeddings.embed_texts(
                to_embed_texts,
                task_type="RETRIEVAL_DOCUMENT",
            )
            embedding_latency_ms = batch_res.latency_ms
            tokens_used = batch_res.tokens_estimated
            for pos, vec in zip(to_embed_pos, batch_res.vectors, strict=True):
                vectors_by_pos[pos] = vec

        chunk_inputs: list[ChunkWriteInput] = []
        for idx, piece in enumerate(pieces):
            vec = vectors_by_pos.get(idx)
            chunk_inputs.append(
                ChunkWriteInput(
                    chunk_index=piece.chunk_index,
                    chunk_text=piece.chunk_text,
                    chunk_hash=piece.chunk_hash,
                    token_count=piece.token_count,
                    char_count=piece.char_count,
                    metadata=piece.metadata,
                    vector=vec,
                    reembedded=vec is not None,
                )
            )
        return chunk_inputs, len(vectors_by_pos), embedding_latency_ms, tokens_used

    async def _upsert_core(
        self,
        *,
        company_id: int | None,
        module: str,
        entity_type: str,
        entity_id: str,
        title: str,
        raw_text: str,
        metadata: dict[str, Any],
        relationships: list[dict[str, Any]],
        tags: list[str],
        source_info: dict[str, Any],
        source_key: str,
        source_updated_at: datetime | None,
        change_summary: str | None = None,
        existing_doc_id: uuid.UUID | None = None,
        force_reembed: bool = False,
    ) -> tuple[KnowledgeDocumentResponse, str]:
        started = time.perf_counter()
        normalized_tags = sorted({str(t).strip().lower() for t in tags if str(t).strip()})
        processed = self._processor.process(
            title=title,
            raw_text=raw_text,
            metadata=metadata,
            tags=normalized_tags,
        )
        if not processed.cleaned_text:
            raise ValidationAppError(
                "Document has no indexable text after HTML cleaning.",
                error_code="EMPTY_PROCESSED_DOCUMENT",
            )

        existing_entity_doc = (
            await self._repo.get_document(existing_doc_id)
            if existing_doc_id is not None
            else await self._repo.find_document_by_entity(
                module=module,
                entity_type=entity_type,
                entity_id=entity_id,
                company_id=company_id,
            )
        )

        # Duplicate check across identical entities or different entities with identical content
        if existing_entity_doc is None:
            dup_doc = await self._repo.find_document_by_content_hash(
                processed.content_hash,
                company_id=company_id,
            )
            if dup_doc is not None and not force_reembed:
                existing_states = await self._repo.get_chunk_embedding_states(
                    dup_doc.id,
                    embedding_model=self._embeddings.model_name,
                    dimensions=self._embeddings.dimensions,
                )
                return (
                    KnowledgeDocumentResponse(
                        id=dup_doc.id,
                        company_id=dup_doc.company_id,
                        module=dup_doc.module,
                        entity_type=dup_doc.entity_type,
                        entity_id=dup_doc.entity_id,
                        title=dup_doc.title,
                        content_hash=dup_doc.content_hash,
                        version=dup_doc.version,
                        index_status=dup_doc.index_status,
                        tags=list(dup_doc.tags or []),
                        metadata=dict(dup_doc.metadata_json or {}),
                        relationships=list(dup_doc.relationships_json or []),
                        chunk_count=len(existing_states),
                        duplicate_detected=True,
                        reembedded_chunks=0,
                        last_indexed_at=dup_doc.last_indexed_at,
                    ),
                    "skipped",
                )

        existing_states: dict[int, ChunkEmbeddingState] = {}
        if existing_entity_doc is not None:
            existing_states = await self._repo.get_chunk_embedding_states(
                existing_entity_doc.id,
                embedding_model=self._embeddings.model_name,
                dimensions=self._embeddings.dimensions,
            )
            unchanged = (
                existing_entity_doc.content_hash == processed.content_hash
                and not force_reembed
                and bool(existing_states)
                and all(s.has_active_embedding for s in existing_states.values())
            )
            if unchanged:
                await self._repo.record_index_log(
                    operation="index_document",
                    status="skipped_duplicate",
                    document_id=existing_entity_doc.id,
                    company_id=existing_entity_doc.company_id,
                    index_latency_ms=round((time.perf_counter() - started) * 1000, 2),
                    chunks_processed=len(existing_states),
                    detail="Unchanged content_hash; existing embeddings reused.",
                )
                return (
                    KnowledgeDocumentResponse(
                        id=existing_entity_doc.id,
                        company_id=existing_entity_doc.company_id,
                        module=existing_entity_doc.module,
                        entity_type=existing_entity_doc.entity_type,
                        entity_id=existing_entity_doc.entity_id,
                        title=existing_entity_doc.title,
                        content_hash=existing_entity_doc.content_hash,
                        version=existing_entity_doc.version,
                        index_status=existing_entity_doc.index_status,
                        tags=list(existing_entity_doc.tags or []),
                        metadata=dict(existing_entity_doc.metadata_json or {}),
                        relationships=list(existing_entity_doc.relationships_json or []),
                        chunk_count=len(existing_states),
                        duplicate_detected=True,
                        reembedded_chunks=0,
                        last_indexed_at=existing_entity_doc.last_indexed_at,
                    ),
                    "skipped",
                )

        canonical_parent_ref = f"{module}:{entity_type}:{entity_id}"
        pieces = self._chunker.chunk(
            text=processed.cleaned_text,
            parent_document_id=canonical_parent_ref,
            parent_title=title.strip(),
            module=module,
            entity_type=entity_type,
            entity_id=entity_id,
            company_id=company_id,
            tags=normalized_tags,
            parent_metadata=metadata,
        )

        chunk_inputs, reembedded_count, emb_ms, tokens_used = (
            await self._embed_and_prepare_chunks(
                pieces=pieces,
                existing_states=existing_states,
                force_reembed=force_reembed,
            )
        )

        upsert_res = await self._repo.upsert_document_with_chunks(
            DocumentUpsertPayload(
                company_id=company_id,
                module=module,
                entity_type=entity_type,
                entity_id=entity_id,
                title=title.strip(),
                raw_text=processed.raw_text,
                cleaned_text=processed.cleaned_text,
                content_hash=processed.content_hash,
                metadata=metadata,
                relationships=relationships,
                tags=normalized_tags,
                source_info=source_info,
                source_key=source_key,
                source_updated_at=source_updated_at,
                change_summary=change_summary,
                embedding_model=self._embeddings.model_name,
                dimensions=self._embeddings.dimensions,
                existing_document_id=existing_entity_doc.id if existing_entity_doc else None,
            ),
            chunk_inputs,
        )

        total_ms = round((time.perf_counter() - started) * 1000, 2)
        await self._repo.record_index_log(
            operation="index_document",
            status="success",
            document_id=upsert_res.document.id,
            company_id=company_id,
            embedding_latency_ms=emb_ms,
            index_latency_ms=total_ms,
            chunks_processed=upsert_res.chunk_count,
            tokens_used=tokens_used,
            detail=f"version={upsert_res.document.version}; reembedded={reembedded_count}",
        )
        log_ai_event(
            event_name="knowledge.document.indexed",
            category="indexing",
            status="success",
            duration_ms=total_ms,
            metadata={
                "document_id": str(upsert_res.document.id),
                "module": module,
                "entity_type": entity_type,
                "entity_id": entity_id,
                "version": upsert_res.document.version,
                "chunks": upsert_res.chunk_count,
                "reembedded_chunks": reembedded_count,
                "embedding_latency_ms": emb_ms,
            },
        )
        action = "created" if upsert_res.created else "updated"
        doc = upsert_res.document
        return (
            KnowledgeDocumentResponse(
                id=doc.id,
                company_id=doc.company_id,
                module=doc.module,
                entity_type=doc.entity_type,
                entity_id=doc.entity_id,
                title=doc.title,
                content_hash=doc.content_hash,
                version=doc.version,
                index_status=doc.index_status,
                tags=list(doc.tags or []),
                metadata=dict(doc.metadata_json or {}),
                relationships=list(doc.relationships_json or []),
                chunk_count=upsert_res.chunk_count,
                duplicate_detected=False,
                reembedded_chunks=reembedded_count,
                last_indexed_at=doc.last_indexed_at,
            ),
            action,
        )

    async def index_manual_document(
        self,
        request: KnowledgeDocumentCreate,
    ) -> KnowledgeDocumentResponse:
        res, _ = await self._upsert_core(
            company_id=request.company_id,
            module=request.module.strip().lower(),
            entity_type=request.entity_type.strip().lower(),
            entity_id=request.entity_id.strip(),
            title=request.title,
            raw_text=request.content,
            metadata=request.metadata,
            relationships=request.relationships,
            tags=request.tags,
            source_info={"origin": "api", "source_key": request.source_key or "manual"},
            source_key=request.source_key or "manual",
            source_updated_at=request.source_updated_at,
        )
        return res

    async def update_document(
        self,
        document_id: uuid.UUID,
        request: KnowledgeDocumentUpdate,
    ) -> KnowledgeDocumentResponse:
        existing = await self._repo.get_document(document_id)
        if existing is None:
            raise NotFoundError(
                f"Knowledge document {document_id} was not found.",
                error_code="KNOWLEDGE_DOCUMENT_NOT_FOUND",
            )

        res, _ = await self._upsert_core(
            company_id=existing.company_id,
            module=existing.module,
            entity_type=existing.entity_type,
            entity_id=existing.entity_id,
            title=request.title if request.title is not None else existing.title,
            raw_text=request.content if request.content is not None else existing.raw_text,
            metadata=(
                request.metadata if request.metadata is not None else dict(existing.metadata_json)
            ),
            relationships=(
                request.relationships
                if request.relationships is not None
                else list(existing.relationships_json)
            ),
            tags=request.tags if request.tags is not None else list(existing.tags),
            source_info=dict(existing.source_info or {}),
            source_key=str((existing.source_info or {}).get("source_key") or "manual"),
            source_updated_at=datetime.now(UTC),
            change_summary=request.change_summary,
            existing_doc_id=existing.id,
        )
        return res

    async def delete_document(self, document_id: uuid.UUID) -> bool:
        deleted = await self._repo.soft_delete_document(document_id)
        if not deleted:
            raise NotFoundError(
                f"Knowledge document {document_id} was not found.",
                error_code="KNOWLEDGE_DOCUMENT_NOT_FOUND",
            )
        await self._repo.record_index_log(
            operation="delete_document",
            status="success",
            document_id=document_id,
            detail="Soft-deleted document and deactivated vector embeddings.",
        )
        return True

    async def index_extracted_document(
        self,
        extracted: ExtractedKnowledgeDocument,
        *,
        force_reembed: bool = False,
    ) -> tuple[KnowledgeDocumentResponse, str]:
        source_key = f"erp:{extracted.module}"
        merged_source_info = {
            **dict(extracted.source_info or {}),
            "origin": "erp",
            "source_key": source_key,
        }
        return await self._upsert_core(
            company_id=extracted.company_id,
            module=extracted.module,
            entity_type=extracted.entity_type,
            entity_id=extracted.entity_id,
            title=extracted.title,
            raw_text=extracted.natural_text,
            metadata=extracted.metadata,
            relationships=extracted.relationships,
            tags=extracted.tags,
            source_info=merged_source_info,
            source_key=source_key,
            source_updated_at=extracted.source_updated_at,
            force_reembed=force_reembed,
        )

    async def reindex(
        self,
        request: ReindexRequest,
        *,
        context: ToolExecutionContext | None = None,
    ) -> dict[str, Any]:
        """Run single, incremental, or full ERP indexing (or enqueue background job)."""
        if request.enqueue_only:
            job = await self._repo.create_job(
                job_type=request.mode,
                module=request.module,
                company_id=request.company_id or (context.company_id if context else None),
                document_id=request.document_id,
                payload={"limit": request.limit},
            )
            return {
                "status": "queued",
                "mode": request.mode,
                "job_id": str(job.id),
                "queued_at": job.created_at.isoformat(),
            }

        if request.mode == "single":
            if request.document_id is None:
                raise ValidationAppError(
                    "document_id is required when mode='single'.",
                    error_code="REINDEX_DOCUMENT_ID_REQUIRED",
                )
            existing = await self._repo.get_document(request.document_id)
            if existing is None:
                raise NotFoundError(
                    f"Knowledge document {request.document_id} not found.",
                    error_code="KNOWLEDGE_DOCUMENT_NOT_FOUND",
                )
            doc_resp, action = await self._upsert_core(
                company_id=existing.company_id,
                module=existing.module,
                entity_type=existing.entity_type,
                entity_id=existing.entity_id,
                title=existing.title,
                raw_text=existing.raw_text,
                metadata=dict(existing.metadata_json or {}),
                relationships=list(existing.relationships_json or []),
                tags=list(existing.tags or []),
                source_info=dict(existing.source_info or {}),
                source_key=str((existing.source_info or {}).get("source_key") or "manual"),
                source_updated_at=existing.source_updated_at,
                change_summary="Single document reindex",
                existing_doc_id=existing.id,
                force_reembed=True,
            )
            return {
                "status": "completed",
                "mode": "single",
                "action": action,
                "document": doc_resp.model_dump(mode="json"),
            }

        target_company_id = request.company_id or (context.company_id if context else None)
        modules = await self._resolve_modules_for_reindex(request.module, context=context)
        exec_ctx = context or ToolExecutionContext(company_id=target_company_id)
        force_reembed = request.mode == "full"

        summary: dict[str, Any] = {
            "status": "completed",
            "mode": request.mode,
            "modules_processed": [],
            "records_fetched": 0,
            "created": 0,
            "updated": 0,
            "skipped": 0,
            "deleted": 0,
            "failed": 0,
        }
        for mod in modules:
            sync_started = datetime.now(UTC)
            mod_created = mod_updated = mod_skipped = mod_deleted = mod_failed = 0
            fetched_docs: list[ExtractedKnowledgeDocument] = []
            try:
                fetched_docs = await KnowledgeExtractorRegistry.fetch_and_extract(
                    module=mod,
                    nestjs_client=self._nestjs,
                    context=exec_ctx,
                    limit=request.limit,
                    metadata_registry=self._metadata_registry,
                )
                for extracted in fetched_docs:
                    try:
                        _, action = await self.index_extracted_document(
                            extracted,
                            force_reembed=force_reembed,
                        )
                        if action == "created":
                            mod_created += 1
                        elif action == "updated":
                            mod_updated += 1
                        else:
                            mod_skipped += 1
                    except Exception as exc:
                        mod_failed += 1
                        logger.warning(
                            "reindex_entity_failed",
                            module=mod,
                            entity_id=extracted.entity_id,
                            error=str(exc),
                        )
                if len(fetched_docs) < request.limit and hasattr(
                    self._repo, "prune_missing_erp_documents"
                ):
                    active_ids = {doc.entity_id for doc in fetched_docs}
                    mod_deleted = await self._repo.prune_missing_erp_documents(
                        module=mod,
                        active_entity_ids=active_ids,
                        company_id=target_company_id,
                    )
                sync_status = "completed" if mod_failed == 0 else "partial"
            except Exception as exc:
                mod_failed += 1
                sync_status = "failed"
                logger.warning("reindex_module_failed", module=mod, error=str(exc))

            await self._repo.record_sync_history(
                module=mod,
                company_id=target_company_id,
                sync_type=request.mode,
                status=sync_status,
                records_fetched=len(fetched_docs),
                documents_created=mod_created,
                documents_updated=mod_updated,
                documents_skipped=mod_skipped,
                documents_failed=mod_failed,
                started_at=sync_started,
            )
            summary["modules_processed"].append(mod)
            summary["records_fetched"] += len(fetched_docs)
            summary["created"] += mod_created
            summary["updated"] += mod_updated
            summary["skipped"] += mod_skipped
            summary["deleted"] += mod_deleted
            summary["failed"] += mod_failed

        return summary

    async def _resolve_modules_for_reindex(
        self,
        explicit_module: str | None,
        *,
        context: ToolExecutionContext | None,
    ) -> list[str]:
        if explicit_module:
            return [explicit_module]
        modules = list(KnowledgeExtractorRegistry.supported_modules())
        if self._metadata_registry is None:
            return modules
        try:
            await self._metadata_registry.ensure_loaded(context)
            graph = getattr(self._metadata_registry, "graph", None)
            entities = getattr(graph, "entities", {}) or {}
            known = set(modules)
            for ent_key, ent_meta in entities.items():
                canonical = str(getattr(ent_meta, "name", "") or ent_key)
                norm = str(ent_key).strip().lower()
                if (
                    norm
                    and norm not in known
                    and (
                        self._metadata_registry.select_list_endpoint(canonical)
                        or self._metadata_registry.select_list_endpoint(ent_key)
                    )
                ):
                    known.add(norm)
                    modules.append(norm)
        except Exception as exc:
            logger.debug("metadata_module_discovery_skipped", error=str(exc))
        return modules

    async def rebuild_index(self, request: RebuildIndexRequest) -> dict[str, Any]:
        """Rebuild pgvector HNSW/IVFFLAT index and optionally re-embed all active documents."""
        started = time.perf_counter()
        target_index = request.index_type or self._settings.vector_index_type
        if self._index_rebuilder is not None:
            ddl_result = await self._index_rebuilder(target_index)
        else:
            runner = AiMigrationRunner(self._database.engine, self._settings)
            rebuilt_type = await runner.rebuild_vector_index(index_type=target_index)
            ddl_result = {
                "vector_index_type": rebuilt_type,
                "vector_dimensions": self._settings.vector_dimensions,
                "status": "rebuilt",
            }

        reembedded_docs = 0
        if request.reembed_all:
            active_docs = await self._repo.list_active_documents(company_id=request.company_id)
            for doc in active_docs:
                await self._upsert_core(
                    company_id=doc.company_id,
                    module=doc.module,
                    entity_type=doc.entity_type,
                    entity_id=doc.entity_id,
                    title=doc.title,
                    raw_text=doc.raw_text,
                    metadata=dict(doc.metadata_json or {}),
                    relationships=list(doc.relationships_json or []),
                    tags=list(doc.tags or []),
                    source_info=dict(doc.source_info or {}),
                    source_key=str((doc.source_info or {}).get("source_key") or "manual"),
                    source_updated_at=doc.source_updated_at,
                    change_summary="Full index rebuild",
                    existing_doc_id=doc.id,
                    force_reembed=True,
                )
                reembedded_docs += 1

        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        await self._repo.record_index_log(
            operation="rebuild_index",
            status="success",
            company_id=request.company_id,
            index_latency_ms=latency_ms,
            chunks_processed=reembedded_docs,
            detail=f"index_type={target_index}; reembed_all={request.reembed_all}",
        )
        return {
            **ddl_result,
            "reembedded_documents": reembedded_docs,
            "latency_ms": latency_ms,
        }

    async def get_status(self) -> IndexStatusResponse:
        return await self._repo.get_status_summary(self._settings)
