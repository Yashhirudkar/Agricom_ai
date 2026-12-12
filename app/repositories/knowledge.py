"""Async SQLAlchemy repository for `ai` schema knowledge documents, chunks, embeddings, and jobs."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import delete, func, select, update

from app.config.settings import Settings
from app.database.session import DatabaseManager
from app.models.ai_models import (
    DocumentChunk,
    DocumentEmbedding,
    DocumentVersion,
    IndexJob,
    IndexLog,
    KnowledgeDocument,
    KnowledgeSource,
    SyncHistory,
)
from app.models.schemas.knowledge import IndexStatusResponse


def _utcnow() -> datetime:
    return datetime.now(UTC)


@dataclass(slots=True)
class ChunkEmbeddingState:
    chunk_index: int
    chunk_id: uuid.UUID
    chunk_hash: str
    embedding_model: str | None
    dimensions: int | None
    has_active_embedding: bool


@dataclass(slots=True)
class ChunkWriteInput:
    chunk_index: int
    chunk_text: str
    chunk_hash: str
    token_count: int
    char_count: int
    metadata: dict[str, Any]
    vector: list[float] | None
    reembedded: bool


@dataclass(slots=True)
class UpsertDocumentResult:
    document: KnowledgeDocument
    chunk_count: int
    reembedded_chunks: int
    created: bool
    version_incremented: bool


@dataclass(slots=True)
class DocumentUpsertPayload:
    company_id: int | None
    module: str
    entity_type: str
    entity_id: str
    title: str
    raw_text: str
    cleaned_text: str
    content_hash: str
    metadata: dict[str, Any] = field(default_factory=dict)
    relationships: list[dict[str, Any]] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    source_info: dict[str, Any] = field(default_factory=dict)
    source_key: str = "manual"
    source_updated_at: datetime | None = None
    change_summary: str | None = None
    embedding_model: str = "models/gemini-embedding-001"
    dimensions: int = 768
    existing_document_id: uuid.UUID | None = None


class KnowledgeRepository:
    """Persistence adapter for the `ai` schema using async PostgreSQL sessions."""

    def __init__(self, database: DatabaseManager) -> None:
        self._database = database

    async def get_document(self, document_id: uuid.UUID) -> KnowledgeDocument | None:
        async with self._database.session_factory() as session:
            stmt = select(KnowledgeDocument).where(
                KnowledgeDocument.id == document_id,
                KnowledgeDocument.deleted_at.is_(None),
            )
            result = await session.execute(stmt)
            return result.scalar_one_or_none()

    async def find_document_by_entity(
        self,
        *,
        module: str,
        entity_type: str,
        entity_id: str,
        company_id: int | None,
    ) -> KnowledgeDocument | None:
        async with self._database.session_factory() as session:
            stmt = select(KnowledgeDocument).where(
                KnowledgeDocument.module == module,
                KnowledgeDocument.entity_type == entity_type,
                KnowledgeDocument.entity_id == entity_id,
                KnowledgeDocument.deleted_at.is_(None),
            )
            if company_id is None:
                stmt = stmt.where(KnowledgeDocument.company_id.is_(None))
            else:
                stmt = stmt.where(KnowledgeDocument.company_id == company_id)
            result = await session.execute(stmt.limit(1))
            return result.scalar_one_or_none()

    async def find_document_by_content_hash(
        self,
        content_hash: str,
        *,
        company_id: int | None,
        exclude_document_id: uuid.UUID | None = None,
    ) -> KnowledgeDocument | None:
        async with self._database.session_factory() as session:
            stmt = select(KnowledgeDocument).where(
                KnowledgeDocument.content_hash == content_hash,
                KnowledgeDocument.deleted_at.is_(None),
            )
            if company_id is not None:
                stmt = stmt.where(KnowledgeDocument.company_id == company_id)
            if exclude_document_id is not None:
                stmt = stmt.where(KnowledgeDocument.id != exclude_document_id)
            result = await session.execute(stmt.limit(1))
            return result.scalar_one_or_none()

    async def get_chunk_embedding_states(
        self,
        document_id: uuid.UUID,
        *,
        embedding_model: str,
        dimensions: int,
    ) -> dict[int, ChunkEmbeddingState]:
        async with self._database.session_factory() as session:
            chunks_stmt = select(DocumentChunk).where(DocumentChunk.document_id == document_id)
            chunks = (await session.execute(chunks_stmt)).scalars().all()
            if not chunks:
                return {}

            chunk_ids = [c.id for c in chunks]
            emb_stmt = select(DocumentEmbedding).where(
                DocumentEmbedding.chunk_id.in_(chunk_ids),
                DocumentEmbedding.is_active.is_(True),
            )
            embeddings = (await session.execute(emb_stmt)).scalars().all()
            emb_by_chunk: dict[uuid.UUID, list[DocumentEmbedding]] = {}
            for emb in embeddings:
                emb_by_chunk.setdefault(emb.chunk_id, []).append(emb)

            states: dict[int, ChunkEmbeddingState] = {}
            for chunk in chunks:
                matching = next(
                    (
                        e
                        for e in emb_by_chunk.get(chunk.id, [])
                        if e.embedding_model == embedding_model and e.dimensions == dimensions
                    ),
                    None,
                )
                states[chunk.chunk_index] = ChunkEmbeddingState(
                    chunk_index=chunk.chunk_index,
                    chunk_id=chunk.id,
                    chunk_hash=chunk.chunk_hash,
                    embedding_model=matching.embedding_model if matching else None,
                    dimensions=matching.dimensions if matching else None,
                    has_active_embedding=matching is not None,
                )
            return states

    async def upsert_document_with_chunks(
        self,
        payload: DocumentUpsertPayload,
        chunks: list[ChunkWriteInput],
    ) -> UpsertDocumentResult:
        now = _utcnow()
        async with self._database.session_factory() as session:
            source_stmt = select(KnowledgeSource).where(
                KnowledgeSource.source_key == payload.source_key,
                KnowledgeSource.company_id.is_(None)
                if payload.company_id is None
                else KnowledgeSource.company_id == payload.company_id,
            )
            source = (await session.execute(source_stmt.limit(1))).scalar_one_or_none()
            if source is None:
                source = KnowledgeSource(
                    source_key=payload.source_key,
                    module=payload.module,
                    company_id=payload.company_id,
                    sync_mode="incremental",
                    is_active=True,
                )
                session.add(source)
                await session.flush()

            doc: KnowledgeDocument | None = None
            if payload.existing_document_id is not None:
                doc = await session.get(KnowledgeDocument, payload.existing_document_id)

            created = doc is None
            version_incremented = False
            if doc is None:
                doc = KnowledgeDocument(
                    source_id=source.id,
                    company_id=payload.company_id,
                    module=payload.module,
                    entity_type=payload.entity_type,
                    entity_id=payload.entity_id,
                    title=payload.title,
                    raw_text=payload.raw_text,
                    cleaned_text=payload.cleaned_text,
                    content_hash=payload.content_hash,
                    version=1,
                    metadata_json=dict(payload.metadata),
                    relationships_json=list(payload.relationships),
                    tags=list(payload.tags),
                    source_info=dict(payload.source_info),
                    source_updated_at=payload.source_updated_at,
                    index_status="indexed",
                    last_indexed_at=now,
                )
                session.add(doc)
                await session.flush()
                session.add(
                    DocumentVersion(
                        document_id=doc.id,
                        version_number=1,
                        title=doc.title,
                        cleaned_text=doc.cleaned_text,
                        content_hash=doc.content_hash,
                        metadata_json=dict(doc.metadata_json),
                        change_summary=payload.change_summary or "Initial document index",
                    )
                )
                version_incremented = True
            else:
                changed = (
                    doc.content_hash != payload.content_hash
                    or doc.title != payload.title
                    or doc.cleaned_text != payload.cleaned_text
                )
                doc.source_id = source.id
                doc.title = payload.title
                doc.raw_text = payload.raw_text
                doc.cleaned_text = payload.cleaned_text
                doc.content_hash = payload.content_hash
                doc.metadata_json = dict(payload.metadata)
                doc.relationships_json = list(payload.relationships)
                doc.tags = list(payload.tags)
                doc.source_info = dict(payload.source_info)
                doc.source_updated_at = payload.source_updated_at
                doc.index_status = "indexed"
                doc.last_indexed_at = now
                if changed:
                    doc.version += 1
                    version_incremented = True
                    session.add(
                        DocumentVersion(
                            document_id=doc.id,
                            version_number=doc.version,
                            title=doc.title,
                            cleaned_text=doc.cleaned_text,
                            content_hash=doc.content_hash,
                            metadata_json=dict(doc.metadata_json),
                            change_summary=payload.change_summary or "Content updated",
                        )
                    )

            existing_chunks_stmt = select(DocumentChunk).where(
                DocumentChunk.document_id == doc.id
            )
            existing_chunks = {
                c.chunk_index: c
                for c in (await session.execute(existing_chunks_stmt)).scalars().all()
            }

            keep_indices = {c.chunk_index for c in chunks}
            stale_indices = [idx for idx in existing_chunks if idx not in keep_indices]
            if stale_indices:
                await session.execute(
                    delete(DocumentChunk).where(
                        DocumentChunk.document_id == doc.id,
                        DocumentChunk.chunk_index.in_(stale_indices),
                    )
                )

            reembedded = 0
            for item in chunks:
                chunk_row = existing_chunks.get(item.chunk_index)
                if chunk_row is None:
                    chunk_row = DocumentChunk(
                        document_id=doc.id,
                        company_id=payload.company_id,
                        module=payload.module,
                        chunk_index=item.chunk_index,
                        chunk_text=item.chunk_text,
                        chunk_hash=item.chunk_hash,
                        token_count=item.token_count,
                        char_count=item.char_count,
                        metadata_json=dict(item.metadata),
                    )
                    session.add(chunk_row)
                    await session.flush()
                else:
                    chunk_row.chunk_text = item.chunk_text
                    chunk_row.chunk_hash = item.chunk_hash
                    chunk_row.token_count = item.token_count
                    chunk_row.char_count = item.char_count
                    chunk_row.metadata_json = dict(item.metadata)
                    await session.flush()

                if item.vector is not None:
                    await session.execute(
                        delete(DocumentEmbedding).where(
                            DocumentEmbedding.chunk_id == chunk_row.id,
                            DocumentEmbedding.embedding_model == payload.embedding_model,
                            DocumentEmbedding.dimensions == payload.dimensions,
                        )
                    )
                    session.add(
                        DocumentEmbedding(
                            chunk_id=chunk_row.id,
                            document_id=doc.id,
                            company_id=payload.company_id,
                            module=payload.module,
                            embedding_model=payload.embedding_model,
                            dimensions=payload.dimensions,
                            embedding=item.vector,
                            is_active=True,
                        )
                    )
                    if item.reembedded:
                        reembedded += 1

            await session.commit()
            await session.refresh(doc)
            return UpsertDocumentResult(
                document=doc,
                chunk_count=len(chunks),
                reembedded_chunks=reembedded,
                created=created,
                version_incremented=version_incremented,
            )

    async def soft_delete_document(self, document_id: uuid.UUID) -> bool:
        now = _utcnow()
        async with self._database.session_factory() as session:
            doc = await session.get(KnowledgeDocument, document_id)
            if doc is None or doc.deleted_at is not None:
                return False
            doc.deleted_at = now
            doc.index_status = "deleted"
            await session.execute(
                update(DocumentEmbedding)
                .where(DocumentEmbedding.document_id == document_id)
                .values(is_active=False)
            )
            await session.commit()
            return True

    async def prune_missing_erp_documents(
        self,
        *,
        module: str,
        active_entity_ids: set[str],
        company_id: int | None = None,
    ) -> int:
        """Soft-delete active ERP docs absent from NestJS and deactivate vectors."""
        now = _utcnow()
        async with self._database.session_factory() as session:
            stmt = select(KnowledgeDocument).where(
                KnowledgeDocument.module == module,
                KnowledgeDocument.deleted_at.is_(None),
            )
            if company_id is not None:
                stmt = stmt.where(KnowledgeDocument.company_id == company_id)
            docs = list((await session.execute(stmt)).scalars().all())
            stale_ids = [
                d.id
                for d in docs
                if (
                    str((d.source_info or {}).get("source_key") or "").startswith("erp:")
                    or (d.source_info or {}).get("origin") == "erp"
                    or "erp_endpoint" in (d.source_info or {})
                    or (d.metadata_json or {}).get("document_type") == "erp_record"
                )
                and d.entity_id not in active_entity_ids
            ]
            if not stale_ids:
                return 0
            await session.execute(
                update(KnowledgeDocument)
                .where(KnowledgeDocument.id.in_(stale_ids))
                .values(deleted_at=now, index_status="deleted")
            )
            await session.execute(
                update(DocumentEmbedding)
                .where(DocumentEmbedding.document_id.in_(stale_ids))
                .values(is_active=False)
            )
            await session.commit()
            return len(stale_ids)

    async def list_active_documents(
        self,
        *,
        company_id: int | None = None,
        module: str | None = None,
        limit: int = 500,
    ) -> list[KnowledgeDocument]:
        async with self._database.session_factory() as session:
            stmt = select(KnowledgeDocument).where(KnowledgeDocument.deleted_at.is_(None))
            if company_id is not None:
                stmt = stmt.where(KnowledgeDocument.company_id == company_id)
            if module is not None:
                stmt = stmt.where(KnowledgeDocument.module == module)
            stmt = stmt.order_by(KnowledgeDocument.updated_at.desc()).limit(limit)
            return list((await session.execute(stmt)).scalars().all())

    async def create_job(
        self,
        *,
        job_type: str,
        module: str | None = None,
        company_id: int | None = None,
        document_id: uuid.UUID | None = None,
        entity_id: str | None = None,
        payload: dict[str, Any] | None = None,
        max_attempts: int = 3,
    ) -> IndexJob:
        async with self._database.session_factory() as session:
            job = IndexJob(
                job_type=job_type,
                module=module,
                company_id=company_id,
                document_id=document_id,
                entity_id=entity_id,
                status="queued",
                attempts=0,
                max_attempts=max_attempts,
                next_retry_at=_utcnow(),
                payload_json=dict(payload or {}),
            )
            session.add(job)
            await session.commit()
            await session.refresh(job)
            return job

    async def get_job(self, job_id: uuid.UUID) -> IndexJob | None:
        async with self._database.session_factory() as session:
            return await session.get(IndexJob, job_id)

    async def claim_due_jobs(self, *, limit: int = 10) -> list[IndexJob]:
        now = _utcnow()
        async with self._database.session_factory() as session:
            stmt = (
                select(IndexJob)
                .where(
                    IndexJob.status == "queued",
                    IndexJob.next_retry_at <= now,
                )
                .order_by(IndexJob.next_retry_at.asc(), IndexJob.created_at.asc())
                .limit(limit)
            )
            jobs = list((await session.execute(stmt)).scalars().all())
            for job in jobs:
                job.status = "processing"
                job.attempts += 1
                job.started_at = now
            await session.commit()
            for job in jobs:
                await session.refresh(job)
            return jobs

    async def mark_job_completed(self, job_id: uuid.UUID) -> IndexJob | None:
        now = _utcnow()
        async with self._database.session_factory() as session:
            job = await session.get(IndexJob, job_id)
            if job is None:
                return None
            job.status = "completed"
            job.error_message = None
            job.completed_at = now
            await session.commit()
            await session.refresh(job)
            return job

    async def mark_job_failed(
        self,
        job_id: uuid.UUID,
        *,
        error_message: str,
        retry_delay_seconds: float = 10.0,
    ) -> IndexJob | None:
        now = _utcnow()
        async with self._database.session_factory() as session:
            job = await session.get(IndexJob, job_id)
            if job is None:
                return None
            job.error_message = error_message[:2000]
            if job.attempts >= job.max_attempts:
                job.status = "dead_letter"
                job.completed_at = now
            else:
                job.status = "queued"
                job.next_retry_at = now + timedelta(seconds=retry_delay_seconds)
            await session.commit()
            await session.refresh(job)
            return job

    async def requeue_dead_letter_job(self, job_id: uuid.UUID) -> IndexJob | None:
        async with self._database.session_factory() as session:
            job = await session.get(IndexJob, job_id)
            if job is None or job.status != "dead_letter":
                return None
            job.status = "queued"
            job.attempts = 0
            job.error_message = None
            job.completed_at = None
            job.next_retry_at = _utcnow()
            await session.commit()
            await session.refresh(job)
            return job

    async def list_jobs(
        self,
        *,
        status: str | None = None,
        limit: int = 50,
    ) -> list[IndexJob]:
        async with self._database.session_factory() as session:
            stmt = select(IndexJob).order_by(IndexJob.created_at.desc()).limit(limit)
            if status:
                stmt = stmt.where(IndexJob.status == status)
            return list((await session.execute(stmt)).scalars().all())

    async def record_index_log(
        self,
        *,
        operation: str,
        status: str,
        job_id: uuid.UUID | None = None,
        document_id: uuid.UUID | None = None,
        company_id: int | None = None,
        embedding_latency_ms: float | None = None,
        index_latency_ms: float | None = None,
        retrieval_latency_ms: float | None = None,
        chunks_processed: int = 0,
        tokens_used: int = 0,
        similarity_score: float | None = None,
        detail: str | None = None,
    ) -> None:
        async with self._database.session_factory() as session:
            session.add(
                IndexLog(
                    job_id=job_id,
                    document_id=document_id,
                    company_id=company_id,
                    operation=operation,
                    status=status,
                    embedding_latency_ms=embedding_latency_ms,
                    index_latency_ms=index_latency_ms,
                    retrieval_latency_ms=retrieval_latency_ms,
                    chunks_processed=chunks_processed,
                    tokens_used=tokens_used,
                    similarity_score=similarity_score,
                    detail=detail,
                )
            )
            await session.commit()

    async def record_sync_history(
        self,
        *,
        module: str,
        company_id: int | None,
        sync_type: str,
        status: str,
        records_fetched: int,
        documents_created: int,
        documents_updated: int,
        documents_skipped: int,
        documents_failed: int,
        started_at: datetime,
    ) -> SyncHistory:
        async with self._database.session_factory() as session:
            row = SyncHistory(
                module=module,
                company_id=company_id,
                sync_type=sync_type,
                status=status,
                records_fetched=records_fetched,
                documents_created=documents_created,
                documents_updated=documents_updated,
                documents_skipped=documents_skipped,
                documents_failed=documents_failed,
                started_at=started_at,
                completed_at=_utcnow(),
            )
            session.add(row)
            await session.commit()
            await session.refresh(row)
            return row

    async def get_status_summary(self, settings: Settings) -> IndexStatusResponse:
        async with self._database.session_factory() as session:
            total_docs = (
                await session.execute(
                    select(func.count())
                    .select_from(KnowledgeDocument)
                    .where(KnowledgeDocument.deleted_at.is_(None))
                )
            ).scalar_one()
            indexed_docs = (
                await session.execute(
                    select(func.count())
                    .select_from(KnowledgeDocument)
                    .where(
                        KnowledgeDocument.deleted_at.is_(None),
                        KnowledgeDocument.index_status == "indexed",
                    )
                )
            ).scalar_one()
            total_chunks = (
                await session.execute(select(func.count()).select_from(DocumentChunk))
            ).scalar_one()
            active_embeddings = (
                await session.execute(
                    select(func.count())
                    .select_from(DocumentEmbedding)
                    .where(DocumentEmbedding.is_active.is_(True))
                )
            ).scalar_one()
            queued_jobs = (
                await session.execute(
                    select(func.count())
                    .select_from(IndexJob)
                    .where(IndexJob.status == "queued")
                )
            ).scalar_one()
            dead_letter_jobs = (
                await session.execute(
                    select(func.count())
                    .select_from(IndexJob)
                    .where(IndexJob.status == "dead_letter")
                )
            ).scalar_one()

            mod_rows = (
                await session.execute(
                    select(KnowledgeDocument.module, func.count())
                    .where(KnowledgeDocument.deleted_at.is_(None))
                    .group_by(KnowledgeDocument.module)
                )
            ).all()
            documents_by_module = {str(mod): int(cnt) for mod, cnt in mod_rows}

            avg_row = (
                await session.execute(
                    select(
                        func.avg(IndexLog.embedding_latency_ms),
                        func.avg(IndexLog.retrieval_latency_ms),
                        func.avg(IndexLog.index_latency_ms),
                        func.avg(IndexLog.similarity_score),
                    )
                )
            ).one()

            sync_rows = (
                (
                    await session.execute(
                        select(SyncHistory)
                        .order_by(SyncHistory.started_at.desc())
                        .limit(10)
                    )
                )
                .scalars()
                .all()
            )
            recent_syncs = [
                {
                    "id": str(s.id),
                    "module": s.module,
                    "company_id": s.company_id,
                    "sync_type": s.sync_type,
                    "status": s.status,
                    "records_fetched": s.records_fetched,
                    "documents_created": s.documents_created,
                    "documents_updated": s.documents_updated,
                    "documents_skipped": s.documents_skipped,
                    "documents_failed": s.documents_failed,
                    "started_at": s.started_at.isoformat(),
                }
                for s in sync_rows
            ]

            return IndexStatusResponse(
                vector_index_type=settings.vector_index_type,
                vector_dimensions=settings.vector_dimensions,
                embedding_model=settings.gemini_embedding_model,
                total_documents=int(total_docs or 0),
                indexed_documents=int(indexed_docs or 0),
                total_chunks=int(total_chunks or 0),
                active_embeddings=int(active_embeddings or 0),
                queued_jobs=int(queued_jobs or 0),
                dead_letter_jobs=int(dead_letter_jobs or 0),
                documents_by_module=documents_by_module,
                avg_embedding_latency_ms=(
                    round(float(avg_row[0]), 2) if avg_row[0] is not None else None
                ),
                avg_retrieval_latency_ms=(
                    round(float(avg_row[1]), 2) if avg_row[1] is not None else None
                ),
                avg_index_latency_ms=(
                    round(float(avg_row[2]), 2) if avg_row[2] is not None else None
                ),
                avg_similarity_score=(
                    round(float(avg_row[3]), 4) if avg_row[3] is not None else None
                ),
                recent_syncs=recent_syncs,
            )
