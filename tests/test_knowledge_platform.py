"""Comprehensive Unit, Integration, and Performance Tests for Phase 5+6+7 Knowledge Platform.

Strictly mocks Gemini API calls and PostgreSQL/pgvector sessions (zero live external calls).
"""

from __future__ import annotations

import hashlib
import math
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest
from app.config.settings import Settings
from app.database.migrations import AiMigrationRunner
from app.main import create_app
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
from app.models.schemas.knowledge import (
    IndexStatusResponse,
    KnowledgeSearchHit,
    RetrievalFilters,
)
from app.rag.chunker import RecursiveTextChunker
from app.rag.context_builder import ContextBuilder
from app.rag.extractors import KnowledgeExtractorRegistry
from app.rag.processor import DocumentProcessor
from app.rag.retriever import KnowledgeRetriever
from app.repositories.knowledge import (
    ChunkEmbeddingState,
    ChunkWriteInput,
    DocumentUpsertPayload,
    UpsertDocumentResult,
)
from app.vector.indexer import KnowledgeIndexer
from app.vector.queue_worker import IndexQueueWorker
from httpx import ASGITransport, AsyncClient

TEST_HEADERS = {"X-API-Key": "test-api-key-123"}


# ---------------------------------------------------------------------------
# Deterministic Mock Gemini Embedder & In-Memory pgvector-Compatible Backend
# ---------------------------------------------------------------------------


def _deterministic_vector(text: str, dim: int = 16) -> list[float]:
    """Build deterministic unit semantic vectors so domain keywords cluster accurately."""
    buckets = [0.0] * dim
    tokens = [t.strip(".,:;!?()[]{}\"'").lower() for t in text.split() if t.strip()]
    if not tokens:
        buckets[0] = 1.0
        return buckets
    for tok in tokens:
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        slot = digest[0] % dim
        sign = 1.0 if (digest[1] % 2 == 0) else -1.0
        buckets[slot] += sign * (1.0 + (digest[2] / 255.0))
    norm = math.sqrt(sum(v * v for v in buckets)) or 1.0
    return [round(v / norm, 6) for v in buckets]


def _cosine_sim(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return max(0.0, min(1.0, dot / (na * nb)))


@dataclass
class _MemDoc:
    id: uuid.UUID
    company_id: int | None
    module: str
    entity_type: str
    entity_id: str
    title: str
    raw_text: str
    cleaned_text: str
    content_hash: str
    version: int = 1
    metadata_json: dict[str, Any] = field(default_factory=dict)
    relationships_json: list[dict[str, Any]] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    source_info: dict[str, Any] = field(default_factory=dict)
    source_updated_at: datetime | None = None
    index_status: str = "indexed"
    last_indexed_at: datetime | None = None
    deleted_at: datetime | None = None
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass
class _MemChunk:
    id: uuid.UUID
    document_id: uuid.UUID
    chunk_index: int
    chunk_text: str
    chunk_hash: str
    token_count: int
    char_count: int
    metadata_json: dict[str, Any]


@dataclass
class _MemEmbedding:
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    embedding_model: str
    dimensions: int
    vector: list[float]
    is_active: bool = True


@dataclass
class _MemJob:
    id: uuid.UUID
    job_type: str
    module: str | None
    company_id: int | None
    document_id: uuid.UUID | None
    entity_id: str | None
    status: str = "queued"
    attempts: int = 0
    max_attempts: int = 3
    next_retry_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    payload_json: dict[str, Any] = field(default_factory=dict)
    error_message: str | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))


class InMemoryKnowledgeRepo:
    """In-memory async KnowledgeRepository substitute mirroring PostgreSQL behavior."""

    def __init__(self) -> None:
        self.docs: dict[uuid.UUID, _MemDoc] = {}
        self.versions: dict[uuid.UUID, list[dict[str, Any]]] = {}
        self.chunks: dict[uuid.UUID, dict[int, _MemChunk]] = {}
        self.embeddings: dict[uuid.UUID, _MemEmbedding] = {}
        self.jobs: dict[uuid.UUID, _MemJob] = {}
        self.logs: list[dict[str, Any]] = []
        self.syncs: list[dict[str, Any]] = []

    async def get_document(self, document_id: uuid.UUID) -> _MemDoc | None:
        doc = self.docs.get(document_id)
        return doc if doc and doc.deleted_at is None else None

    async def find_document_by_entity(
        self, *, module: str, entity_type: str, entity_id: str, company_id: int | None
    ) -> _MemDoc | None:
        for doc in self.docs.values():
            if (
                doc.deleted_at is None
                and doc.module == module
                and doc.entity_type == entity_type
                and doc.entity_id == entity_id
                and doc.company_id == company_id
            ):
                return doc
        return None

    async def find_document_by_content_hash(
        self,
        content_hash: str,
        *,
        company_id: int | None,
        exclude_document_id: uuid.UUID | None = None,
    ) -> _MemDoc | None:
        for doc in self.docs.values():
            if doc.deleted_at is not None:
                continue
            if exclude_document_id and doc.id == exclude_document_id:
                continue
            if company_id is not None and doc.company_id != company_id:
                continue
            if doc.content_hash == content_hash:
                return doc
        return None

    async def get_chunk_embedding_states(
        self, document_id: uuid.UUID, *, embedding_model: str, dimensions: int
    ) -> dict[int, ChunkEmbeddingState]:
        doc_chunks = self.chunks.get(document_id, {})
        states: dict[int, ChunkEmbeddingState] = {}
        for idx, ch in doc_chunks.items():
            emb = self.embeddings.get(ch.id)
            matches = (
                emb is not None
                and emb.is_active
                and emb.embedding_model == embedding_model
                and emb.dimensions == dimensions
            )
            states[idx] = ChunkEmbeddingState(
                chunk_index=idx,
                chunk_id=ch.id,
                chunk_hash=ch.chunk_hash,
                embedding_model=emb.embedding_model if matches else None,
                dimensions=emb.dimensions if matches else None,
                has_active_embedding=matches,
            )
        return states

    async def upsert_document_with_chunks(
        self, payload: DocumentUpsertPayload, chunks: list[ChunkWriteInput]
    ) -> UpsertDocumentResult:
        now = datetime.now(UTC)
        doc = self.docs.get(payload.existing_document_id) if payload.existing_document_id else None
        created = doc is None
        version_incremented = False
        if doc is None:
            doc = _MemDoc(
                id=uuid.uuid4(),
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
                updated_at=now,
            )
            self.docs[doc.id] = doc
            self.versions.setdefault(doc.id, []).append(
                {"version": 1, "hash": doc.content_hash, "summary": payload.change_summary}
            )
            version_incremented = True
        else:
            changed = doc.content_hash != payload.content_hash or doc.title != payload.title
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
            doc.updated_at = now
            if changed:
                doc.version += 1
                version_incremented = True
                self.versions.setdefault(doc.id, []).append(
                    {"version": doc.version, "hash": doc.content_hash}
                )

        doc_chunks = self.chunks.setdefault(doc.id, {})
        keep = {c.chunk_index for c in chunks}
        for stale_idx in [i for i in doc_chunks if i not in keep]:
            removed = doc_chunks.pop(stale_idx)
            self.embeddings.pop(removed.id, None)

        reembedded = 0
        for item in chunks:
            ch = doc_chunks.get(item.chunk_index)
            if ch is None:
                ch = _MemChunk(
                    id=uuid.uuid4(),
                    document_id=doc.id,
                    chunk_index=item.chunk_index,
                    chunk_text=item.chunk_text,
                    chunk_hash=item.chunk_hash,
                    token_count=item.token_count,
                    char_count=item.char_count,
                    metadata_json=dict(item.metadata),
                )
                doc_chunks[item.chunk_index] = ch
            else:
                ch.chunk_text = item.chunk_text
                ch.chunk_hash = item.chunk_hash
                ch.token_count = item.token_count
                ch.char_count = item.char_count
                ch.metadata_json = dict(item.metadata)

            if item.vector is not None:
                self.embeddings[ch.id] = _MemEmbedding(
                    chunk_id=ch.id,
                    document_id=doc.id,
                    embedding_model=payload.embedding_model,
                    dimensions=payload.dimensions,
                    vector=item.vector,
                    is_active=True,
                )
                if item.reembedded:
                    reembedded += 1

        return UpsertDocumentResult(
            document=doc,
            chunk_count=len(chunks),
            reembedded_chunks=reembedded,
            created=created,
            version_incremented=version_incremented,
        )

    async def soft_delete_document(self, document_id: uuid.UUID) -> bool:
        doc = self.docs.get(document_id)
        if not doc or doc.deleted_at is not None:
            return False
        doc.deleted_at = datetime.now(UTC)
        doc.index_status = "deleted"
        for emb in self.embeddings.values():
            if emb.document_id == document_id:
                emb.is_active = False
        return True

    async def list_active_documents(
        self, *, company_id: int | None = None, module: str | None = None, limit: int = 500
    ) -> list[_MemDoc]:
        items = [
            d
            for d in self.docs.values()
            if d.deleted_at is None
            and (company_id is None or d.company_id == company_id)
            and (module is None or d.module == module)
        ]
        return items[:limit]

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
    ) -> _MemJob:
        job = _MemJob(
            id=uuid.uuid4(),
            job_type=job_type,
            module=module,
            company_id=company_id,
            document_id=document_id,
            entity_id=entity_id,
            payload_json=dict(payload or {}),
            max_attempts=max_attempts,
        )
        self.jobs[job.id] = job
        return job

    async def get_job(self, job_id: uuid.UUID) -> _MemJob | None:
        return self.jobs.get(job_id)

    async def claim_due_jobs(self, *, limit: int = 10) -> list[_MemJob]:
        now = datetime.now(UTC)
        due = [
            j
            for j in self.jobs.values()
            if j.status == "queued" and j.next_retry_at <= now
        ]
        due.sort(key=lambda j: j.created_at)
        claimed = due[:limit]
        for job in claimed:
            job.status = "processing"
            job.attempts += 1
            job.started_at = now
        return claimed

    async def mark_job_completed(self, job_id: uuid.UUID) -> _MemJob | None:
        job = self.jobs.get(job_id)
        if job:
            job.status = "completed"
            job.error_message = None
            job.completed_at = datetime.now(UTC)
        return job

    async def mark_job_failed(
        self, job_id: uuid.UUID, *, error_message: str, retry_delay_seconds: float = 10.0
    ) -> _MemJob | None:
        job = self.jobs.get(job_id)
        if not job:
            return None
        job.error_message = error_message
        if job.attempts >= job.max_attempts:
            job.status = "dead_letter"
            job.completed_at = datetime.now(UTC)
        else:
            job.status = "queued"
            job.next_retry_at = datetime.now(UTC) + timedelta(seconds=retry_delay_seconds)
        return job

    async def requeue_dead_letter_job(self, job_id: uuid.UUID) -> _MemJob | None:
        job = self.jobs.get(job_id)
        if not job or job.status != "dead_letter":
            return None
        job.status = "queued"
        job.attempts = 0
        job.error_message = None
        job.completed_at = None
        job.next_retry_at = datetime.now(UTC)
        return job

    async def list_jobs(self, *, status: str | None = None, limit: int = 50) -> list[_MemJob]:
        jobs = [j for j in self.jobs.values() if not status or j.status == status]
        jobs.sort(key=lambda j: j.created_at, reverse=True)
        return jobs[:limit]

    async def record_index_log(self, **kwargs: Any) -> None:
        self.logs.append(kwargs)

    async def record_sync_history(self, **kwargs: Any) -> None:
        self.syncs.append(kwargs)

    async def get_status_summary(self, settings: Settings) -> IndexStatusResponse:
        active_docs = [d for d in self.docs.values() if d.deleted_at is None]
        by_mod: dict[str, int] = {}
        for d in active_docs:
            by_mod[d.module] = by_mod.get(d.module, 0) + 1
        emb_lat = [lg["embedding_latency_ms"] for lg in self.logs if lg.get("embedding_latency_ms")]
        ret_lat = [
            lg["retrieval_latency_ms"] for lg in self.logs if lg.get("retrieval_latency_ms")
        ]
        idx_lat = [lg["index_latency_ms"] for lg in self.logs if lg.get("index_latency_ms")]
        sims = [
            lg["similarity_score"]
            for lg in self.logs
            if lg.get("similarity_score") is not None
        ]
        return IndexStatusResponse(
            vector_index_type=settings.vector_index_type,
            vector_dimensions=settings.vector_dimensions,
            embedding_model=settings.gemini_embedding_model,
            total_documents=len(active_docs),
            indexed_documents=sum(1 for d in active_docs if d.index_status == "indexed"),
            total_chunks=sum(len(m) for m in self.chunks.values()),
            active_embeddings=sum(1 for e in self.embeddings.values() if e.is_active),
            queued_jobs=sum(1 for j in self.jobs.values() if j.status == "queued"),
            dead_letter_jobs=sum(1 for j in self.jobs.values() if j.status == "dead_letter"),
            documents_by_module=by_mod,
            avg_embedding_latency_ms=(
                round(sum(emb_lat) / len(emb_lat), 2) if emb_lat else None
            ),
            avg_retrieval_latency_ms=(
                round(sum(ret_lat) / len(ret_lat), 2) if ret_lat else None
            ),
            avg_index_latency_ms=(round(sum(idx_lat) / len(idx_lat), 2) if idx_lat else None),
            avg_similarity_score=(round(sum(sims) / len(sims), 4) if sims else None),
            recent_syncs=[
                {k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in s.items()}
                for s in self.syncs[-10:]
            ],
        )


class InMemoryVectorStore:
    """In-memory pgvector cosine + lexical hybrid implementation matching PgVectorStore."""

    def __init__(self, repo: InMemoryKnowledgeRepo) -> None:
        self._repo = repo

    async def search(
        self,
        *,
        query_vector: list[float],
        query_text: str,
        top_k: int,
        score_threshold: float,
        hybrid: bool,
        hybrid_vector_weight: float,
        filters: RetrievalFilters,
        embedding_model: str,
        dimensions: int,
    ) -> list[KnowledgeSearchHit]:
        q_terms = {w.lower() for w in query_text.split() if len(w) > 2}
        hits: list[KnowledgeSearchHit] = []

        for doc in self._repo.docs.values():
            if doc.deleted_at is not None or doc.index_status != "indexed":
                continue
            if filters.company_id is not None and doc.company_id != filters.company_id:
                continue
            if filters.module and doc.module != filters.module:
                continue
            if filters.modules and doc.module not in filters.modules:
                continue
            if filters.entity_type and doc.entity_type != filters.entity_type:
                continue
            if filters.customer_id is not None and (
                not (doc.entity_type == "customer" and doc.entity_id == str(filters.customer_id))
                and str(doc.metadata_json.get("customer_id")) != str(filters.customer_id)
            ):
                continue
            if filters.shipment_id is not None and (
                not (doc.entity_type == "shipment" and doc.entity_id == str(filters.shipment_id))
                and str(doc.metadata_json.get("shipment_id")) != str(filters.shipment_id)
            ):
                continue
            if filters.invoice_id is not None and (
                not (doc.entity_type == "invoice" and doc.entity_id == str(filters.invoice_id))
                and str(doc.metadata_json.get("invoice_id")) != str(filters.invoice_id)
            ):
                continue
            if filters.contract_id is not None and (
                doc.entity_id != str(filters.contract_id)
                and str(doc.metadata_json.get("contract_id")) != str(filters.contract_id)
                and str(doc.metadata_json.get("sales_contract_id")) != str(filters.contract_id)
                and str(doc.metadata_json.get("purchase_contract_id")) != str(filters.contract_id)
            ):
                continue
            if filters.tags and not ({t.lower() for t in filters.tags} & set(doc.tags)):
                continue
            eff_dt = doc.source_updated_at or doc.updated_at
            if filters.date_from and eff_dt < filters.date_from:
                continue
            if filters.date_to and eff_dt > filters.date_to:
                continue
            if filters.metadata_match and any(
                doc.metadata_json.get(k) != v for k, v in filters.metadata_match.items()
            ):
                continue

            for chunk in self._repo.chunks.get(doc.id, {}).values():
                emb = self._repo.embeddings.get(chunk.id)
                if (
                    not emb
                    or not emb.is_active
                    or emb.embedding_model != embedding_model
                    or emb.dimensions != dimensions
                ):
                    continue
                sim = _cosine_sim(query_vector, emb.vector)
                if hybrid and q_terms:
                    haystack = f"{chunk.chunk_text} {doc.title}".lower()
                    overlap = sum(1 for term in q_terms if term in haystack)
                    lex = overlap / len(q_terms)
                else:
                    lex = 0.0
                combined = (
                    (hybrid_vector_weight * sim + (1.0 - hybrid_vector_weight) * lex)
                    if hybrid
                    else sim
                )
                if combined < score_threshold:
                    continue
                hits.append(
                    KnowledgeSearchHit(
                        chunk_id=chunk.id,
                        document_id=doc.id,
                        company_id=doc.company_id,
                        module=doc.module,
                        entity_type=doc.entity_type,
                        entity_id=doc.entity_id,
                        title=doc.title,
                        chunk_index=chunk.chunk_index,
                        chunk_text=chunk.chunk_text,
                        similarity_score=round(sim, 4),
                        lexical_score=round(lex, 4),
                        combined_score=round(combined, 4),
                        token_count=chunk.token_count,
                        tags=list(doc.tags),
                        metadata=dict(chunk.metadata_json),
                    )
                )

        hits.sort(key=lambda h: (-h.combined_score, -h.similarity_score, h.chunk_index))
        return hits[:top_k]


# ---------------------------------------------------------------------------
# 1. AI ORM Schema & pgvector Migrations Tests
# ---------------------------------------------------------------------------


def test_all_eight_ai_schema_models_defined() -> None:
    tables = [
        KnowledgeSource,
        KnowledgeDocument,
        DocumentVersion,
        DocumentChunk,
        DocumentEmbedding,
        IndexJob,
        IndexLog,
        SyncHistory,
    ]
    names = {t.__tablename__ for t in tables}
    assert names == {
        "knowledge_sources",
        "documents",
        "document_versions",
        "document_chunks",
        "embeddings",
        "index_jobs",
        "index_logs",
        "sync_history",
    }
    assert all(t.__table__.schema == "ai" for t in tables)


def test_migration_runner_generates_hnsw_and_ivfflat_ddl(test_settings: Settings) -> None:
    class _MockEngine:
        pass

    runner = AiMigrationRunner(_MockEngine(), test_settings)  # type: ignore[arg-type]
    hnsw_sql = runner.build_vector_index_sql(index_type="hnsw")
    ivf_sql = runner.build_vector_index_sql(index_type="ivfflat")

    assert "USING hnsw (embedding vector_cosine_ops)" in hnsw_sql
    assert "USING ivfflat (embedding vector_cosine_ops)" in ivf_sql
    assert "ix_ai_embeddings_vec_hnsw" in hnsw_sql
    assert "ix_ai_embeddings_vec_ivfflat" in ivf_sql


# ---------------------------------------------------------------------------
# 2. Document Processor & Recursive Chunker Tests
# ---------------------------------------------------------------------------


def test_document_processor_cleans_html_preserves_markdown_and_hashes() -> None:
    proc = DocumentProcessor()
    raw = (
        "<script>alert(1)</script>"
        "<h1>Sales Contract SC-2026-01</h1>"
        "<p>Buyer &amp; Seller agreed on <b>Yellow Peas</b> at $520/MT.</p>"
        "## Terms\n- FOB Vancouver"
    )
    res = proc.process(title="SC-2026-01", raw_text=raw, tags=["export", "grains"])
    assert "alert(1)" not in res.cleaned_text
    assert "<h1>" not in res.cleaned_text
    assert "Buyer & Seller agreed on Yellow Peas at $520/MT." in res.cleaned_text
    assert "## Terms" in res.cleaned_text
    assert len(res.content_hash) == 64

    res_same = proc.process(title="SC-2026-01", raw_text=raw, tags=["grains", "export"])
    assert res.content_hash == res_same.content_hash


def test_recursive_chunker_overlap_and_metadata_inheritance() -> None:
    chunker = RecursiveTextChunker(chunk_size=180, chunk_overlap=30)
    long_text = "\n\n".join(
        [
            f"Section {i}: Container MSCU123456{i} loaded with Red Lentils 25MT FOB."
            for i in range(6)
        ]
    )
    chunks = chunker.chunk(
        text=long_text,
        parent_document_id="shipment:shipment:42",
        parent_title="Shipment SHP-42",
        module="shipment",
        entity_type="shipment",
        entity_id="42",
        company_id=7,
        tags=["lentils", "maritime"],
        parent_metadata={"customer_id": "101", "vessel": "MV Horizon"},
    )
    assert len(chunks) >= 2
    for idx, ch in enumerate(chunks):
        assert ch.chunk_index == idx
        assert ch.chunk_text.startswith("[SHIPMENT | Shipment SHP-42]")
        assert ch.metadata["company_id"] == 7
        assert ch.metadata["customer_id"] == "101"
        assert ch.metadata["total_chunks"] == len(chunks)
        assert len(ch.chunk_hash) == 64


# ---------------------------------------------------------------------------
# 3. Knowledge Extractors Tests (All 13 ERP Entity Types)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("module", "payload", "expected_snippet"),
    [
        (
            "customer",
            {
                "id": 11,
                "entityName": "Atlas Foods LLC",
                "city": "Dubai",
                "country": "UAE",
                "bank_details": "SECRET-IBAN-999",
            },
            "Atlas Foods LLC",
        ),
        ("supplier", {"id": 12, "entityName": "Prairie Farms Ltd", "country": "Canada"}, "Prairie"),
        ("product", {"id": 13, "name": "Red Split Lentils", "hsCode": "071340"}, "071340"),
        (
            "sales_contract",
            {"id": 14, "contractNumber": "SC-100", "customerId": 11, "totalAmount": 75000},
            "SC-100",
        ),
        (
            "purchase_contract",
            {"id": 15, "contractNumber": "PC-200", "supplierId": 12, "totalAmount": 61000},
            "PC-200",
        ),
        (
            "shipment",
            {
                "id": 16,
                "shipmentNo": "SHP-300",
                "origin": "Vancouver",
                "destination": "Mundra",
                "salesContractId": 14,
            },
            "SHP-300",
        ),
        (
            "invoice",
            {"id": 17, "invoiceNumber": "INV-400", "shipmentId": 16, "totalAmount": 48500},
            "INV-400",
        ),
        (
            "packing_list",
            {"id": 18, "packingListNumber": "PL-500", "netWeightMt": 240, "shipmentId": 16},
            "PL-500",
        ),
        (
            "freight",
            {
                "id": 19,
                "shipmentId": 16,
                "quoteNumber": "FQ-900",
                "freightAmount": 1450,
                "transportMode": "SEA",
            },
            "FQ-900",
        ),
        (
            "container",
            {"id": 20, "containerNumber": "MSCU9876543", "size": "40HC", "shipmentId": 16},
            "MSCU9876543",
        ),
        ("company", {"id": 1, "name": "Agricom Global Inc", "baseCurrency": "USD"}, "Agricom"),
        (
            "port",
            {"id": 22, "portName": "Mundra Port", "portCode": "INMUN", "country": "India"},
            "INMUN",
        ),
        ("warehouse", {"id": 23, "entityName": "Regina Silo 4", "city": "Regina"}, "Regina Silo 4"),
    ],
)
def test_knowledge_extractor_supports_all_13_modules(
    module: str, payload: dict[str, Any], expected_snippet: str
) -> None:
    doc = KnowledgeExtractorRegistry.extract_record(module, payload, company_id=1)
    assert doc.module == module
    assert doc.company_id == 1
    assert expected_snippet in doc.natural_text
    assert "SECRET-IBAN-999" not in doc.natural_text
    assert isinstance(doc.tags, list) and len(doc.tags) >= 1


# ---------------------------------------------------------------------------
# 4. Gemini Embedding Service Tests (Mocked SDK Batching + Cache)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gemini_embedding_service_batching_and_cache(test_settings: Settings) -> None:
    settings = test_settings.model_copy(
        update={
            "vector_dimensions": 16,
            "embedding_batch_size": 2,
            "gemini_embedding_model": "models/gemini-embedding-001",
        }
    )
    app = create_app(settings)
    calls: list[list[str]] = []

    async def _fake_embed_texts(
        texts: list[str], *, model: str | None = None, task_type: str = "RETRIEVAL_DOCUMENT",
        output_dimensionality: int | None = None,
    ) -> list[list[float]]:
        calls.append(list(texts))
        return [_deterministic_vector(t, dim=output_dimensionality or 16) for t in texts]

    app.state.container_ref = None
    container = app.state
    async with app.router.lifespan_context(app):
        app_container = app.state.container
        app_container.gemini_client.embed_texts = _fake_embed_texts  # type: ignore[method-assign]
        svc = app_container.embedding_service

        batch1 = await svc.embed_texts(["alpha", "beta", "gamma", "delta", "epsilon"])
        assert len(batch1.vectors) == 5
        assert batch1.api_calls == 3  # batch_size=2 over 5 inputs -> 2 + 2 + 1
        assert batch1.cache_hits == 0

        # Repeat exact texts -> 100% cache hit, zero Gemini API calls
        batch2 = await svc.embed_texts(["alpha", "beta", "gamma"])
        assert batch2.api_calls == 0
        assert batch2.cache_hits == 3
        assert svc.needs_reembedding(
            existing_chunk_hash="h1",
            new_chunk_hash="h2",
            existing_model="models/gemini-embedding-001",
            existing_dimensions=16,
        )
        assert not svc.needs_reembedding(
            existing_chunk_hash="h1",
            new_chunk_hash="h1",
            existing_model="models/gemini-embedding-001",
            existing_dimensions=16,
        )
    assert len(calls) == 3
    _ = container


# ---------------------------------------------------------------------------
# 5. Context Builder Unit Tests (Dedup, Ranking, Token Compression)
# ---------------------------------------------------------------------------


def test_context_builder_dedup_and_token_budget(test_settings: Settings) -> None:
    builder = ContextBuilder(test_settings)
    doc_id = uuid.uuid4()
    hits = [
        KnowledgeSearchHit(
            chunk_id=uuid.uuid4(),
            document_id=doc_id,
            company_id=1,
            module="invoice",
            entity_type="invoice",
            entity_id="INV-10",
            title="Invoice INV-10",
            chunk_index=0,
            chunk_text="Export invoice INV-10 for Atlas Foods totaled 48500 USD CIF Jebel Ali.",
            similarity_score=0.92,
            lexical_score=0.80,
            combined_score=0.89,
            token_count=20,
        ),
        KnowledgeSearchHit(
            chunk_id=uuid.uuid4(),
            document_id=doc_id,
            company_id=1,
            module="invoice",
            entity_type="invoice",
            entity_id="INV-10",
            title="Invoice INV-10",
            chunk_index=1,
            chunk_text="Export invoice INV-10 for Atlas Foods totaled 48500 USD CIF Jebel Ali.",
            similarity_score=0.91,
            lexical_score=0.79,
            combined_score=0.88,
            token_count=20,
        ),
        KnowledgeSearchHit(
            chunk_id=uuid.uuid4(),
            document_id=uuid.uuid4(),
            company_id=1,
            module="shipment",
            entity_type="shipment",
            entity_id="SHP-20",
            title="Shipment SHP-20",
            chunk_index=0,
            chunk_text=("Very long shipping manifest note " * 25).strip(),
            similarity_score=0.78,
            lexical_score=0.50,
            combined_score=0.71,
            token_count=200,
        ),
    ]
    ctx = builder.build(
        query="Atlas Foods invoice",
        hits=hits,
        retrieval_latency_ms=4.5,
        max_context_tokens=110,
    )
    assert ctx.duplicates_removed == 1
    assert ctx.chunks_included == 1
    assert ctx.estimated_tokens <= 110
    assert "[1] Invoice INV-10" in ctx.context_text


# ---------------------------------------------------------------------------
# 6. Full Knowledge Platform REST Integration Tests + Queue Retry & DLQ
# ---------------------------------------------------------------------------


def _wire_in_memory_knowledge(app: Any) -> tuple[InMemoryKnowledgeRepo, list[int]]:
    container = app.state.container
    embed_call_count = [0]

    async def _fake_embed_texts(
        texts: list[str], *, model: str | None = None, task_type: str = "RETRIEVAL_DOCUMENT",
        output_dimensionality: int | None = None,
    ) -> list[list[float]]:
        embed_call_count[0] += len(texts)
        return [_deterministic_vector(t, dim=output_dimensionality or 16) for t in texts]

    container.gemini_client.embed_texts = _fake_embed_texts
    repo = InMemoryKnowledgeRepo()
    store = InMemoryVectorStore(repo)

    async def _fake_rebuild_index(index_type: str) -> dict[str, Any]:
        return {
            "vector_index_type": index_type,
            "vector_dimensions": container.settings.vector_dimensions,
            "status": "rebuilt",
        }

    indexer = KnowledgeIndexer(
        settings=container.settings,
        database=container.database,
        repository=repo,  # type: ignore[arg-type]
        embedding_service=container.embedding_service,
        nestjs_client=container.nestjs_client,
        processor=DocumentProcessor(),
        chunker=RecursiveTextChunker(chunk_size=300, chunk_overlap=40),
        index_rebuilder=_fake_rebuild_index,
    )
    worker = IndexQueueWorker(repository=repo, indexer=indexer, base_retry_seconds=0.0)  # type: ignore[arg-type]
    retriever = KnowledgeRetriever(
        settings=container.settings,
        embedding_service=container.embedding_service,
        vector_store=store,
        repository=repo,  # type: ignore[arg-type]
    )

    container.knowledge_repository = repo
    container.vector_store = store
    container.knowledge_indexer = indexer
    container.index_queue_worker = worker
    container.knowledge_retriever = retriever
    return repo, embed_call_count


@pytest.mark.asyncio
async def test_knowledge_rest_lifecycle_search_filters_and_dedup(test_settings: Settings) -> None:
    settings = test_settings.model_copy(
        update={"vector_dimensions": 16, "rag_score_threshold": 0.1}
    )
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        repo, embed_calls = _wire_in_memory_knowledge(app)
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            # 1. Create document with HTML noise
            create_resp = await client.post(
                "/api/v1/knowledge/documents",
                headers=TEST_HEADERS,
                json={
                    "company_id": 1,
                    "module": "shipment",
                    "entity_type": "shipment",
                    "entity_id": "SHP-901",
                    "title": "Shipment SHP-901 - Yellow Peas Vancouver",
                    "content": "<p>Vessel <b>MV Horizon</b> departed Port of Vancouver carrying "
                    "Yellow Split Peas for Atlas Foods customer_id 11 under BL-901.</p>",
                    "metadata": {"customer_id": "11", "shipment_id": "901", "contract_id": "14"},
                    "tags": ["lentils", "maritime", "vancouver"],
                },
            )
            assert create_resp.status_code == 200
            doc1 = create_resp.json()
            assert doc1["version"] == 1
            assert doc1["duplicate_detected"] is False
            calls_after_first = embed_calls[0]
            assert calls_after_first >= 1

            # 2. Exact duplicate create -> flagged duplicate_detected=True, zero extra Gemini calls
            dup_resp = await client.post(
                "/api/v1/knowledge/documents",
                headers=TEST_HEADERS,
                json={
                    "company_id": 1,
                    "module": "shipment",
                    "entity_type": "shipment",
                    "entity_id": "SHP-901",
                    "title": "Shipment SHP-901 - Yellow Peas Vancouver",
                    "content": "<p>Vessel <b>MV Horizon</b> departed Port of Vancouver carrying "
                    "Yellow Split Peas for Atlas Foods customer_id 11 under BL-901.</p>",
                    "metadata": {"customer_id": "11", "shipment_id": "901", "contract_id": "14"},
                    "tags": ["maritime", "lentils", "vancouver"],
                },
            )
            assert dup_resp.status_code == 200
            assert dup_resp.json()["duplicate_detected"] is True
            assert embed_calls[0] == calls_after_first

            # 3. Update document -> version becomes 2
            doc_id = doc1["id"]
            upd_resp = await client.put(
                f"/api/v1/knowledge/documents/{doc_id}",
                headers=TEST_HEADERS,
                json={
                    "content": "Vessel MV Horizon arrived Jebel Ali carrying Yellow Split Peas "
                    "for Atlas Foods under BL-901 and invoice INV-88.",
                    "change_summary": "Updated arrival status",
                },
            )
            assert upd_resp.status_code == 200
            assert upd_resp.json()["version"] == 2

            # 4. Hybrid search with metadata filters
            search_resp = await client.post(
                "/api/v1/knowledge/search",
                headers=TEST_HEADERS,
                json={
                    "query": "MV Horizon Yellow Split Peas Jebel Ali",
                    "top_k": 5,
                    "score_threshold": 0.1,
                    "hybrid": True,
                    "filters": {
                        "company_id": 1,
                        "module": "shipment",
                        "customer_id": 11,
                        "contract_id": 14,
                        "tags": ["vancouver"],
                    },
                },
            )
            assert search_resp.status_code == 200
            search_data = search_resp.json()
            assert search_data["total_hits"] == 1
            assert search_data["hits"][0]["entity_id"] == "SHP-901"

            # Filter mismatch returns zero hits
            miss_resp = await client.post(
                "/api/v1/knowledge/search",
                headers=TEST_HEADERS,
                json={
                    "query": "MV Horizon",
                    "score_threshold": 0.1,
                    "filters": {"company_id": 999},
                },
            )
            assert miss_resp.status_code == 200
            assert miss_resp.json()["total_hits"] == 0

            # 5. Retrieve compressed RAG context
            ctx_resp = await client.post(
                "/api/v1/knowledge/retrieve-context",
                headers=TEST_HEADERS,
                json={
                    "query": "Yellow Split Peas BL-901",
                    "max_context_tokens": 800,
                    "score_threshold": 0.1,
                    "filters": {"company_id": 1},
                },
            )
            assert ctx_resp.status_code == 200
            ctx_data = ctx_resp.json()
            assert ctx_data["chunks_included"] == 1
            assert "MV Horizon" in ctx_data["context_text"]
            assert ctx_data["citations"][0]["entity_id"] == "SHP-901"

            # 6. Rebuild index (ivfflat) + Status check
            reb_resp = await client.post(
                "/api/v1/knowledge/rebuild",
                headers=TEST_HEADERS,
                json={"index_type": "ivfflat", "reembed_all": True, "company_id": 1},
            )
            assert reb_resp.status_code == 200
            assert reb_resp.json()["vector_index_type"] == "ivfflat"
            assert reb_resp.json()["reembedded_documents"] == 1

            status_resp = await client.get("/api/v1/knowledge/status", headers=TEST_HEADERS)
            assert status_resp.status_code == 200
            st = status_resp.json()
            assert st["total_documents"] == 1
            assert st["indexed_documents"] == 1
            assert st["avg_retrieval_latency_ms"] is not None

            # 7. Delete document & confirm excluded from search
            del_resp = await client.delete(
                f"/api/v1/knowledge/documents/{doc_id}",
                headers=TEST_HEADERS,
            )
            assert del_resp.status_code == 200
            post_del_search = await client.post(
                "/api/v1/knowledge/search",
                headers=TEST_HEADERS,
                json={"query": "MV Horizon", "score_threshold": 0.1},
            )
            assert post_del_search.json()["total_hits"] == 0
    assert len(repo.logs) >= 4


@pytest.mark.asyncio
async def test_reindex_via_mocked_nestjs_and_queue_dlq_flow(test_settings: Settings) -> None:
    settings = test_settings.model_copy(update={"vector_dimensions": 16})
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        repo, _ = _wire_in_memory_knowledge(app)
        erp_calls: list[str] = []

        async def _fake_nestjs_get(path: str, **kwargs: Any) -> dict[str, Any]:
            erp_calls.append(path)
            if path == "/sales-contracts":
                return {
                    "data": [
                        {
                            "id": 77,
                            "contractNumber": "SC-2026-77",
                            "status": "CONFIRMED",
                            "customerName": "Atlas Foods",
                            "productName": "Kabuli Chickpeas",
                            "totalQuantity": 500,
                            "totalAmount": 420000,
                        }
                    ]
                }
            raise RuntimeError("ERP timeout simulated")

        app.state.container.nestjs_client.get = _fake_nestjs_get
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            # Direct incremental reindex of sales_contract via NestJS
            reidx = await client.post(
                "/api/v1/knowledge/reindex",
                headers={**TEST_HEADERS, "X-Company-ID": "1"},
                json={"mode": "incremental", "module": "sales_contract", "company_id": 1},
            )
            assert reidx.status_code == 200
            assert reidx.json()["created"] == 1
            assert "/sales-contracts" in erp_calls

            # Enqueue single-doc job with failing document_id to test Retry -> DLQ -> Retry DLQ
            missing_id = str(uuid.uuid4())
            bad_job = await repo.create_job(
                job_type="single",
                module="sales_contract",
                company_id=1,
                document_id=uuid.UUID(missing_id),
                max_attempts=2,
            )

            # Attempt 1 -> fails & re-queues
            p1 = await client.post(
                "/api/v1/knowledge/jobs/process",
                headers=TEST_HEADERS,
                json={"limit": 5},
            )
            assert p1.status_code == 200
            assert p1.json()["retried"] == 1

            # Attempt 2 -> exhausted -> dead_letter
            p2 = await client.post(
                "/api/v1/knowledge/jobs/process",
                headers=TEST_HEADERS,
                json={"limit": 5},
            )
            assert p2.status_code == 200
            assert p2.json()["dead_lettered"] == 1

            # Requeue from DLQ
            dlq_resp = await client.post(
                f"/api/v1/knowledge/jobs/{bad_job.id}/retry-dlq",
                headers=TEST_HEADERS,
            )
            assert dlq_resp.status_code == 200
            assert dlq_resp.json()["status"] == "queued"
            assert dlq_resp.json()["attempts"] == 0


# ---------------------------------------------------------------------------
# 7. Performance Benchmark Test (50 Docs Batch Indexing & Retrieval)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_knowledge_pipeline_performance_benchmark(test_settings: Settings) -> None:
    settings = test_settings.model_copy(
        update={"vector_dimensions": 16, "embedding_batch_size": 32, "rag_score_threshold": 0.1}
    )
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        _wire_in_memory_knowledge(app)
        indexer = app.state.container.knowledge_indexer
        retriever = app.state.container.knowledge_retriever
        builder = ContextBuilder(settings)

        started = time.perf_counter()
        for i in range(50):
            extracted = KnowledgeExtractorRegistry.extract_record(
                "shipment",
                {
                    "id": 1000 + i,
                    "shipmentNumber": f"SHP-PERF-{i}",
                    "blNumber": f"BL-{i}",
                    "status": "IN_TRANSIT",
                    "portOfLoading": "Vancouver",
                    "portOfDischarge": "Mundra",
                    "notes": f"Container cargo lot {i} yellow peas bulk vessel transit.",
                },
                company_id=1,
            )
            await indexer.index_extracted_document(extracted)
        index_elapsed_ms = (time.perf_counter() - started) * 1000

        search_started = time.perf_counter()
        req = SimpleNamespace(
            query="Vancouver Mundra yellow peas cargo vessel",
            top_k=8,
            score_threshold=0.1,
            hybrid=True,
            filters=RetrievalFilters(company_id=1, module="shipment"),
        )
        from app.models.schemas.knowledge import KnowledgeSearchRequest

        search_res = await retriever.search(
            KnowledgeSearchRequest(
                query=req.query,
                top_k=req.top_k,
                score_threshold=req.score_threshold,
                hybrid=req.hybrid,
                filters=req.filters,
            )
        )
        ctx_res = builder.build(
            query=req.query,
            hits=search_res.hits,
            retrieval_latency_ms=search_res.retrieval_latency_ms,
        )
        query_elapsed_ms = (time.perf_counter() - search_started) * 1000

        assert len(search_res.hits) == 8
        assert ctx_res.chunks_included >= 1
        assert index_elapsed_ms < 2500.0
        assert query_elapsed_ms < 250.0


# ---------------------------------------------------------------------------
# 8. Dual-Branch Hybrid SQL, Dimension Migration 0003 & Auto-Sync Pruning
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pgvector_store_hybrid_sql_fuses_vector_and_lexical_without_syntax_errors() -> None:
    from app.vector.store import PgVectorStore

    captured: dict[str, Any] = {}

    class _MappingsResult:
        def all(self) -> list[dict[str, Any]]:
            return []

    class _ExecResult:
        def mappings(self) -> _MappingsResult:
            return _MappingsResult()

    class _Session:
        async def __aenter__(self) -> _Session:
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def execute(self, stmt: Any, params: dict[str, Any]) -> _ExecResult:
            captured["sql"] = str(stmt)
            captured["params"] = params
            return _ExecResult()

    store = PgVectorStore(SimpleNamespace(session_factory=lambda: _Session()))  # type: ignore[arg-type]
    hits = await store.search(
        query_vector=[0.1, 0.2, 0.3],
        query_text="Dubai Wheat SHP-001",
        top_k=5,
        score_threshold=0.25,
        hybrid=True,
        hybrid_vector_weight=0.7,
        filters=RetrievalFilters(company_id=1, user_permissions=["shipments:read"]),
        embedding_model="gemini-embedding-001",
        dimensions=768,
    )
    assert hits == []
    sql = captured["sql"]
    assert "vector_candidates AS" in sql
    assert "lexical_candidates AS" in sql
    assert "merged_candidates AS" in sql
    assert "UNION ALL" in sql
    assert "'sop'," not in sql  # Regression guard against trailing comma SQL syntax bug


@pytest.mark.asyncio
async def test_migration_0003_aligns_mismatched_embedding_dimensions(
    test_settings: Settings,
) -> None:
    executed_sql: list[str] = []

    class _ScalarRes:
        def __init__(
            self,
            rows: list[tuple[Any, ...]] | None = None,
            scalar_val: Any = None,
        ) -> None:
            self._rows = rows or []
            self._scalar = scalar_val

        def fetchall(self) -> list[tuple[Any, ...]]:
            return self._rows

    class _Conn:
        async def execute(self, stmt: Any, params: Any = None) -> _ScalarRes:
            text_sql = str(stmt)
            executed_sql.append(text_sql)
            if "SELECT version FROM ai.schema_migrations" in text_sql:
                return _ScalarRes(rows=[("0001",), ("0002",)])
            return _ScalarRes()

        async def scalar(self, stmt: Any, params: Any = None) -> Any:
            if "format_type(a.atttypid" in str(stmt):
                return "vector(1536)"
            return None

        async def run_sync(self, fn: Any) -> None:
            return None

    class _BeginCtx:
        async def __aenter__(self) -> _Conn:
            return _Conn()

        async def __aexit__(self, *args: Any) -> None:
            return None

    fake_engine = SimpleNamespace(begin=lambda: _BeginCtx())
    updated_settings = test_settings.model_copy(update={"vector_dimensions": 768})
    runner = AiMigrationRunner(fake_engine, updated_settings)  # type: ignore[arg-type]
    res = await runner.upgrade()
    assert "0003" in res.applied_versions
    assert any(
        "ALTER TABLE ai.embeddings ALTER COLUMN embedding TYPE vector(768)" in s
        for s in executed_sql
    )


@pytest.mark.asyncio
async def test_auto_sync_indexes_future_modules_and_prunes_stale_erp_docs(
    test_settings: Settings,
) -> None:
    settings = test_settings.model_copy(update={"vector_dimensions": 16})
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        repo, _ = _wire_in_memory_knowledge(app)
        pruned_calls: list[tuple[str, set[str]]] = []

        async def _prune(
            *,
            module: str,
            active_entity_ids: set[str],
            company_id: int | None = None,
        ) -> int:
            pruned_calls.append((module, set(active_entity_ids)))
            stale_ids = [
                d.id
                for d in repo.docs.values()
                if d.module == module
                and d.deleted_at is None
                and (
                    str((d.source_info or {}).get("source_key") or "").startswith("erp:")
                    or (d.source_info or {}).get("origin") == "erp"
                )
                and d.entity_id not in active_entity_ids
            ]
            for did in stale_ids:
                repo.docs[did].deleted_at = datetime.now(UTC)
            return len(stale_ids)

        app.state.container.knowledge_repository.prune_missing_erp_documents = _prune

        fake_registry = SimpleNamespace(
            ensure_loaded=lambda *_args, **_kwargs: _async_noop(),
            graph=SimpleNamespace(
                entities={"quality_inspection": SimpleNamespace(name="QualityInspection")}
            ),
            match_entities_from_text=lambda txt: (
                [SimpleNamespace(name="QualityInspection")]
                if "quality" in txt.lower()
                else []
            ),
            select_list_endpoint=lambda ent: (
                SimpleNamespace(path="/quality/inspections")
                if ent == "QualityInspection"
                else None
            ),
        )

        async def _fake_get(path: str, **_kwargs: Any) -> dict[str, Any]:
            if path == "/quality/inspections":
                return {
                    "data": [
                        {
                            "id": 91,
                            "inspectionNo": "QI-0091",
                            "status": "PASSED",
                            "commodity": "Durum Wheat",
                        }
                    ]
                }
            return {"data": []}

        app.state.container.nestjs_client.get = _fake_get
        indexer = app.state.container.knowledge_indexer
        indexer._metadata_registry = fake_registry

        worker = IndexQueueWorker(
            repository=app.state.container.knowledge_repository,
            indexer=indexer,
            auto_sync_interval_seconds=60.0,
            enabled=True,
        )
        summary = await worker.run_incremental_auto_sync(limit=25)
        assert "quality_inspection" in summary["modules_processed"]
        assert summary["created"] >= 1
        assert any(m == "quality_inspection" and "91" in ids for m, ids in pruned_calls)

        # Simulate record QI-0091 deleted in NestJS on subsequent sync
        async def _empty_get(path: str, **_kwargs: Any) -> dict[str, Any]:
            return {"data": []}

        app.state.container.nestjs_client.get = _empty_get
        summary2 = await worker.run_incremental_auto_sync(limit=25)
        assert summary2["deleted"] >= 1
        assert all(d.deleted_at is not None for d in repo.docs.values() if d.entity_id == "91")


async def _async_noop() -> None:
    return None


@pytest.mark.asyncio
async def test_hybrid_retriever_falls_back_to_postgresql_lexical_on_embed_quota_error(
    test_settings: Settings,
) -> None:
    from app.models.schemas.knowledge import KnowledgeSearchRequest
    from app.vector.store import PgVectorStore, _or_tsquery_text

    assert _or_tsquery_text("Show all Dubai shipments and explain contracts") == (
        "dubai | shipments | contracts"
    )

    captured_sql: list[str] = []

    class _Mappings:
        def all(self) -> list[dict[str, Any]]:
            return [
                {
                    "chunk_id": str(uuid.uuid4()),
                    "document_id": str(uuid.uuid4()),
                    "company_id": 1,
                    "module": "port",
                    "entity_type": "port",
                    "entity_id": "33",
                    "title": "Port: Jebel Ali (Dubai)",
                    "chunk_index": 0,
                    "chunk_text": "Port: Jebel Ali (Dubai)",
                    "token_count": 6,
                    "tags": ["port"],
                    "metadata_json": {},
                    "lexical_score": 0.42,
                    "combined_score": 0.42,
                }
            ]

    class _Res:
        def mappings(self) -> _Mappings:
            return _Mappings()

    class _Session:
        async def __aenter__(self) -> _Session:
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def execute(self, stmt: Any, params: dict[str, Any]) -> _Res:
            captured_sql.append(str(stmt))
            return _Res()

    async def _fail_embed(_query: str) -> tuple[list[float], float]:
        raise RuntimeError("429 RESOURCE_EXHAUSTED")

    async def _noop_log(**_kwargs: Any) -> None:
        return None

    store = PgVectorStore(SimpleNamespace(session_factory=lambda: _Session()))  # type: ignore[arg-type]
    retriever = KnowledgeRetriever(
        settings=test_settings,
        embedding_service=SimpleNamespace(embed_query=_fail_embed, model_name="m", dimensions=768),  # type: ignore[arg-type]
        vector_store=store,
        repository=SimpleNamespace(record_index_log=_noop_log),  # type: ignore[arg-type]
    )
    resp = await retriever.search(
        KnowledgeSearchRequest(
            query="Show all Dubai shipments and explain contracts",
            hybrid=True,
            top_k=5,
        )
    )
    assert resp.total_hits == 1
    assert resp.hits[0].title == "Port: Jebel Ali (Dubai)"
    assert "to_tsquery('english', :or_tsquery)" in captured_sql[0]
