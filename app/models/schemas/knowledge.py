"""Pydantic v2 request, response, filter, and analytics schemas for the AI Knowledge Platform."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class ExtractedKnowledgeDocument(BaseModel):
    """Normalized knowledge representation emitted by ERP extractors."""

    entity_type: str
    entity_id: str
    module: str
    company_id: int | None = None
    title: str
    natural_text: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    relationships: list[dict[str, Any]] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    source_info: dict[str, Any] = Field(default_factory=dict)
    source_updated_at: datetime | None = None


class KnowledgeDocumentCreate(BaseModel):
    company_id: int | None = Field(default=None, ge=1)
    module: str = Field(min_length=1, max_length=60)
    entity_type: str = Field(min_length=1, max_length=60)
    entity_id: str = Field(min_length=1, max_length=80)
    title: str = Field(min_length=1, max_length=500)
    content: str = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)
    relationships: list[dict[str, Any]] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    source_key: str | None = Field(default="manual", max_length=80)
    source_updated_at: datetime | None = None

    @field_validator("content", "title")
    @classmethod
    def _non_blank(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("Field cannot be blank whitespace.")
        return trimmed


class KnowledgeDocumentUpdate(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=500)
    content: str | None = Field(default=None, min_length=1)
    metadata: dict[str, Any] | None = None
    relationships: list[dict[str, Any]] | None = None
    tags: list[str] | None = None
    change_summary: str | None = Field(default=None, max_length=255)


class KnowledgeDocumentResponse(BaseModel):
    id: uuid.UUID
    company_id: int | None = None
    module: str
    entity_type: str
    entity_id: str
    title: str
    content_hash: str
    version: int
    index_status: str
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    relationships: list[dict[str, Any]] = Field(default_factory=list)
    chunk_count: int = 0
    duplicate_detected: bool = False
    reembedded_chunks: int = 0
    last_indexed_at: datetime | None = None


class RetrievalFilters(BaseModel):
    module: str | None = None
    modules: list[str] | None = None
    company_id: int | None = Field(default=None, ge=1)
    customer_id: int | str | None = None
    shipment_id: int | str | None = None
    invoice_id: int | str | None = None
    contract_id: int | str | None = None
    entity_type: str | None = None
    tags: list[str] | None = None
    date_from: datetime | None = None
    date_to: datetime | None = None
    metadata_match: dict[str, Any] = Field(default_factory=dict)
    user_roles: list[str] | None = None
    user_permissions: list[str] | None = None


class KnowledgeSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=50)
    score_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    hybrid: bool = Field(default=True)
    filters: RetrievalFilters = Field(default_factory=RetrievalFilters)

    @field_validator("query")
    @classmethod
    def _clean_query(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("Query cannot be blank.")
        return trimmed


class KnowledgeSearchHit(BaseModel):
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    company_id: int | None = None
    module: str
    entity_type: str
    entity_id: str
    title: str
    chunk_index: int
    chunk_text: str
    similarity_score: float
    lexical_score: float = 0.0
    combined_score: float
    token_count: int
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class KnowledgeSearchResponse(BaseModel):
    query: str
    total_hits: int
    hybrid_enabled: bool
    retrieval_latency_ms: float
    hits: list[KnowledgeSearchHit]


class RetrieveContextRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=50)
    score_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    max_context_tokens: int | None = Field(default=None, ge=100, le=32000)
    hybrid: bool = Field(default=True)
    filters: RetrievalFilters = Field(default_factory=RetrievalFilters)


class ContextCitation(BaseModel):
    index: int
    document_id: uuid.UUID
    chunk_id: uuid.UUID
    module: str
    entity_type: str
    entity_id: str
    title: str
    score: float


class RetrieveContextResponse(BaseModel):
    query: str
    context_text: str
    total_chunks_considered: int
    chunks_included: int
    duplicates_removed: int
    estimated_tokens: int
    retrieval_latency_ms: float
    citations: list[ContextCitation]


class ReindexRequest(BaseModel):
    mode: Literal["single", "incremental", "full"] = "incremental"
    document_id: uuid.UUID | None = None
    module: str | None = None
    company_id: int | None = Field(default=None, ge=1)
    enqueue_only: bool = False
    limit: int = Field(default=50, ge=1, le=500)


class RebuildIndexRequest(BaseModel):
    index_type: Literal["hnsw", "ivfflat"] | None = None
    reembed_all: bool = False
    company_id: int | None = Field(default=None, ge=1)


class IndexJobResponse(BaseModel):
    id: uuid.UUID
    job_type: str
    module: str | None = None
    company_id: int | None = None
    document_id: uuid.UUID | None = None
    status: str
    attempts: int
    max_attempts: int
    error_message: str | None = None
    created_at: datetime
    completed_at: datetime | None = None


class ProcessQueueRequest(BaseModel):
    limit: int = Field(default=10, ge=1, le=100)


class IndexStatusResponse(BaseModel):
    vector_index_type: str
    vector_dimensions: int
    embedding_model: str
    total_documents: int
    indexed_documents: int
    total_chunks: int
    active_embeddings: int
    queued_jobs: int
    dead_letter_jobs: int
    documents_by_module: dict[str, int] = Field(default_factory=dict)
    avg_embedding_latency_ms: float | None = None
    avg_retrieval_latency_ms: float | None = None
    avg_index_latency_ms: float | None = None
    avg_similarity_score: float | None = None
    recent_syncs: list[dict[str, Any]] = Field(default_factory=list)


class DocumentIngestRequest(BaseModel):
    filename: str = Field(min_length=1, max_length=255)
    content_base64: str | None = None
    text_content: str | None = None
    module: str = Field(default="documents", min_length=1, max_length=64)
    entity_type: str = Field(default="uploaded_document", min_length=1, max_length=64)
    entity_id: str | None = None
    company_id: int | None = Field(default=None, ge=1)
    title: str | None = None
    owner: str | None = None
    created_by: str | None = None
    tags: list[str] = Field(default_factory=list)
    permissions: list[str] = Field(default_factory=list)
    language: str = Field(default="en", max_length=16)
    priority: Literal["low", "normal", "high"] = "normal"
    metadata: dict[str, Any] = Field(default_factory=dict)


class ErpChangeEventRequest(BaseModel):
    module: str = Field(min_length=1, max_length=64)
    entity_id: str = Field(min_length=1, max_length=128)
    action: Literal["created", "updated", "deleted"] = "updated"
    company_id: int | None = Field(default=None, ge=1)
    payload: dict[str, Any] | None = None
