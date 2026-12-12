"""Semantic & Hybrid Retriever over pgvector cosine search + metadata/lexical ranking."""

from __future__ import annotations

import time

from app.config.settings import Settings
from app.core.logging import get_logger, log_ai_event
from app.embeddings.service import GeminiEmbeddingService
from app.models.schemas.knowledge import KnowledgeSearchRequest, KnowledgeSearchResponse
from app.repositories.knowledge import KnowledgeRepository
from app.vector.store import VectorStoreProtocol

logger = get_logger("agricom.ai.retriever")


class KnowledgeRetriever:
    """Executes filtered semantic and hybrid vector+lexical retrieval with search analytics."""

    def __init__(
        self,
        *,
        settings: Settings,
        embedding_service: GeminiEmbeddingService,
        vector_store: VectorStoreProtocol,
        repository: KnowledgeRepository,
    ) -> None:
        self._settings = settings
        self._embeddings = embedding_service
        self._store = vector_store
        self._repo = repository

    async def search(self, request: KnowledgeSearchRequest) -> KnowledgeSearchResponse:
        started = time.perf_counter()
        top_k = request.top_k or self._settings.rag_top_k
        threshold = (
            request.score_threshold
            if request.score_threshold is not None
            else self._settings.rag_score_threshold
        )

        emb_ms = 0.0
        retrieval_mode = "hybrid" if request.hybrid else "semantic"
        try:
            query_vec, emb_ms = await self._embeddings.embed_query(request.query)
            hits = await self._store.search(
                query_vector=query_vec,
                query_text=request.query,
                top_k=top_k,
                score_threshold=threshold,
                hybrid=request.hybrid,
                hybrid_vector_weight=self._settings.rag_hybrid_vector_weight,
                filters=request.filters,
                embedding_model=self._embeddings.model_name,
                dimensions=self._embeddings.dimensions,
            )
        except Exception as exc:
            if not request.hybrid or not hasattr(self._store, "search_lexical_only"):
                raise
            logger.warning(
                "embedding_fallback_to_lexical_hybrid",
                error=type(exc).__name__,
                query=request.query[:120],
            )
            retrieval_mode = "lexical_fallback"
            hits = await self._store.search_lexical_only(
                query_text=request.query,
                top_k=top_k,
                filters=request.filters,
            )

        retrieval_ms = round((time.perf_counter() - started) * 1000, 2)
        top_score = hits[0].similarity_score if hits else 0.0
        avg_score = (
            round(sum(h.similarity_score for h in hits) / len(hits), 4) if hits else 0.0
        )

        await self._repo.record_index_log(
            operation="search",
            status="success",
            company_id=request.filters.company_id,
            embedding_latency_ms=emb_ms,
            retrieval_latency_ms=retrieval_ms,
            chunks_processed=len(hits),
            similarity_score=top_score if hits else None,
            detail=(
                f"mode={retrieval_mode}; hybrid={request.hybrid}; "
                f"top_k={top_k}; hits={len(hits)}"
            ),
        )
        log_ai_event(
            event_name="knowledge.search.completed",
            category="retrieval",
            status="success",
            duration_ms=retrieval_ms,
            metadata={
                "hybrid": request.hybrid,
                "top_k": top_k,
                "threshold": threshold,
                "hits": len(hits),
                "top_similarity_score": top_score,
                "avg_similarity_score": avg_score,
                "embedding_latency_ms": emb_ms,
                "module_filter": request.filters.module,
                "company_id": request.filters.company_id,
            },
        )

        return KnowledgeSearchResponse(
            query=request.query,
            total_hits=len(hits),
            hybrid_enabled=request.hybrid,
            retrieval_latency_ms=retrieval_ms,
            hits=hits,
        )
