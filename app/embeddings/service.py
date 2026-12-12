"""Gemini Embedding Service: batching, retry delegation, LRU cache, incremental diffing."""

from __future__ import annotations

import hashlib
import math
import time
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from app.config.settings import Settings
from app.core.exceptions import ValidationAppError
from app.core.logging import get_logger, log_ai_event
from app.services.gemini_client import GeminiClient

logger = get_logger("agricom.ai.embeddings")


@dataclass(slots=True)
class EmbeddingBatchResult:
    """Batch embedding output with latency, cache telemetry, and token estimates."""

    vectors: list[list[float]]
    model: str
    dimensions: int
    total_inputs: int
    cache_hits: int
    api_calls: int
    tokens_estimated: int
    latency_ms: float


def _normalize_l2(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    if norm <= 1e-12:
        return vector
    return [round(v / norm, 8) for v in vector]


class GeminiEmbeddingService:
    """Manages Gemini vector generation with batching, LRU cache, and re-embed detection."""

    def __init__(self, settings: Settings, gemini_client: GeminiClient) -> None:
        self._settings = settings
        self._gemini = gemini_client
        self._max_cache_size = max(1, settings.embedding_cache_size)
        self._cache: OrderedDict[str, list[float]] = OrderedDict()
        self._total_inputs: int = 0
        self._total_cache_hits: int = 0
        self._total_api_calls: int = 0
        self._total_latency_ms: float = 0.0

    @property
    def model_name(self) -> str:
        return self._settings.gemini_embedding_model

    @property
    def dimensions(self) -> int:
        return self._settings.vector_dimensions

    def cache_stats(self) -> dict[str, Any]:
        hit_rate = (
            round(self._total_cache_hits / self._total_inputs, 4)
            if self._total_inputs > 0
            else 0.0
        )
        avg_ms = (
            round(self._total_latency_ms / self._total_api_calls, 2)
            if self._total_api_calls > 0
            else 0.0
        )
        return {
            "entries": len(self._cache),
            "max_entries": self._max_cache_size,
            "total_inputs": self._total_inputs,
            "cache_hits": self._total_cache_hits,
            "api_calls": self._total_api_calls,
            "cache_hit_rate": hit_rate,
            "avg_embedding_latency_ms": avg_ms,
        }

    def clear_cache(self) -> None:
        self._cache.clear()

    def needs_reembedding(
        self,
        *,
        existing_chunk_hash: str | None,
        new_chunk_hash: str,
        existing_model: str | None,
        existing_dimensions: int | None,
        has_active_embedding: bool = True,
    ) -> bool:
        """Detect whether a chunk must be re-embedded."""
        if not has_active_embedding or not existing_chunk_hash:
            return True
        if existing_chunk_hash != new_chunk_hash:
            return True
        if existing_model != self.model_name:
            return True
        return existing_dimensions != self.dimensions

    def _cache_key(self, text: str, *, model: str, dimensions: int, task_type: str) -> str:
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        return f"{model}:{dimensions}:{task_type}:{digest}"

    def _cache_get(self, key: str) -> list[float] | None:
        vec = self._cache.get(key)
        if vec is not None:
            self._cache.move_to_end(key)
            return list(vec)
        return None

    def _cache_put(self, key: str, vector: list[float]) -> None:
        self._cache[key] = list(vector)
        self._cache.move_to_end(key)
        while len(self._cache) > self._max_cache_size:
            self._cache.popitem(last=False)

    async def embed_texts(
        self,
        texts: Sequence[str],
        *,
        task_type: str = "RETRIEVAL_DOCUMENT",
        model: str | None = None,
        dimensions: int | None = None,
        normalize: bool = True,
    ) -> EmbeddingBatchResult:
        """Embed texts in configured batches with LRU cache and structured latency telemetry."""
        started = time.perf_counter()
        target_model = (model or self.model_name).strip()
        target_dim = dimensions or self.dimensions
        batch_size = max(1, self._settings.embedding_batch_size)

        cleaned_inputs = [t.strip() for t in texts]
        if any(not t for t in cleaned_inputs):
            raise ValidationAppError(
                "Cannot embed empty text chunks.",
                error_code="EMPTY_EMBEDDING_INPUT",
            )
        if not cleaned_inputs:
            return EmbeddingBatchResult(
                vectors=[],
                model=target_model,
                dimensions=target_dim,
                total_inputs=0,
                cache_hits=0,
                api_calls=0,
                tokens_estimated=0,
                latency_ms=0.0,
            )

        results: list[list[float] | None] = [None] * len(cleaned_inputs)
        pending_indices: list[int] = []
        pending_keys: list[str] = []
        cache_hits = 0

        for idx, text in enumerate(cleaned_inputs):
            key = self._cache_key(
                text,
                model=target_model,
                dimensions=target_dim,
                task_type=task_type,
            )
            cached = self._cache_get(key)
            if cached is not None:
                results[idx] = cached
                cache_hits += 1
            else:
                pending_indices.append(idx)
                pending_keys.append(key)

        api_calls = 0
        for offset in range(0, len(pending_indices), batch_size):
            batch_idxs = pending_indices[offset : offset + batch_size]
            batch_keys = pending_keys[offset : offset + batch_size]
            batch_texts = [cleaned_inputs[i] for i in batch_idxs]

            raw_vectors = await self._gemini.embed_texts(
                batch_texts,
                model=target_model,
                task_type=task_type,
                output_dimensionality=target_dim,
            )
            api_calls += 1

            for orig_idx, cache_key, raw_vec in zip(
                batch_idxs, batch_keys, raw_vectors, strict=True
            ):
                vec = _normalize_l2(raw_vec) if normalize else raw_vec
                self._cache_put(cache_key, vec)
                results[orig_idx] = vec

        final_vectors = [vec for vec in results if vec is not None]
        tokens_estimated = sum(max(1, (len(t) + 3) // 4) for t in cleaned_inputs)
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        self._total_inputs += len(cleaned_inputs)
        self._total_cache_hits += cache_hits
        self._total_api_calls += api_calls
        if api_calls > 0:
            self._total_latency_ms += latency_ms

        log_ai_event(
            event_name="knowledge.embedding.completed",
            category="embedding",
            status="success",
            duration_ms=latency_ms,
            metadata={
                "model": target_model,
                "dimensions": target_dim,
                "task_type": task_type,
                "total_inputs": len(cleaned_inputs),
                "cache_hits": cache_hits,
                "api_calls": api_calls,
                "tokens_estimated": tokens_estimated,
            },
        )
        return EmbeddingBatchResult(
            vectors=final_vectors,
            model=target_model,
            dimensions=target_dim,
            total_inputs=len(cleaned_inputs),
            cache_hits=cache_hits,
            api_calls=api_calls,
            tokens_estimated=tokens_estimated,
            latency_ms=latency_ms,
        )

    async def embed_query(self, query: str) -> tuple[list[float], float]:
        """Embed a single retrieval query with task_type=RETRIEVAL_QUERY."""
        batch = await self.embed_texts([query], task_type="RETRIEVAL_QUERY")
        return batch.vectors[0], batch.latency_ms
