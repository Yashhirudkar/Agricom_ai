"""Thread/async-safe analytics collector tracking tokens, latency, cost, failures & fallbacks."""

from __future__ import annotations

from dataclasses import dataclass

from app.llm.models import (
    LLMStatisticsResponse,
    ProviderStatisticsItem,
    estimate_cost_usd,
)


@dataclass(slots=True)
class _MetricBucket:
    provider: str
    model: str
    requests: int = 0
    successes: int = 0
    failures: int = 0
    retries: int = 0
    fallback_count: int = 0
    total_latency_ms: float = 0.0
    last_latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0


class LLMAnalyticsTracker:
    """In-memory real-time telemetry across all routed LLM providers and models."""

    def __init__(self) -> None:
        self._buckets: dict[tuple[str, str], _MetricBucket] = {}

    def _bucket(self, provider: str, model: str) -> _MetricBucket:
        key = (provider, model or "default")
        if key not in self._buckets:
            self._buckets[key] = _MetricBucket(provider=provider, model=model or "default")
        return self._buckets[key]

    def record_success(
        self,
        *,
        provider: str,
        model: str,
        latency_ms: float,
        prompt_tokens: int,
        completion_tokens: int,
        total_tokens: int | None = None,
        retries: int = 0,
        was_fallback: bool = False,
    ) -> None:
        bucket = self._bucket(provider, model)
        effective_total = total_tokens if total_tokens is not None else (
            prompt_tokens + completion_tokens
        )
        cost = estimate_cost_usd(
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
        bucket.requests += 1
        bucket.successes += 1
        bucket.retries += max(0, retries)
        if was_fallback:
            bucket.fallback_count += 1
        bucket.total_latency_ms += max(0.0, latency_ms)
        bucket.last_latency_ms = round(max(0.0, latency_ms), 2)
        bucket.prompt_tokens += max(0, prompt_tokens)
        bucket.completion_tokens += max(0, completion_tokens)
        bucket.total_tokens += max(0, effective_total)
        bucket.estimated_cost_usd = round(bucket.estimated_cost_usd + cost, 8)

    def record_failure(
        self,
        *,
        provider: str,
        model: str,
        latency_ms: float = 0.0,
        retries: int = 0,
    ) -> None:
        bucket = self._bucket(provider, model)
        bucket.requests += 1
        bucket.failures += 1
        bucket.retries += max(0, retries)
        bucket.total_latency_ms += max(0.0, latency_ms)
        if latency_ms > 0:
            bucket.last_latency_ms = round(latency_ms, 2)

    def snapshot(self, *, active_provider: str) -> LLMStatisticsResponse:
        items: list[ProviderStatisticsItem] = []
        tot_req = tot_fail = tot_ret = tot_fb = tot_tok = 0
        tot_cost = tot_lat = 0.0

        for b in sorted(self._buckets.values(), key=lambda x: (x.provider, x.model)):
            avg_lat = round(b.total_latency_ms / b.requests, 2) if b.requests else 0.0
            items.append(
                ProviderStatisticsItem(
                    provider=b.provider,
                    model=b.model,
                    requests=b.requests,
                    successes=b.successes,
                    failures=b.failures,
                    retries=b.retries,
                    fallback_count=b.fallback_count,
                    avg_latency_ms=avg_lat,
                    last_latency_ms=b.last_latency_ms,
                    prompt_tokens=b.prompt_tokens,
                    completion_tokens=b.completion_tokens,
                    total_tokens=b.total_tokens,
                    estimated_cost_usd=round(b.estimated_cost_usd, 6),
                )
            )
            tot_req += b.requests
            tot_fail += b.failures
            tot_ret += b.retries
            tot_fb += b.fallback_count
            tot_tok += b.total_tokens
            tot_cost += b.estimated_cost_usd
            tot_lat += b.total_latency_ms

        return LLMStatisticsResponse(
            active_provider=active_provider,
            total_requests=tot_req,
            total_failures=tot_fail,
            total_retries=tot_ret,
            total_fallbacks=tot_fb,
            total_tokens=tot_tok,
            total_estimated_cost_usd=round(tot_cost, 6),
            avg_latency_ms=round(tot_lat / tot_req, 2) if tot_req else 0.0,
            breakdown=items,
        )
