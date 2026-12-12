"""Enterprise Multi-LLM Router with task auto-selection, retries, fallback & analytics."""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import AsyncIterator, Sequence
from typing import Any

from app.config.settings import Settings
from app.core.exceptions import ExternalServiceError, NotFoundError, ValidationAppError
from app.core.logging import get_logger, log_ai_event
from app.llm.analytics import LLMAnalyticsTracker
from app.llm.base import BaseLLMProvider
from app.llm.exceptions import LLMProviderError
from app.llm.health import ProviderHealthMonitor
from app.llm.models import (
    SUPPORTED_MODEL_CATALOG,
    LLMGenerationResponse,
    LLMHealthOverviewResponse,
    LLMRequest,
    LLMStatisticsResponse,
    LLMStreamChunk,
    ModelCatalogEntry,
    ProviderCapabilitiesInfo,
    ProviderInfoResponse,
    ProvidersListResponse,
    TaskType,
)

logger = get_logger("agricom.ai.llm.router")

TASK_PROVIDER_PREFERENCE: dict[str, tuple[str, ...]] = {
    "chat": ("gemini", "openai", "groq", "openrouter"),
    "reasoning": ("openai", "gemini", "openrouter", "groq"),
    "rag": ("gemini", "groq", "openai", "openrouter"),
    "summary": ("groq", "gemini", "openai", "openrouter"),
    "vision": ("gemini", "openai", "openrouter"),
}


class LLMRouter:
    """Routes chat, streaming, and token counting across pluggable LLM providers."""

    def __init__(
        self,
        *,
        settings: Settings,
        providers: Sequence[BaseLLMProvider],
        health_monitor: ProviderHealthMonitor | None = None,
        analytics: LLMAnalyticsTracker | None = None,
    ) -> None:
        self._settings = settings
        self._providers: dict[str, BaseLLMProvider] = {p.name: p for p in providers}
        self._health = health_monitor or ProviderHealthMonitor(
            providers=providers,
            enabled=settings.enable_provider_healthcheck,
            interval_seconds=settings.provider_healthcheck_interval_seconds,
        )
        self._analytics = analytics or LLMAnalyticsTracker()

        default_name = settings.default_provider.strip().lower()
        if default_name not in self._providers and self._providers:
            default_name = next(iter(self._providers))
        self._active_provider: str = default_name
        self._active_model_override: str | None = None

    @property
    def active_provider(self) -> str:
        return self._active_provider

    @property
    def active_model(self) -> str:
        if self._active_model_override:
            return self._active_model_override
        provider = self._providers.get(self._active_provider)
        return provider.default_model if provider else self._settings.gemini_default_model

    @property
    def health_monitor(self) -> ProviderHealthMonitor:
        return self._health

    @property
    def analytics(self) -> LLMAnalyticsTracker:
        return self._analytics

    def register_provider(self, provider: BaseLLMProvider) -> None:
        """Dynamically register an additional pluggable LLM provider."""
        self._providers[provider.name] = provider
        self._health.register_provider(provider)

    def get_provider(self, name: str) -> BaseLLMProvider | None:
        return self._providers.get(name)

    def set_active_provider(
        self,
        provider_name: str,
        *,
        model: str | None = None,
    ) -> tuple[str, str]:
        normalized = provider_name.strip().lower()
        provider = self._providers.get(normalized)
        if provider is None:
            raise NotFoundError(
                f"Unknown LLM provider '{provider_name}'.",
                error_code="LLM_PROVIDER_NOT_FOUND",
            )
        self._active_provider = normalized
        self._active_model_override = model.strip() if model and model.strip() else None
        resolved_model = provider.resolve_model(self._active_model_override)
        logger.info(
            "llm_active_provider_changed",
            provider=self._active_provider,
            model=resolved_model,
        )
        return self._active_provider, resolved_model

    def select_candidates(
        self,
        *,
        task: TaskType = "chat",
        preferred_provider: str | None = None,
    ) -> list[str]:
        """Determine ordered candidate providers considering preference, task, and health."""
        available = list(self._providers.keys())
        if not available:
            return []

        ordered: list[str] = []

        def _append_if_valid(name: str) -> None:
            if name in self._providers and name not in ordered:
                ordered.append(name)

        if preferred_provider:
            norm = preferred_provider.strip().lower()
            if norm not in self._providers:
                raise ValidationAppError(
                    f"Unsupported LLM provider '{preferred_provider}'.",
                    error_code="UNSUPPORTED_LLM_PROVIDER",
                )
            _append_if_valid(norm)
        elif self._settings.auto_provider_selection and task != "chat":
            prefs = TASK_PROVIDER_PREFERENCE.get(task, ())
            for name in prefs:
                prov = self._providers.get(name)
                if prov is not None and prov.is_configured:
                    if task == "vision" and not prov.supports_vision():
                        continue
                    _append_if_valid(name)
            active_prov = self._providers.get(self._active_provider)
            if (
                active_prov is not None
                and (task != "vision" or active_prov.supports_vision() or not ordered)
            ):
                _append_if_valid(self._active_provider)
        else:
            _append_if_valid(self._active_provider)

        if not self._settings.fallback_enabled:
            return ordered[:1]

        fallback_pool = list(self._settings.llm_fallback_order) + available
        for name in fallback_pool:
            prov = self._providers.get(name)
            if prov is None or name in ordered:
                continue
            if task == "vision" and not prov.supports_vision():
                continue
            if prov.is_configured:
                ordered.append(name)

        # Ensure primary/explicit provider is kept even when unconfigured (e.g., stubbed tests),
        # while prioritizing healthy providers before known "down" fallback providers.
        if not ordered:
            _append_if_valid(self._active_provider)

        primary = ordered[0]
        healthy_fallbacks = [
            n for n in ordered[1:] if self._health.is_healthy_candidate(n)
        ]
        down_fallbacks = [
            n for n in ordered[1:] if not self._health.is_healthy_candidate(n)
        ]

        if (
            not preferred_provider
            and len(healthy_fallbacks) > 0
            and not self._health.is_healthy_candidate(primary)
        ):
            return healthy_fallbacks + [primary] + down_fallbacks
        return [primary, *healthy_fallbacks, *down_fallbacks]

    def _effective_request(self, request: LLMRequest, provider_name: str) -> LLMRequest:
        req_model = request.model
        if (
            not req_model
            and provider_name == self._active_provider
            and self._active_model_override
        ):
            req_model = self._active_model_override
        sys_prompt = (
            request.system_instruction or self._settings.gemini_system_instruction
        )
        return LLMRequest(
            messages=request.messages,
            system_instruction=sys_prompt,
            model=req_model,
            task=request.task,
            temperature=(
                request.temperature
                if request.temperature is not None
                else self._settings.gemini_temperature
            ),
            top_p=request.top_p if request.top_p is not None else self._settings.gemini_top_p,
            max_tokens=(
                request.max_tokens
                if request.max_tokens is not None
                else self._settings.gemini_max_output_tokens
            ),
            json_mode=request.json_mode,
            raw_gemini_contents=(
                request.raw_gemini_contents if provider_name == "gemini" else None
            ),
        )

    def _retry_delay(self, attempt_index: int) -> float:
        base = self._settings.llm_retry_backoff_seconds * (2**attempt_index)
        capped = min(base, self._settings.retry_max_backoff_seconds)
        jitter = random.uniform(0.0, min(0.15, capped * 0.25))
        return max(0.0, capped + jitter)

    async def generate(
        self,
        request: LLMRequest,
        *,
        preferred_provider: str | None = None,
    ) -> LLMGenerationResponse:
        """Execute completion with retries per provider and multi-provider fallback."""
        candidates = self.select_candidates(
            task=request.task,
            preferred_provider=preferred_provider,
        )
        if not candidates:
            raise ExternalServiceError(
                "No AI providers are available.",
                error_code="LLM_NO_PROVIDERS",
            )

        primary_name = candidates[0]
        total_attempts = 0
        max_attempts_per_provider = max(1, self._settings.llm_retry_attempts)

        for candidate_idx, prov_name in enumerate(candidates):
            provider = self._providers[prov_name]
            scoped_req = self._effective_request(request, prov_name)
            resolved_model = provider.resolve_model(scoped_req.model, task=scoped_req.task)
            was_fallback = candidate_idx > 0
            retries_on_provider = 0

            for attempt in range(max_attempts_per_provider):
                total_attempts += 1
                attempt_started = time.perf_counter()
                try:
                    result = await provider.generate(scoped_req)
                    latency_ms = round((time.perf_counter() - attempt_started) * 1000, 2)
                    result.latency_ms = result.latency_ms or latency_ms
                    result.provider = prov_name
                    result.fallback_used = was_fallback
                    result.fallback_from = primary_name if was_fallback else None
                    result.attempts = total_attempts

                    self._health.record_success(prov_name, latency_ms=result.latency_ms)
                    self._analytics.record_success(
                        provider=prov_name,
                        model=result.model or resolved_model,
                        latency_ms=result.latency_ms,
                        prompt_tokens=result.usage.prompt_tokens,
                        completion_tokens=result.usage.response_tokens,
                        total_tokens=result.usage.total_tokens,
                        retries=retries_on_provider,
                        was_fallback=was_fallback,
                    )
                    log_ai_event(
                        event_name="llm.router.generate",
                        category="llm_router",
                        status="fallback_ok" if was_fallback else "ok",
                        duration_ms=result.latency_ms,
                        metadata={
                            "provider": prov_name,
                            "model": result.model,
                            "task": request.task,
                            "fallback_used": was_fallback,
                            "fallback_from": primary_name if was_fallback else None,
                            "attempts": total_attempts,
                            "retries": retries_on_provider,
                            "total_tokens": result.usage.total_tokens,
                        },
                    )
                    return result
                except LLMProviderError as exc:
                    elapsed_ms = round((time.perf_counter() - attempt_started) * 1000, 2)
                    will_retry = exc.retryable and (attempt + 1 < max_attempts_per_provider)
                    if will_retry:
                        retries_on_provider += 1
                        delay = self._retry_delay(attempt)
                        logger.warning(
                            "llm_provider_retrying",
                            provider=prov_name,
                            model=resolved_model,
                            attempt=attempt + 1,
                            error_code=exc.error_code,
                            delay_seconds=round(delay, 3),
                        )
                        if delay > 0:
                            await asyncio.sleep(delay)
                        continue

                    self._health.record_failure(
                        prov_name,
                        error=exc.error_code,
                        latency_ms=elapsed_ms,
                    )
                    self._analytics.record_failure(
                        provider=prov_name,
                        model=resolved_model,
                        latency_ms=elapsed_ms,
                        retries=retries_on_provider,
                    )
                    logger.warning(
                        "llm_provider_failed_switching",
                        provider=prov_name,
                        model=resolved_model,
                        error_code=exc.error_code,
                        status_code=exc.status_code,
                    )
                    break
                except Exception as exc:
                    elapsed_ms = round((time.perf_counter() - attempt_started) * 1000, 2)
                    self._health.record_failure(
                        prov_name,
                        error=type(exc).__name__,
                        latency_ms=elapsed_ms,
                    )
                    self._analytics.record_failure(
                        provider=prov_name,
                        model=resolved_model,
                        latency_ms=elapsed_ms,
                        retries=retries_on_provider,
                    )
                    logger.warning(
                        "llm_provider_unexpected_error",
                        provider=prov_name,
                        error_type=type(exc).__name__,
                    )
                    break

        log_ai_event(
            event_name="llm.router.generate",
            category="llm_router",
            status="all_failed",
            metadata={"candidates": candidates, "task": request.task, "attempts": total_attempts},
        )
        raise ExternalServiceError(
            "AI service is temporarily unavailable across configured providers. "
            "Please try again shortly.",
            error_code="LLM_ALL_PROVIDERS_FAILED",
        )

    async def stream(
        self,
        request: LLMRequest,
        *,
        preferred_provider: str | None = None,
    ) -> AsyncIterator[LLMStreamChunk]:
        """Stream response chunks with retry & automatic fallback before first emitted delta."""
        candidates = self.select_candidates(
            task=request.task,
            preferred_provider=preferred_provider,
        )
        if not candidates:
            raise ExternalServiceError(
                "No AI providers are available.",
                error_code="LLM_NO_PROVIDERS",
            )

        primary_name = candidates[0]
        max_attempts_per_provider = max(1, self._settings.llm_retry_attempts)

        for candidate_idx, prov_name in enumerate(candidates):
            provider = self._providers[prov_name]
            scoped_req = self._effective_request(request, prov_name)
            resolved_model = provider.resolve_model(scoped_req.model, task=scoped_req.task)
            was_fallback = candidate_idx > 0
            retries_on_provider = 0

            for attempt in range(max_attempts_per_provider):
                started = time.perf_counter()
                emitted_any = False
                final_usage = None
                active_model = resolved_model

                try:
                    async for chunk in provider.stream(scoped_req):
                        emitted_any = True
                        active_model = chunk.model or active_model
                        if chunk.usage is not None:
                            final_usage = chunk.usage
                        yield LLMStreamChunk(
                            text=chunk.text,
                            provider=prov_name,
                            model=active_model,
                            usage=chunk.usage,
                            finish_reason=chunk.finish_reason,
                            fallback_used=was_fallback,
                            fallback_from=primary_name if was_fallback else None,
                        )

                    latency_ms = round((time.perf_counter() - started) * 1000, 2)
                    self._health.record_success(prov_name, latency_ms=latency_ms)
                    pt = final_usage.prompt_tokens if final_usage else 0
                    ct = final_usage.response_tokens if final_usage else 0
                    tt = final_usage.total_tokens if final_usage else 0
                    self._analytics.record_success(
                        provider=prov_name,
                        model=active_model,
                        latency_ms=latency_ms,
                        prompt_tokens=pt,
                        completion_tokens=ct,
                        total_tokens=tt,
                        retries=retries_on_provider,
                        was_fallback=was_fallback,
                    )
                    return
                except LLMProviderError as exc:
                    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
                    if emitted_any:
                        # Stream already sent chunks to client; cannot seamlessly rewind SSE
                        self._health.record_failure(
                            prov_name, error=exc.error_code, latency_ms=elapsed_ms
                        )
                        self._analytics.record_failure(
                            provider=prov_name,
                            model=active_model,
                            latency_ms=elapsed_ms,
                            retries=retries_on_provider,
                        )
                        raise ExternalServiceError(
                            "Streaming interrupted by upstream provider error.",
                            error_code="LLM_STREAM_INTERRUPTED",
                        ) from exc

                    if exc.retryable and (attempt + 1 < max_attempts_per_provider):
                        retries_on_provider += 1
                        delay = self._retry_delay(attempt)
                        if delay > 0:
                            await asyncio.sleep(delay)
                        continue

                    self._health.record_failure(
                        prov_name, error=exc.error_code, latency_ms=elapsed_ms
                    )
                    self._analytics.record_failure(
                        provider=prov_name,
                        model=active_model,
                        latency_ms=elapsed_ms,
                        retries=retries_on_provider,
                    )
                    break
                except Exception as exc:
                    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
                    self._health.record_failure(
                        prov_name, error=type(exc).__name__, latency_ms=elapsed_ms
                    )
                    self._analytics.record_failure(
                        provider=prov_name,
                        model=active_model,
                        latency_ms=elapsed_ms,
                        retries=retries_on_provider,
                    )
                    if emitted_any:
                        raise ExternalServiceError(
                            "Streaming interrupted unexpectedly.",
                            error_code="LLM_STREAM_INTERRUPTED",
                        ) from exc
                    break

        raise ExternalServiceError(
            "AI streaming is temporarily unavailable across configured providers.",
            error_code="LLM_ALL_PROVIDERS_FAILED",
        )

    async def count_tokens(
        self,
        request: LLMRequest,
        *,
        preferred_provider: str | None = None,
    ) -> tuple[str, str, int]:
        candidates = self.select_candidates(
            task=request.task,
            preferred_provider=preferred_provider,
        )
        for prov_name in candidates:
            provider = self._providers[prov_name]
            scoped = self._effective_request(request, prov_name)
            try:
                count = await provider.count_tokens(scoped)
                return (
                    prov_name,
                    provider.resolve_model(scoped.model, task=scoped.task),
                    count,
                )
            except Exception as exc:
                logger.warning(
                    "llm_count_tokens_failed",
                    provider=prov_name,
                    error=type(exc).__name__,
                )
        raise ExternalServiceError(
            "Unable to count tokens on configured AI providers.",
            error_code="LLM_TOKEN_COUNT_FAILED",
        )

    def list_providers(self) -> ProvidersListResponse:
        health_by_name = {h.provider: h.status for h in self._health.snapshot()}
        items: list[ProviderInfoResponse] = []
        for name, prov in self._providers.items():
            items.append(
                ProviderInfoResponse(
                    name=prov.name,
                    display_name=prov.display_name,
                    configured=prov.is_configured,
                    active=(name == self._active_provider),
                    default_model=(
                        self._active_model_override
                        if (name == self._active_provider and self._active_model_override)
                        else prov.default_model
                    ),
                    supported_models=list(prov.supported_models),
                    capabilities=ProviderCapabilitiesInfo(
                        tools=prov.supports_tools(),
                        vision=prov.supports_vision(),
                        json_mode=prov.supports_json(),
                        reasoning=prov.supports_reasoning(),
                    ),
                    health_status=health_by_name.get(name, "unknown"),
                )
            )
        return ProvidersListResponse(
            active_provider=self._active_provider,
            default_provider=self._settings.default_provider,
            fallback_enabled=self._settings.fallback_enabled,
            auto_provider_selection=self._settings.auto_provider_selection,
            providers=items,
        )

    async def get_health(self, *, refresh: bool = False) -> LLMHealthOverviewResponse:
        records = (
            await self._health.check_all() if refresh else self._health.snapshot()
        )
        return LLMHealthOverviewResponse(
            active_provider=self._active_provider,
            fallback_enabled=self._settings.fallback_enabled,
            monitor_enabled=self._settings.enable_provider_healthcheck,
            providers=records,
        )

    def list_models(self) -> list[ModelCatalogEntry]:
        entries: list[ModelCatalogEntry] = [
            ModelCatalogEntry(
                provider=spec.provider,
                model_id=spec.model_id,
                display_name=spec.display_name,
                supports_tools=spec.supports_tools,
                supports_vision=spec.supports_vision,
                supports_json=spec.supports_json,
                supports_reasoning=spec.supports_reasoning,
                context_window=spec.context_window,
                input_cost_per_1m_usd=spec.input_cost_per_1m_usd,
                output_cost_per_1m_usd=spec.output_cost_per_1m_usd,
                recommended_tasks=list(spec.recommended_tasks),
            )
            for spec in SUPPORTED_MODEL_CATALOG
        ]
        # Include live OpenRouter default/configured models if different from static catalog
        known_ids = {(e.provider, e.model_id) for e in entries}
        for prov in self._providers.values():
            for model_id in prov.supported_models:
                if (prov.name, model_id) not in known_ids:
                    entries.append(
                        ModelCatalogEntry(
                            provider=prov.name,
                            model_id=model_id,
                            display_name=f"{prov.display_name} ({model_id})",
                            supports_tools=prov.supports_tools(),
                            supports_vision=prov.supports_vision(),
                            supports_json=prov.supports_json(),
                            supports_reasoning=prov.supports_reasoning(),
                            context_window=128_000,
                            input_cost_per_1m_usd=0.25,
                            output_cost_per_1m_usd=1.00,
                            recommended_tasks=["chat"],
                        )
                    )
                    known_ids.add((prov.name, model_id))
        return entries

    def get_statistics(self) -> LLMStatisticsResponse:
        return self._analytics.snapshot(active_provider=self._active_provider)

    async def aclose(self) -> None:
        await self._health.stop()
        for prov in self._providers.values():
            await prov.aclose()


def build_default_providers(settings: Settings, gemini_client: Any) -> list[BaseLLMProvider]:
    """Instantiate all built-in Phase 8 LLM providers from settings."""
    from app.llm.providers import (
        GeminiProvider,
        GroqProvider,
        OpenAIProvider,
        OpenRouterProvider,
    )

    return [
        GeminiProvider(settings, gemini_client),
        OpenAIProvider(settings),
        GroqProvider(settings),
        OpenRouterProvider(settings),
    ]
