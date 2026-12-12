"""Reusable singleton Google Gemini async client with retries, timeouts, and health checks."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from app.config.settings import Settings
from app.core.exceptions import (
    AuthenticationError,
    ConfigurationError,
    ExternalServiceError,
    RateLimitExceededError,
    ValidationAppError,
)
from app.core.logging import get_logger
from app.models.schemas.chat import TokenUsage
from app.models.schemas.common import DependencyCheckResult
from app.utils.retry import retry_async

logger = get_logger("agricom.ai.gemini")


@dataclass(slots=True)
class GeminiGenerationResult:
    text: str
    model: str
    usage: TokenUsage
    finish_reason: str | None = None


@dataclass(slots=True)
class GeminiStreamChunk:
    text: str
    model: str
    usage: TokenUsage | None = None
    finish_reason: str | None = None


class _TransientGeminiError(Exception):
    """Internal wrapper marking transient 429/5xx/network errors as retryable."""


class GeminiClient:
    """Singleton-style async wrapper over google-genai SDK."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client: genai.Client | None = None
        self._init_lock = asyncio.Lock()

    @property
    def is_configured(self) -> bool:
        return bool(
            self._settings.gemini_api_key
            and self._settings.gemini_api_key.get_secret_value().strip()
        )

    async def _get_sdk_client(self) -> genai.Client:
        if not self.is_configured:
            raise ConfigurationError(
                "GEMINI_API_KEY is not configured.",
                error_code="GEMINI_API_KEY_MISSING",
            )
        if self._client is None:
            async with self._init_lock:
                if self._client is None:
                    assert self._settings.gemini_api_key is not None
                    timeout_ms = max(1000, int(self._settings.gemini_timeout_seconds * 1000))
                    self._client = genai.Client(
                        api_key=self._settings.gemini_api_key.get_secret_value().strip(),
                        http_options=genai_types.HttpOptions(timeout=timeout_ms),
                    )
        return self._client

    def build_safety_settings(self) -> list[genai_types.SafetySetting]:
        """Convert configured safety map into google-genai SafetySetting objects."""
        safety_list: list[genai_types.SafetySetting] = []
        for raw_cat, raw_thresh in self._settings.gemini_safety_settings.items():
            try:
                category = genai_types.HarmCategory(raw_cat)
                threshold = genai_types.HarmBlockThreshold(raw_thresh)
            except ValueError as exc:
                raise ConfigurationError(
                    f"Invalid Gemini safety setting: {raw_cat}={raw_thresh}",
                    error_code="INVALID_GEMINI_SAFETY_SETTING",
                ) from exc
            safety_list.append(
                genai_types.SafetySetting(category=category, threshold=threshold)
            )
        return safety_list

    def build_generation_config(self) -> genai_types.GenerateContentConfig:
        """Build GenerateContentConfig directly from Settings."""
        return genai_types.GenerateContentConfig(
            system_instruction=self._settings.gemini_system_instruction,
            temperature=self._settings.gemini_temperature,
            top_p=self._settings.gemini_top_p,
            top_k=self._settings.gemini_top_k,
            max_output_tokens=self._settings.gemini_max_output_tokens,
            safety_settings=self.build_safety_settings() or None,
        )

    def _map_api_error(self, exc: genai_errors.APIError) -> Exception:
        status_code = getattr(exc, "code", None) or 502
        message = str(exc)
        if status_code == 429:
            return RateLimitExceededError(
                f"Gemini API rate limit exceeded: {message}",
                error_code="GEMINI_RATE_LIMITED",
            )
        if status_code in (401, 403):
            return AuthenticationError(
                "Gemini API authentication failed.",
                error_code="GEMINI_AUTH_FAILED",
            )
        if status_code == 400:
            return ValidationAppError(
                f"Gemini rejected request payload: {message}",
                error_code="GEMINI_BAD_REQUEST",
            )
        return ExternalServiceError(
            f"Gemini API error ({status_code}): {message}",
            error_code="GEMINI_API_ERROR",
        )

    def _extract_usage(self, response: Any) -> TokenUsage:
        meta = getattr(response, "usage_metadata", None)
        if not meta:
            return TokenUsage()
        prompt = int(getattr(meta, "prompt_token_count", 0) or 0)
        resp = int(getattr(meta, "response_token_count", 0) or 0)
        total = int(getattr(meta, "total_token_count", 0) or (prompt + resp))
        return TokenUsage(prompt_tokens=prompt, response_tokens=resp, total_tokens=total)

    def _extract_finish_reason(self, response: Any) -> str | None:
        candidates = getattr(response, "candidates", None) or []
        if not candidates:
            return None
        reason = getattr(candidates[0], "finish_reason", None)
        return str(reason) if reason is not None else None

    def _candidate_models(self, explicit_model: str | None) -> list[str]:
        if explicit_model:
            return [explicit_model]
        ordered = [
            self._settings.gemini_default_model,
            *self._settings.gemini_fallback_models,
        ]
        deduped: list[str] = []
        for item in ordered:
            cleaned = item.strip()
            if cleaned and cleaned not in deduped:
                deduped.append(cleaned)
        return deduped

    async def _run_with_retry(self, operation_name: str, coro_factory: Any) -> Any:
        timeout_guard = self._settings.gemini_timeout_seconds + 2.0

        async def _attempt() -> Any:
            try:
                return await asyncio.wait_for(coro_factory(), timeout=timeout_guard)
            except genai_errors.APIError as exc:
                code = getattr(exc, "code", None)
                if code == 429 or (isinstance(code, int) and code >= 500):
                    raise _TransientGeminiError(str(exc)) from exc
                raise self._map_api_error(exc) from exc
            except (httpx.TransportError, TimeoutError, ConnectionError) as exc:
                raise _TransientGeminiError(str(exc)) from exc

        return await retry_async(
            _attempt,
            max_attempts=self._settings.retry_max_attempts,
            initial_backoff_seconds=self._settings.retry_initial_backoff_seconds,
            max_backoff_seconds=self._settings.retry_max_backoff_seconds,
            jitter_seconds=self._settings.retry_jitter_seconds,
            retry_on=(_TransientGeminiError,),
            operation_name=operation_name,
        )

    async def generate(
        self,
        contents: Any,
        *,
        model: str | None = None,
        config: genai_types.GenerateContentConfig | None = None,
    ) -> GeminiGenerationResult:
        """Generate a complete response from Gemini with retries, timeouts, and model fallback."""
        sdk = await self._get_sdk_client()
        gen_config = config or self.build_generation_config()
        candidates = self._candidate_models(model)

        last_transient: _TransientGeminiError | None = None
        for idx, candidate_model in enumerate(candidates):
            try:
                response = await self._run_with_retry(
                    f"gemini.generate_content:{candidate_model}",
                    lambda m=candidate_model: sdk.aio.models.generate_content(
                        model=m,
                        contents=contents,
                        config=gen_config,
                    ),
                )
                text = getattr(response, "text", None) or ""
                return GeminiGenerationResult(
                    text=text,
                    model=getattr(response, "model_version", None) or candidate_model,
                    usage=self._extract_usage(response),
                    finish_reason=self._extract_finish_reason(response),
                )
            except _TransientGeminiError as exc:
                last_transient = exc
                if idx + 1 < len(candidates):
                    logger.warning(
                        "gemini_model_fallback",
                        operation="generate",
                        failed_model=candidate_model,
                        fallback_model=candidates[idx + 1],
                        error=str(exc),
                    )
                    continue

        raise ExternalServiceError(
            f"Gemini API failed after retries and fallbacks: {last_transient}",
            error_code="GEMINI_UNAVAILABLE",
        ) from last_transient

    async def stream(
        self,
        contents: Any,
        *,
        model: str | None = None,
        config: genai_types.GenerateContentConfig | None = None,
    ) -> AsyncIterator[GeminiStreamChunk]:
        """Yield incremental Gemini chunks with pre-first-chunk retry and model fallback."""
        sdk = await self._get_sdk_client()
        gen_config = config or self.build_generation_config()
        candidates = self._candidate_models(model)
        timeout_guard = self._settings.gemini_timeout_seconds + 2.0

        last_transient: Exception | None = None
        for idx, candidate_model in enumerate(candidates):
            max_attempts = self._settings.retry_max_attempts
            attempt = 0

            while attempt < max_attempts:
                attempt += 1
                emitted_any = False
                try:
                    stream_iter = await asyncio.wait_for(
                        sdk.aio.models.generate_content_stream(
                            model=candidate_model,
                            contents=contents,
                            config=gen_config,
                        ),
                        timeout=timeout_guard,
                    )
                    async for chunk in stream_iter:
                        chunk_text = getattr(chunk, "text", None) or ""
                        usage = (
                            self._extract_usage(chunk)
                            if getattr(chunk, "usage_metadata", None) is not None
                            else None
                        )
                        if chunk_text:
                            emitted_any = True
                        yield GeminiStreamChunk(
                            text=chunk_text,
                            model=getattr(chunk, "model_version", None) or candidate_model,
                            usage=usage,
                            finish_reason=self._extract_finish_reason(chunk),
                        )
                    return
                except genai_errors.APIError as exc:
                    code = getattr(exc, "code", None)
                    is_transient = code == 429 or (isinstance(code, int) and code >= 500)
                    if not is_transient or emitted_any:
                        raise self._map_api_error(exc) from exc
                    last_transient = exc
                except (httpx.TransportError, TimeoutError, ConnectionError) as exc:
                    if emitted_any:
                        raise ExternalServiceError(
                            f"Gemini stream interrupted: {exc}",
                            error_code="GEMINI_STREAM_ERROR",
                        ) from exc
                    last_transient = exc

                if attempt < max_attempts:
                    delay = min(
                        self._settings.retry_initial_backoff_seconds * (2 ** (attempt - 1)),
                        self._settings.retry_max_backoff_seconds,
                    )
                    logger.warning(
                        "gemini_stream_retry_scheduled",
                        model=candidate_model,
                        attempt=attempt,
                        max_attempts=max_attempts,
                        sleep_seconds=round(delay, 3),
                        error=str(last_transient),
                    )
                    await asyncio.sleep(delay)

            if idx + 1 < len(candidates):
                logger.warning(
                    "gemini_model_fallback",
                    operation="stream",
                    failed_model=candidate_model,
                    fallback_model=candidates[idx + 1],
                    error=str(last_transient),
                )

        raise ExternalServiceError(
            f"Gemini streaming failed after retries and fallbacks: {last_transient}",
            error_code="GEMINI_UNAVAILABLE",
        ) from last_transient

    async def count_tokens(self, contents: Any, *, model: str | None = None) -> int:
        """Count prompt tokens using Gemini's token counter endpoint."""
        sdk = await self._get_sdk_client()
        target_model = model or self._settings.gemini_default_model
        try:
            response = await self._run_with_retry(
                "gemini.count_tokens",
                lambda: sdk.aio.models.count_tokens(model=target_model, contents=contents),
            )
            return int(getattr(response, "total_tokens", 0) or 0)
        except _TransientGeminiError as exc:
            raise ExternalServiceError(
                f"Gemini token counting failed after retries: {exc}",
                error_code="GEMINI_UNAVAILABLE",
            ) from exc

    async def health_check(self) -> DependencyCheckResult:
        """Verify Gemini API key and model reachability with zero inference token spend."""
        if not self.is_configured:
            return DependencyCheckResult(
                status="disabled",
                detail="GEMINI_API_KEY is not configured.",
                metadata={"model": self._settings.gemini_default_model},
            )

        started = time.perf_counter()
        try:
            sdk = await self._get_sdk_client()
            model_info = await asyncio.wait_for(
                sdk.aio.models.get(model=self._settings.gemini_default_model),
                timeout=min(self._settings.gemini_timeout_seconds, 10.0),
            )
            latency = round((time.perf_counter() - started) * 1000, 2)
            return DependencyCheckResult(
                status="up",
                latency_ms=latency,
                detail="Gemini API reachable.",
                metadata={
                    "model": getattr(model_info, "name", None)
                    or self._settings.gemini_default_model,
                },
            )
        except Exception as exc:
            latency = round((time.perf_counter() - started) * 1000, 2)
            logger.warning("gemini_health_check_failed", error=str(exc), latency_ms=latency)
            return DependencyCheckResult(
                status="down",
                latency_ms=latency,
                detail=f"{type(exc).__name__}: {exc}",
                metadata={"model": self._settings.gemini_default_model},
            )

    async def embed_texts(
        self,
        texts: list[str],
        *,
        model: str | None = None,
        task_type: str = "RETRIEVAL_DOCUMENT",
        output_dimensionality: int | None = None,
    ) -> list[list[float]]:
        """Generate vector embeddings for one or more texts using Gemini embed_content."""
        if not texts:
            return []
        target_model = (model or self._settings.gemini_embedding_model).strip()
        target_dim = output_dimensionality or self._settings.vector_dimensions
        sdk = await self._get_sdk_client()
        config = genai_types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=target_dim,
        )

        async def _call() -> Any:
            return await sdk.aio.models.embed_content(
                model=target_model,
                contents=texts,
                config=config,
            )

        response = await self._run_with_retry("gemini.embed_content", _call)
        embeddings = getattr(response, "embeddings", None) or []
        vectors: list[list[float]] = []
        for entry in embeddings:
            values = list(getattr(entry, "values", None) or [])
            if not values:
                raise ExternalServiceError(
                    "Gemini returned an empty embedding vector.",
                    error_code="GEMINI_EMPTY_EMBEDDING",
                )
            vectors.append([float(v) for v in values])
        if len(vectors) != len(texts):
            raise ExternalServiceError(
                f"Gemini returned {len(vectors)} embeddings for {len(texts)} inputs.",
                error_code="GEMINI_EMBEDDING_COUNT_MISMATCH",
            )
        return vectors

    async def aclose(self) -> None:
        if self._client is not None:
            try:
                await self._client.aio.aclose()
            except Exception as exc:
                logger.warning("gemini_client_close_warning", error=str(exc))
            finally:
                self._client = None
