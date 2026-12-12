"""Google Gemini provider adapter wrapping the singleton GeminiClient."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from typing import Any

from google.genai import types as genai_types

from app.config.settings import Settings
from app.core.exceptions import (
    AppError,
    AuthenticationError,
    ConfigurationError,
    RateLimitExceededError,
    ValidationAppError,
)
from app.llm.base import BaseLLMProvider
from app.llm.exceptions import (
    LLMProviderError,
    ProviderAuthError,
    ProviderBadRequestError,
    ProviderNetworkError,
    ProviderRateLimitError,
    ProviderServerError,
    ProviderTimeoutError,
)
from app.llm.models import LLMGenerationResponse, LLMRequest, LLMStreamChunk
from app.models.schemas.common import DependencyCheckResult
from app.services.gemini_client import GeminiClient


def _translate_gemini_error(exc: Exception) -> LLMProviderError:
    if isinstance(exc, ConfigurationError):
        return ProviderAuthError(str(exc), provider="gemini", status_code=401)
    if isinstance(exc, AuthenticationError):
        return ProviderAuthError(str(exc), provider="gemini", status_code=401)
    if isinstance(exc, RateLimitExceededError):
        return ProviderRateLimitError(str(exc), provider="gemini", status_code=429)
    if isinstance(exc, ValidationAppError):
        return ProviderBadRequestError(str(exc), provider="gemini", status_code=400)
    if isinstance(exc, AppError):
        msg_lower = exc.message.lower()
        if "timeout" in msg_lower or "timed out" in msg_lower:
            return ProviderTimeoutError(exc.message, provider="gemini")
        if "network" in msg_lower or "connection" in msg_lower:
            return ProviderNetworkError(exc.message, provider="gemini")
        return ProviderServerError(exc.message, provider="gemini", status_code=exc.status_code)
    return ProviderServerError(str(exc), provider="gemini", status_code=503)


class GeminiProvider(BaseLLMProvider):
    """Gemini provider preserving existing GeminiClient singleton & test hooks."""

    name = "gemini"
    display_name = "Google Gemini"

    def __init__(self, settings: Settings, gemini_client: GeminiClient) -> None:
        self._settings = settings
        self._gemini = gemini_client
        self.default_model = settings.gemini_default_model
        seen: list[str] = []
        for m in [
            "gemini-2.5-flash",
            "gemini-2.5-pro",
            settings.gemini_default_model,
            *settings.gemini_fallback_models,
        ]:
            clean = m.strip()
            if clean and clean not in seen:
                seen.append(clean)
        self.supported_models = tuple(seen)

    @property
    def is_configured(self) -> bool:
        return bool(getattr(self._gemini, "is_configured", True))

    def supports_tools(self) -> bool:
        return True

    def supports_vision(self) -> bool:
        return True

    def supports_json(self) -> bool:
        return True

    def supports_reasoning(self) -> bool:
        return True

    def resolve_model(self, requested_model: str | None = None, *, task: str = "chat") -> str:
        if requested_model and requested_model.strip():
            return requested_model.strip()
        if task == "reasoning":
            return "gemini-2.5-pro"
        return self.default_model

    def _to_gemini_contents(self, request: LLMRequest) -> Any:
        if request.raw_gemini_contents is not None:
            return request.raw_gemini_contents
        contents: list[genai_types.Content] = []
        for msg in request.messages:
            if msg.role == "system":
                continue
            role = "model" if msg.role == "assistant" else "user"
            contents.append(
                genai_types.Content(
                    role=role,
                    parts=[genai_types.Part.from_text(text=msg.content)],
                )
            )
        return contents

    async def generate(self, request: LLMRequest) -> LLMGenerationResponse:
        started = time.perf_counter()
        contents = self._to_gemini_contents(request)
        target_model = (
            request.model.strip()
            if request.model and request.model.strip()
            else ("gemini-2.5-pro" if request.task == "reasoning" else None)
        )
        try:
            if target_model is not None:
                res = await self._gemini.generate(contents, model=target_model)
            else:
                res = await self._gemini.generate(contents)
        except Exception as exc:
            raise _translate_gemini_error(exc) from exc

        return LLMGenerationResponse(
            text=res.text,
            provider=self.name,
            model=res.model,
            usage=res.usage,
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
            finish_reason=res.finish_reason,
        )

    async def stream(self, request: LLMRequest) -> AsyncIterator[LLMStreamChunk]:
        contents = self._to_gemini_contents(request)
        target_model = (
            request.model.strip()
            if request.model and request.model.strip()
            else ("gemini-2.5-pro" if request.task == "reasoning" else None)
        )
        try:
            iterator = (
                self._gemini.stream(contents, model=target_model)
                if target_model is not None
                else self._gemini.stream(contents)
            )
            async for chunk in iterator:
                yield LLMStreamChunk(
                    text=chunk.text,
                    provider=self.name,
                    model=chunk.model,
                    usage=chunk.usage,
                    finish_reason=chunk.finish_reason,
                )
        except Exception as exc:
            raise _translate_gemini_error(exc) from exc

    async def count_tokens(self, request: LLMRequest) -> int:
        contents = self._to_gemini_contents(request)
        if isinstance(contents, list) and len(contents) == 1 and not request.raw_gemini_contents:
            contents_arg: Any = contents
        else:
            contents_arg = contents
        try:
            return await self._gemini.count_tokens(contents_arg)
        except Exception as exc:
            raise _translate_gemini_error(exc) from exc

    async def health(self) -> DependencyCheckResult:
        return await self._gemini.health_check()
