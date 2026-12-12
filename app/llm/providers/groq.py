"""Groq ultra-fast inference provider adapter (Llama, Qwen, Kimi)."""

from __future__ import annotations

import httpx

from app.config.settings import Settings
from app.llm.providers._openai_compat import OpenAICompatibleProvider


class GroqProvider(OpenAICompatibleProvider):
    """Groq OpenAI-compatible provider supporting Llama, Qwen, and Kimi models."""

    def __init__(
        self,
        settings: Settings,
        *,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        key = (
            settings.groq_api_key.get_secret_value()
            if settings.groq_api_key is not None
            else None
        )
        super().__init__(
            name="groq",
            display_name="Groq",
            base_url=settings.groq_base_url,
            api_key=key,
            default_model=settings.groq_default_model,
            supported_models=tuple(settings.groq_models),
            timeout_seconds=settings.gemini_timeout_seconds,
            supports_tools_flag=True,
            supports_vision_flag=False,
            supports_json_flag=True,
            supports_reasoning_flag=True,
            http_client=http_client,
        )

    def resolve_model(self, requested_model: str | None = None, *, task: str = "chat") -> str:
        if requested_model and requested_model.strip():
            return requested_model.strip()
        if task == "reasoning":
            for candidate in self.supported_models:
                if "qwen" in candidate or "kimi" in candidate:
                    return candidate
        return self.default_model
