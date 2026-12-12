"""OpenRouter multi-model gateway provider adapter."""

from __future__ import annotations

import httpx

from app.config.settings import Settings
from app.llm.providers._openai_compat import OpenAICompatibleProvider


class OpenRouterProvider(OpenAICompatibleProvider):
    """OpenRouter REST/SSE gateway supporting configurable upstream models."""

    def __init__(
        self,
        settings: Settings,
        *,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        key = (
            settings.openrouter_api_key.get_secret_value()
            if settings.openrouter_api_key is not None
            else None
        )
        super().__init__(
            name="openrouter",
            display_name="OpenRouter",
            base_url=settings.openrouter_base_url,
            api_key=key,
            default_model=settings.openrouter_default_model,
            supported_models=tuple(settings.openrouter_models),
            timeout_seconds=settings.gemini_timeout_seconds,
            extra_headers={
                "HTTP-Referer": "https://agricom-erp.local",
                "X-Title": settings.app_name,
            },
            supports_tools_flag=True,
            supports_vision_flag=True,
            supports_json_flag=True,
            supports_reasoning_flag=True,
            http_client=http_client,
        )
