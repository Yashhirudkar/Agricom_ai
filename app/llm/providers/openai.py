"""OpenAI GPT-5 / GPT-5-Mini LLM provider adapter."""

from __future__ import annotations

import httpx

from app.config.settings import Settings
from app.llm.providers._openai_compat import OpenAICompatibleProvider


class OpenAIProvider(OpenAICompatibleProvider):
    """OpenAI REST/SSE provider supporting gpt-5 and gpt-5-mini."""

    def __init__(
        self,
        settings: Settings,
        *,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        key = (
            settings.openai_api_key.get_secret_value()
            if settings.openai_api_key is not None
            else None
        )
        super().__init__(
            name="openai",
            display_name="OpenAI",
            base_url=settings.openai_base_url,
            api_key=key,
            default_model=settings.openai_default_model,
            supported_models=tuple(settings.openai_models),
            timeout_seconds=settings.gemini_timeout_seconds,
            use_max_completion_tokens=True,
            omit_sampling_for_models_prefix=("gpt-5", "o1", "o3", "o4"),
            supports_tools_flag=True,
            supports_vision_flag=True,
            supports_json_flag=True,
            supports_reasoning_flag=True,
            http_client=http_client,
        )

    def resolve_model(self, requested_model: str | None = None, *, task: str = "chat") -> str:
        if requested_model and requested_model.strip():
            return requested_model.strip()
        if task == "reasoning":
            return "gpt-5"
        return self.default_model
