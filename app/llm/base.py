"""Abstract base interface for pluggable enterprise LLM providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from app.llm.models import LLMGenerationResponse, LLMRequest, LLMStreamChunk
from app.models.schemas.common import DependencyCheckResult


class BaseLLMProvider(ABC):
    """Contract implemented by Gemini, OpenAI, Groq, OpenRouter, and future LLM providers."""

    name: str
    display_name: str
    default_model: str
    supported_models: tuple[str, ...]

    @property
    @abstractmethod
    def is_configured(self) -> bool:
        """Whether credentials required to call this provider are configured."""

    @abstractmethod
    async def generate(self, request: LLMRequest) -> LLMGenerationResponse:
        """Generate a complete response for a normalized LLMRequest."""

    @abstractmethod
    def stream(self, request: LLMRequest) -> AsyncIterator[LLMStreamChunk]:
        """Stream response chunks for a normalized LLMRequest."""

    @abstractmethod
    async def count_tokens(self, request: LLMRequest) -> int:
        """Return exact or accurately estimated token count for request messages."""

    @abstractmethod
    async def health(self) -> DependencyCheckResult:
        """Probe provider availability and latency."""

    @abstractmethod
    def supports_tools(self) -> bool:
        """Whether the provider supports structured function/tool calling."""

    @abstractmethod
    def supports_vision(self) -> bool:
        """Whether the provider supports multimodal image inputs."""

    @abstractmethod
    def supports_json(self) -> bool:
        """Whether the provider supports strict JSON output mode."""

    @abstractmethod
    def supports_reasoning(self) -> bool:
        """Whether the provider exposes reasoning-capable models."""

    def resolve_model(self, requested_model: str | None = None, *, task: str = "chat") -> str:
        """Select a concrete model for this provider given optional overrides and task type."""
        if requested_model and requested_model.strip():
            return requested_model.strip()
        return self.default_model

    async def aclose(self) -> None:
        """Release underlying HTTP clients or SDK handles on shutdown."""
        return None
