"""Domain models, model catalog pricing, request types, and admin API schemas."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.models.schemas.chat import TokenUsage

ProviderName = Literal["gemini", "openai", "groq", "openrouter"]
TaskType = Literal["chat", "reasoning", "rag", "summary", "vision"]


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Catalog metadata and estimated pricing per 1M tokens for an LLM model."""

    provider: str
    model_id: str
    display_name: str
    supports_tools: bool = True
    supports_vision: bool = False
    supports_json: bool = True
    supports_reasoning: bool = False
    context_window: int = 128_000
    input_cost_per_1m_usd: float = 0.0
    output_cost_per_1m_usd: float = 0.0
    recommended_tasks: tuple[str, ...] = ("chat",)


SUPPORTED_MODEL_CATALOG: tuple[ModelSpec, ...] = (
    # Google Gemini
    ModelSpec(
        provider="gemini",
        model_id="gemini-2.5-flash",
        display_name="Gemini 2.5 Flash",
        supports_tools=True,
        supports_vision=True,
        supports_json=True,
        supports_reasoning=False,
        context_window=1_000_000,
        input_cost_per_1m_usd=0.15,
        output_cost_per_1m_usd=0.60,
        recommended_tasks=("chat", "rag", "summary", "vision"),
    ),
    ModelSpec(
        provider="gemini",
        model_id="gemini-2.5-pro",
        display_name="Gemini 2.5 Pro",
        supports_tools=True,
        supports_vision=True,
        supports_json=True,
        supports_reasoning=True,
        context_window=1_000_000,
        input_cost_per_1m_usd=1.25,
        output_cost_per_1m_usd=5.00,
        recommended_tasks=("reasoning", "vision", "rag"),
    ),
    # OpenAI
    ModelSpec(
        provider="openai",
        model_id="gpt-5",
        display_name="OpenAI GPT-5",
        supports_tools=True,
        supports_vision=True,
        supports_json=True,
        supports_reasoning=True,
        context_window=400_000,
        input_cost_per_1m_usd=1.25,
        output_cost_per_1m_usd=10.00,
        recommended_tasks=("reasoning", "vision", "chat"),
    ),
    ModelSpec(
        provider="openai",
        model_id="gpt-5-mini",
        display_name="OpenAI GPT-5 Mini",
        supports_tools=True,
        supports_vision=True,
        supports_json=True,
        supports_reasoning=True,
        context_window=400_000,
        input_cost_per_1m_usd=0.25,
        output_cost_per_1m_usd=2.00,
        recommended_tasks=("chat", "summary", "rag", "vision"),
    ),
    # Groq
    ModelSpec(
        provider="groq",
        model_id="llama-3.3-70b-versatile",
        display_name="Groq Llama 3.3 70B",
        supports_tools=True,
        supports_vision=False,
        supports_json=True,
        supports_reasoning=False,
        context_window=128_000,
        input_cost_per_1m_usd=0.59,
        output_cost_per_1m_usd=0.79,
        recommended_tasks=("chat", "summary", "rag"),
    ),
    ModelSpec(
        provider="groq",
        model_id="qwen/qwen3-32b",
        display_name="Groq Qwen 3 32B",
        supports_tools=True,
        supports_vision=False,
        supports_json=True,
        supports_reasoning=True,
        context_window=131_072,
        input_cost_per_1m_usd=0.29,
        output_cost_per_1m_usd=0.59,
        recommended_tasks=("reasoning", "chat"),
    ),
    ModelSpec(
        provider="groq",
        model_id="moonshotai/kimi-k2-instruct",
        display_name="Groq Kimi K2 Instruct",
        supports_tools=True,
        supports_vision=False,
        supports_json=True,
        supports_reasoning=True,
        context_window=131_072,
        input_cost_per_1m_usd=1.00,
        output_cost_per_1m_usd=3.00,
        recommended_tasks=("reasoning", "rag", "chat"),
    ),
    # OpenRouter (configurable)
    ModelSpec(
        provider="openrouter",
        model_id="openai/gpt-4o-mini",
        display_name="OpenRouter Configurable Model",
        supports_tools=True,
        supports_vision=True,
        supports_json=True,
        supports_reasoning=True,
        context_window=128_000,
        input_cost_per_1m_usd=0.15,
        output_cost_per_1m_usd=0.60,
        recommended_tasks=("chat", "summary", "reasoning", "vision"),
    ),
)

_CATALOG_BY_MODEL: dict[str, ModelSpec] = {m.model_id: m for m in SUPPORTED_MODEL_CATALOG}


def estimate_cost_usd(
    *,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> float:
    """Compute estimated USD cost using known model pricing table."""
    clean = model.removeprefix("models/")
    spec = _CATALOG_BY_MODEL.get(clean)
    if spec is None:
        # Fallback conservative blended estimate when custom model string is active
        in_rate, out_rate = 0.25, 1.00
    else:
        in_rate, out_rate = spec.input_cost_per_1m_usd, spec.output_cost_per_1m_usd
    cost = (prompt_tokens / 1_000_000.0) * in_rate + (completion_tokens / 1_000_000.0) * out_rate
    return round(cost, 8)


@dataclass(slots=True)
class LLMMessage:
    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(slots=True)
class LLMRequest:
    messages: list[LLMMessage]
    system_instruction: str | None = None
    model: str | None = None
    task: TaskType = "chat"
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    json_mode: bool = False
    raw_gemini_contents: Any = None


@dataclass(slots=True)
class LLMGenerationResponse:
    text: str
    provider: str
    model: str
    usage: TokenUsage = field(default_factory=TokenUsage)
    latency_ms: float = 0.0
    finish_reason: str | None = None
    fallback_used: bool = False
    fallback_from: str | None = None
    attempts: int = 1


@dataclass(slots=True)
class LLMStreamChunk:
    text: str
    provider: str
    model: str
    usage: TokenUsage | None = None
    finish_reason: str | None = None
    fallback_used: bool = False
    fallback_from: str | None = None
    event_type: str | None = None
    event_data: dict[str, Any] | None = None


class ProviderCapabilitiesInfo(BaseModel):
    tools: bool
    vision: bool
    json_mode: bool
    reasoning: bool


class ProviderInfoResponse(BaseModel):
    name: str
    display_name: str
    configured: bool
    active: bool
    default_model: str
    supported_models: list[str]
    capabilities: ProviderCapabilitiesInfo
    health_status: str = "unknown"


class ProvidersListResponse(BaseModel):
    active_provider: str
    default_provider: str
    fallback_enabled: bool
    auto_provider_selection: bool
    providers: list[ProviderInfoResponse]


class ProviderHealthRecord(BaseModel):
    provider: str
    configured: bool
    status: Literal["up", "degraded", "down", "disabled", "unknown"]
    availability_pct: float = Field(ge=0.0, le=100.0)
    latency_ms: float | None = None
    failures: int = 0
    consecutive_failures: int = 0
    total_checks: int = 0
    last_success: datetime | None = None
    last_checked: datetime | None = None
    last_error: str | None = None


class LLMHealthOverviewResponse(BaseModel):
    active_provider: str
    fallback_enabled: bool
    monitor_enabled: bool
    providers: list[ProviderHealthRecord]


class ModelCatalogEntry(BaseModel):
    provider: str
    model_id: str
    display_name: str
    supports_tools: bool
    supports_vision: bool
    supports_json: bool
    supports_reasoning: bool
    context_window: int
    input_cost_per_1m_usd: float
    output_cost_per_1m_usd: float
    recommended_tasks: list[str]


class ProviderStatisticsItem(BaseModel):
    provider: str
    model: str
    requests: int
    successes: int
    failures: int
    retries: int
    fallback_count: int
    avg_latency_ms: float
    last_latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    estimated_cost_usd: float


class LLMStatisticsResponse(BaseModel):
    active_provider: str
    total_requests: int
    total_failures: int
    total_retries: int
    total_fallbacks: int
    total_tokens: int
    total_estimated_cost_usd: float
    avg_latency_ms: float
    breakdown: list[ProviderStatisticsItem]


class SetProviderRequest(BaseModel):
    provider: ProviderName
    model: str | None = Field(default=None, min_length=1, max_length=160)


class SetProviderResponse(BaseModel):
    active_provider: str
    model: str
    fallback_enabled: bool
    auto_provider_selection: bool
    message: str
