"""Comprehensive Unit & Integration Tests for Phase 8 — Multi AI Provider Router."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
from app.config.settings import AppEnvironment, Settings
from app.core.exceptions import ExternalServiceError
from app.llm.base import BaseLLMProvider
from app.llm.exceptions import (
    ProviderAuthError,
    ProviderNetworkError,
    ProviderQuotaError,
    ProviderRateLimitError,
    ProviderServerError,
    ProviderTimeoutError,
)
from app.llm.models import LLMGenerationResponse, LLMMessage, LLMRequest, LLMStreamChunk
from app.llm.providers.groq import GroqProvider
from app.llm.providers.openai import OpenAIProvider
from app.llm.providers.openrouter import OpenRouterProvider
from app.llm.router import LLMRouter
from app.main import create_app
from app.models.schemas.chat import TokenUsage
from app.models.schemas.common import DependencyCheckResult
from httpx import ASGITransport, AsyncClient

TEST_HEADERS = {"X-API-Key": "test-api-key-123"}


class _MockLLMProvider(BaseLLMProvider):
    """Controllable mock provider for testing retry, fallback, streaming, capabilities & health."""

    def __init__(
        self,
        *,
        name: str,
        default_model: str,
        supported_models: tuple[str, ...],
        configured: bool = True,
        vision: bool = True,
        reasoning: bool = True,
    ) -> None:
        self.name = name
        self.display_name = name.title()
        self.default_model = default_model
        self.supported_models = supported_models
        self._configured = configured
        self._vision = vision
        self._reasoning = reasoning
        self.calls: list[LLMRequest] = []
        self.generate_outcomes: list[Exception | str] = []
        self.stream_outcomes: list[Exception | list[str]] = []
        self.health_result = DependencyCheckResult(
            status="up" if configured else "disabled",
            latency_ms=8.5,
            detail="Mock healthy",
        )

    @property
    def is_configured(self) -> bool:
        return self._configured

    def supports_tools(self) -> bool:
        return True

    def supports_vision(self) -> bool:
        return self._vision

    def supports_json(self) -> bool:
        return True

    def supports_reasoning(self) -> bool:
        return self._reasoning

    def resolve_model(self, requested_model: str | None = None, *, task: str = "chat") -> str:
        if requested_model:
            return requested_model
        if task == "reasoning" and len(self.supported_models) > 1:
            return self.supported_models[0]
        return self.default_model

    async def generate(self, request: LLMRequest) -> LLMGenerationResponse:
        self.calls.append(request)
        if self.generate_outcomes:
            nxt = self.generate_outcomes.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            reply_text = nxt
        else:
            reply_text = f"Reply from {self.name}: {request.messages[-1].content}"

        resolved = self.resolve_model(request.model, task=request.task)
        return LLMGenerationResponse(
            text=reply_text,
            provider=self.name,
            model=resolved,
            usage=TokenUsage(prompt_tokens=20, response_tokens=15, total_tokens=35),
            latency_ms=12.4,
            finish_reason="stop",
        )

    async def stream(self, request: LLMRequest) -> AsyncIterator[LLMStreamChunk]:
        self.calls.append(request)
        resolved = self.resolve_model(request.model, task=request.task)
        if self.stream_outcomes:
            nxt = self.stream_outcomes.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            chunks = nxt
        else:
            chunks = ["Chunk1 ", f"from {self.name}"]

        for idx, text in enumerate(chunks):
            usage = (
                TokenUsage(prompt_tokens=10, response_tokens=8, total_tokens=18)
                if idx == len(chunks) - 1
                else None
            )
            yield LLMStreamChunk(
                text=text,
                provider=self.name,
                model=resolved,
                usage=usage,
            )

    async def count_tokens(self, request: LLMRequest) -> int:
        return sum(len(m.content) for m in request.messages)

    async def health(self) -> DependencyCheckResult:
        return self.health_result


def _multi_provider_settings(**overrides: Any) -> Settings:
    data: dict[str, Any] = {
        "app_env": AppEnvironment.TEST,
        "api_keys": ["test-api-key-123"],
        "gemini_api_key": "fake-google-key",
        "openai_api_key": "fake-openai-key",
        "groq_api_key": "fake-groq-key",
        "openrouter_api_key": "fake-openrouter-key",
        "default_provider": "gemini",
        "fallback_enabled": True,
        "auto_provider_selection": True,
        "enable_provider_healthcheck": False,
        "llm_retry_attempts": 2,
        "llm_retry_backoff_seconds": 0.0,
    }
    data.update(overrides)
    return Settings(**data)


def _build_mock_router(settings: Settings) -> tuple[LLMRouter, dict[str, _MockLLMProvider]]:
    providers = {
        "gemini": _MockLLMProvider(
            name="gemini",
            default_model="gemini-2.5-flash",
            supported_models=("gemini-2.5-pro", "gemini-2.5-flash"),
            vision=True,
            reasoning=True,
        ),
        "openai": _MockLLMProvider(
            name="openai",
            default_model="gpt-5-mini",
            supported_models=("gpt-5", "gpt-5-mini"),
            vision=True,
            reasoning=True,
        ),
        "groq": _MockLLMProvider(
            name="groq",
            default_model="llama-3.3-70b-versatile",
            supported_models=(
                "qwen/qwen3-32b",
                "llama-3.3-70b-versatile",
                "moonshotai/kimi-k2-instruct",
            ),
            vision=False,
            reasoning=True,
        ),
        "openrouter": _MockLLMProvider(
            name="openrouter",
            default_model="openai/gpt-4o-mini",
            supported_models=("openai/gpt-4o-mini",),
            vision=True,
            reasoning=True,
        ),
    }
    router = LLMRouter(settings=settings, providers=list(providers.values()))
    return router, providers


# ---------------------------------------------------------------------------
# 1. Provider HTTPX Adapters (OpenAI, Groq, OpenRouter) + Error Mapping
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_openai_compatible_providers_rest_sse_health_and_errors() -> None:
    settings = _multi_provider_settings()

    # Mock OpenAI REST & SSE
    async def _openai_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "gpt-5"}]})
        payload = json.loads(request.content.decode("utf-8"))
        assert "max_completion_tokens" in payload
        assert "temperature" not in payload  # gpt-5 reasoning safe omission
        if payload.get("stream"):
            sse = (
                'data: {"model":"gpt-5","choices":[{"delta":{"content":"Hello "}}]}\n\n'
                'data: {"model":"gpt-5","choices":[{"delta":{"content":"GPT-5"}}],'
                '"usage":{"prompt_tokens":12,"completion_tokens":8,"total_tokens":20}}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(200, text=sse)
        return httpx.Response(
            200,
            json={
                "model": "gpt-5-mini",
                "choices": [{"message": {"content": "OpenAI OK"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens":15, "completion_tokens":5, "total_tokens": 20},
            },
        )

    oa_client = httpx.AsyncClient(
        base_url="https://api.openai.com/v1",
        transport=httpx.MockTransport(_openai_handler),
    )
    oa = OpenAIProvider(settings, http_client=oa_client)
    req = LLMRequest(
        messages=[LLMMessage(role="user", content="Hello")],
        max_tokens=256,
        temperature=0.3,
    )
    res = await oa.generate(req)
    assert res.text == "OpenAI OK"
    assert res.provider == "openai"
    assert res.usage.total_tokens == 20

    reason_req = LLMRequest(
        messages=[LLMMessage(role="user", content="Hi")],
        task="reasoning",
        max_tokens=256,
    )
    chunks = [c async for c in oa.stream(reason_req)]
    assert "".join(c.text for c in chunks) == "Hello GPT-5"
    assert chunks[-1].usage is not None and chunks[-1].usage.total_tokens == 20
    assert (await oa.health()).status == "up"
    await oa.aclose()

    # Mock Groq 429 & OpenRouter 401/402
    async def _groq_429(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": "Rate limit hit"}})

    gq = GroqProvider(
        settings,
        http_client=httpx.AsyncClient(
            base_url="https://api.groq.com/openai/v1",
            transport=httpx.MockTransport(_groq_429),
        ),
    )
    with pytest.raises(ProviderRateLimitError):
        await gq.generate(req)
    assert gq.resolve_model(task="reasoning") == "qwen/qwen3-32b"
    assert gq.supports_vision() is False
    await gq.aclose()

    async def _or_quota(request: httpx.Request) -> httpx.Response:
        return httpx.Response(402, json={"error": {"message": "Insufficient credits"}})

    orr = OpenRouterProvider(
        settings,
        http_client=httpx.AsyncClient(
            base_url="https://openrouter.ai/api/v1",
            transport=httpx.MockTransport(_or_quota),
        ),
    )
    with pytest.raises(ProviderQuotaError):
        await orr.generate(req)
    await orr.aclose()


# ---------------------------------------------------------------------------
# 2. Retry, Multi-Provider Fallback & Error Sanitization
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_router_retries_transient_error_and_succeeds_on_primary() -> None:
    router, providers = _build_mock_router(_multi_provider_settings(llm_retry_attempts=2))
    providers["gemini"].generate_outcomes = [
        ProviderRateLimitError("429 temporary", provider="gemini"),
        "Recovered on second attempt",
    ]
    res = await router.generate(LLMRequest(messages=[LLMMessage(role="user", content="Ping")]))
    assert res.provider == "gemini"
    assert res.text == "Recovered on second attempt"
    assert res.fallback_used is False
    assert res.attempts == 2
    assert len(providers["openai"].calls) == 0
    stats = router.get_statistics()
    assert stats.total_retries == 1
    assert stats.total_fallbacks == 0


@pytest.mark.asyncio
async def test_router_multi_hop_fallback_and_analytics_tracking() -> None:
    router, providers = _build_mock_router(_multi_provider_settings(llm_retry_attempts=2))
    # Provider 1 (gemini) fails twice on 503
    providers["gemini"].generate_outcomes = [
        ProviderServerError("503 overloaded", provider="gemini", status_code=503),
        ProviderTimeoutError("timeout", provider="gemini"),
    ]
    # Provider 2 (openai) fails with 401 auth (no retry, immediate fallback)
    providers["openai"].generate_outcomes = [
        ProviderAuthError("bad openai key", provider="openai"),
    ]
    # Provider 3 (groq) succeeds!
    providers["groq"].generate_outcomes = ["Handled cleanly by Groq"]

    res = await router.generate(
        LLMRequest(messages=[LLMMessage(role="user", content="Export check")])
    )
    assert res.provider == "groq"
    assert res.text == "Handled cleanly by Groq"
    assert res.fallback_used is True
    assert res.fallback_from == "gemini"
    assert len(providers["gemini"].calls) == 2
    assert len(providers["openai"].calls) == 1
    assert len(providers["groq"].calls) == 1

    stats = router.get_statistics()
    assert stats.total_fallbacks == 1
    assert stats.total_failures == 2
    assert stats.total_retries == 1
    assert stats.total_estimated_cost_usd > 0


@pytest.mark.asyncio
async def test_router_sanitizes_errors_when_all_providers_fail() -> None:
    router, providers = _build_mock_router(_multi_provider_settings(llm_retry_attempts=1))
    providers["gemini"].generate_outcomes = [RuntimeError("SECRET_INTERNAL_STACK_KEY=sk-123")]
    providers["openai"].generate_outcomes = [ProviderNetworkError("dns down", provider="openai")]
    providers["groq"].generate_outcomes = [
        ProviderServerError("500 internal", provider="groq", status_code=500)
    ]
    providers["openrouter"].generate_outcomes = [
        ProviderRateLimitError("429", provider="openrouter")
    ]

    with pytest.raises(ExternalServiceError) as exc_info:
        await router.generate(LLMRequest(messages=[LLMMessage(role="user", content="Hello")]))

    assert exc_info.value.error_code == "LLM_ALL_PROVIDERS_FAILED"
    assert "sk-123" not in str(exc_info.value.message)
    assert "SECRET_INTERNAL_STACK_KEY" not in str(exc_info.value.message)


@pytest.mark.asyncio
async def test_router_disabled_fallback_stops_after_primary() -> None:
    router, providers = _build_mock_router(
        _multi_provider_settings(fallback_enabled=False, llm_retry_attempts=2)
    )
    providers["gemini"].generate_outcomes = [
        ProviderServerError("503", provider="gemini"),
        ProviderServerError("503", provider="gemini"),
    ]
    with pytest.raises(ExternalServiceError):
        await router.generate(LLMRequest(messages=[LLMMessage(role="user", content="Test")]))
    assert len(providers["openai"].calls) == 0


# ---------------------------------------------------------------------------
# 3. Task Auto Selection & Pluggable Providers
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_auto_provider_selection_and_pluggable_provider() -> None:
    router, providers = _build_mock_router(_multi_provider_settings(auto_provider_selection=True))

    # reasoning -> prefers OpenAI gpt-5
    r_reason = await router.generate(
        LLMRequest(messages=[LLMMessage(role="user", content="Solve")], task="reasoning")
    )
    assert r_reason.provider == "openai"
    assert r_reason.model == "gpt-5"

    # vision -> excludes groq even when groq is active provider!
    router.set_active_provider("groq")
    candidates = router.select_candidates(task="vision")
    assert "groq" not in candidates
    assert candidates[0] == "gemini"

    # Pluggable custom provider
    custom = _MockLLMProvider(
        name="custom-deepseek",
        default_model="deepseek-chat",
        supported_models=("deepseek-chat",),
    )
    router.register_provider(custom)
    res = await router.generate(
        LLMRequest(messages=[LLMMessage(role="user", content="Hi")]),
        preferred_provider="custom-deepseek",
    )
    assert res.provider == "custom-deepseek"


# ---------------------------------------------------------------------------
# 4. Streaming Fallback & Health Monitor Lifecycle
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_streaming_automatic_fallback_before_first_delta() -> None:
    router, providers = _build_mock_router(_multi_provider_settings(llm_retry_attempts=1))
    providers["gemini"].stream_outcomes = [ProviderRateLimitError("429", provider="gemini")]
    providers["openai"].stream_outcomes = [["Hi ", "via OpenAI fallback"]]

    collected = [
        c
        async for c in router.stream(
            LLMRequest(messages=[LLMMessage(role="user", content="Stream please")])
        )
    ]
    assert "".join(c.text for c in collected) == "Hi via OpenAI fallback"
    assert collected[0].provider == "openai"
    assert collected[0].fallback_used is True
    assert collected[0].fallback_from == "gemini"


@pytest.mark.asyncio
async def test_health_monitor_tracks_status_failures_and_background_lifecycle() -> None:
    router, providers = _build_mock_router(
        _multi_provider_settings(
            enable_provider_healthcheck=True,
            provider_healthcheck_interval_seconds=5.0,
        )
    )
    providers["groq"].health_result = DependencyCheckResult(
        status="down", latency_ms=250.0, detail="Connection refused"
    )
    await router.health_monitor.start()
    try:
        assert router.health_monitor.is_running is True
        await router.health_monitor.check_all()
        await router.health_monitor.check_all()  # 2 consecutive failures -> down
        overview = await router.get_health(refresh=False)
        by_name = {h.provider: h for h in overview.providers}
        assert by_name["gemini"].status == "up"
        assert by_name["gemini"].last_success is not None
        assert by_name["groq"].status == "down"
        assert by_name["groq"].failures >= 2
    finally:
        await router.aclose()
    assert router.health_monitor.is_running is False


# ---------------------------------------------------------------------------
# 5. FastAPI Admin APIs & Chat Integration Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_llm_admin_endpoints_and_chat_routing_integration() -> None:
    settings = _multi_provider_settings()
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        router, _ = _build_mock_router(settings)
        app.state.container.llm_router = router
        app.state.container.chat_service._router = router
        app.state.container.provider_health_monitor = router.health_monitor
        app.state.container.llm_analytics = router.analytics

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            # 1. List providers
            p_resp = await client.get("/api/v1/llm/providers", headers=TEST_HEADERS)
            assert p_resp.status_code == 200
            p_data = p_resp.json()
            assert p_data["active_provider"] == "gemini"
            assert {p["name"] for p in p_data["providers"]} == {
                "gemini",
                "openai",
                "groq",
                "openrouter",
            }

            # 2. Models catalog
            m_resp = await client.get("/api/v1/llm/models", headers=TEST_HEADERS)
            assert m_resp.status_code == 200
            model_ids = {m["model_id"] for m in m_resp.json()}
            assert {"gemini-2.5-flash", "gemini-2.5-pro", "gpt-5", "gpt-5-mini"}.issubset(model_ids)
            assert any("llama" in mid for mid in model_ids)
            assert any("qwen" in mid for mid in model_ids)
            assert any("kimi" in mid for mid in model_ids)

            # 3. Switch active provider via POST /api/v1/llm/provider
            sw_resp = await client.post(
                "/api/v1/llm/provider",
                headers=TEST_HEADERS,
                json={"provider": "groq", "model": "qwen/qwen3-32b"},
            )
            assert sw_resp.status_code == 200
            assert sw_resp.json()["active_provider"] == "groq"
            assert sw_resp.json()["model"] == "qwen/qwen3-32b"

            # 4. Standard /api/v1/chat uses newly selected active provider
            c_resp = await client.post(
                "/api/v1/chat",
                headers=TEST_HEADERS,
                json={"message": "Summarize Incoterms CFR in one sentence"},
            )
            assert c_resp.status_code == 200
            c_json = c_resp.json()
            assert c_json["provider"] == "groq"
            assert c_json["model"] == "qwen/qwen3-32b"

            # 5. Streaming /api/v1/chat/stream works seamlessly through router
            s_resp = await client.post(
                "/api/v1/chat/stream",
                headers=TEST_HEADERS,
                json={"message": "Stream check", "provider": "openrouter"},
            )
            assert s_resp.status_code == 200
            assert '"provider": "openrouter"' in s_resp.text

            # 6. Health & Statistics endpoints reflect calls
            h_resp = await client.get("/api/v1/llm/health?refresh=true", headers=TEST_HEADERS)
            assert h_resp.status_code == 200
            assert len(h_resp.json()["providers"]) == 4

            st_resp = await client.get("/api/v1/llm/statistics", headers=TEST_HEADERS)
            assert st_resp.status_code == 200
            st_data = st_resp.json()
            assert st_data["total_requests"] >= 2
            assert st_data["total_tokens"] > 0
