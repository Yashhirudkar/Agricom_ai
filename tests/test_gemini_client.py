"""Unit tests for singleton GeminiClient: config building, retries, errors, and health check."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from app.config.settings import AppEnvironment, Settings
from app.core.exceptions import (
    AuthenticationError,
    ConfigurationError,
    ExternalServiceError,
    RateLimitExceededError,
)
from app.services.gemini_client import GeminiClient
from google.genai import errors as genai_errors


def _gemini_settings(**overrides: object) -> Settings:
    base: dict[str, object] = {
        "app_env": AppEnvironment.TEST,
        "api_keys": ["test-key"],
        "gemini_api_key": "fake-gemini-key-for-unit-test",
        "gemini_default_model": "gemini-2.0-flash",
        "gemini_temperature": 0.4,
        "gemini_top_p": 0.9,
        "gemini_top_k": 32,
        "gemini_max_output_tokens": 1024,
        "retry_max_attempts": 3,
        "retry_initial_backoff_seconds": 0.05,
        "retry_max_backoff_seconds": 0.1,
        "retry_jitter_seconds": 0.0,
    }
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


def test_build_generation_config_reads_settings() -> None:
    client = GeminiClient(_gemini_settings())
    cfg = client.build_generation_config()
    assert cfg.temperature == 0.4
    assert cfg.top_p == 0.9
    assert cfg.top_k == 32
    assert cfg.max_output_tokens == 1024
    assert cfg.safety_settings is not None
    assert len(cfg.safety_settings) == 4


@pytest.mark.asyncio
async def test_missing_api_key_raises_configuration_error() -> None:
    client = GeminiClient(_gemini_settings(gemini_api_key=None))
    with pytest.raises(ConfigurationError) as exc_info:
        await client.generate("hello")
    assert exc_info.value.error_code == "GEMINI_API_KEY_MISSING"


@pytest.mark.asyncio
async def test_generate_retries_transient_429_and_succeeds() -> None:
    client = GeminiClient(_gemini_settings())
    calls = 0

    class _FakeAsyncModels:
        async def generate_content(self, *, model: str, contents: object, config: object) -> object:
            nonlocal calls
            calls += 1
            if calls < 3:
                raise genai_errors.APIError(429, {"error": {"message": "Quota"}})
            return SimpleNamespace(
                text="Recovered response",
                model_version=model,
                usage_metadata=SimpleNamespace(
                    prompt_token_count=10,
                    response_token_count=5,
                    total_token_count=15,
                ),
                candidates=[SimpleNamespace(finish_reason="STOP")],
            )

    client._client = SimpleNamespace(aio=SimpleNamespace(models=_FakeAsyncModels()))  # type: ignore[assignment]
    result = await client.generate("Hello")
    assert calls == 3
    assert result.text == "Recovered response"
    assert result.usage.total_tokens == 15


@pytest.mark.asyncio
async def test_non_retryable_403_maps_to_authentication_error() -> None:
    client = GeminiClient(_gemini_settings())

    class _FakeAsyncModels:
        async def generate_content(self, *, model: str, contents: object, config: object) -> object:
            raise genai_errors.APIError(403, {"error": {"message": "Forbidden"}})

    client._client = SimpleNamespace(aio=SimpleNamespace(models=_FakeAsyncModels()))  # type: ignore[assignment]
    with pytest.raises(AuthenticationError) as exc_info:
        await client.generate("Hello")
    assert exc_info.value.error_code == "GEMINI_AUTH_FAILED"


@pytest.mark.asyncio
async def test_exhausted_503_across_models_maps_to_external_service_error() -> None:
    client = GeminiClient(
        _gemini_settings(retry_max_attempts=2, gemini_fallback_models=[])
    )

    class _FakeAsyncModels:
        async def generate_content(self, *, model: str, contents: object, config: object) -> object:
            raise genai_errors.APIError(503, {"error": {"message": "Overloaded"}})

    client._client = SimpleNamespace(aio=SimpleNamespace(models=_FakeAsyncModels()))  # type: ignore[assignment]
    with pytest.raises(ExternalServiceError) as exc_info:
        await client.generate("Hello")
    assert exc_info.value.error_code == "GEMINI_UNAVAILABLE"


@pytest.mark.asyncio
async def test_generate_falls_back_to_secondary_model_on_503() -> None:
    client = GeminiClient(
        _gemini_settings(
            retry_max_attempts=1,
            gemini_default_model="gemini-3.8-flash",
            gemini_fallback_models=["gemini-2.5-flash"],
        )
    )
    attempted_models: list[str] = []

    class _FallbackModels:
        async def generate_content(self, *, model: str, contents: object, config: object) -> object:
            attempted_models.append(model)
            if model == "gemini-3.8-flash":
                raise genai_errors.APIError(503, {"error": {"message": "High demand"}})
            return SimpleNamespace(
                text="Answered via fallback",
                model_version=model,
                usage_metadata=SimpleNamespace(
                    prompt_token_count=4,
                    response_token_count=3,
                    total_token_count=7,
                ),
                candidates=[SimpleNamespace(finish_reason="STOP")],
            )

    client._client = SimpleNamespace(aio=SimpleNamespace(models=_FallbackModels()))  # type: ignore[assignment]
    result = await client.generate("Hello")
    assert attempted_models == ["gemini-3.8-flash", "gemini-2.5-flash"]
    assert result.model == "gemini-2.5-flash"
    assert result.text == "Answered via fallback"


@pytest.mark.asyncio
async def test_stream_retries_503_before_first_chunk_and_falls_back() -> None:
    client = GeminiClient(
        _gemini_settings(
            retry_max_attempts=2,
            gemini_default_model="gemini-3.8-flash",
            gemini_fallback_models=["gemini-2.5-flash"],
        )
    )
    attempted_models: list[str] = []

    class _StreamModels:
        async def generate_content_stream(
            self, *, model: str, contents: object, config: object
        ) -> object:
            attempted_models.append(model)

            async def _gen():  # type: ignore[no-untyped-def]
                if model == "gemini-3.8-flash":
                    raise genai_errors.APIError(503, {"error": {"message": "Spike"}})
                yield SimpleNamespace(
                    text="Fallback stream ok",
                    model_version="gemini-2.5-flash",
                    usage_metadata=SimpleNamespace(
                        prompt_token_count=3,
                        response_token_count=3,
                        total_token_count=6,
                    ),
                    candidates=[SimpleNamespace(finish_reason="STOP")],
                )

            return _gen()

    client._client = SimpleNamespace(aio=SimpleNamespace(models=_StreamModels()))  # type: ignore[assignment]
    chunks = [chunk async for chunk in client.stream("Hello")]
    assert attempted_models == ["gemini-3.8-flash", "gemini-3.8-flash", "gemini-2.5-flash"]
    assert [c.text for c in chunks] == ["Fallback stream ok"]
    assert chunks[0].model == "gemini-2.5-flash"


@pytest.mark.asyncio
async def test_direct_map_429_returns_rate_limit_error() -> None:
    client = GeminiClient(_gemini_settings())
    mapped = client._map_api_error(genai_errors.APIError(429, {"error": {"message": "Busy"}}))
    assert isinstance(mapped, RateLimitExceededError)


@pytest.mark.asyncio
async def test_health_check_mocked_up_and_down() -> None:
    client = GeminiClient(_gemini_settings())

    class _HealthyModels:
        async def get(self, *, model: str) -> object:
            return SimpleNamespace(name=f"models/{model}")

    client._client = SimpleNamespace(aio=SimpleNamespace(models=_HealthyModels()))  # type: ignore[assignment]
    ok = await client.health_check()
    assert ok.status == "up"
    assert ok.metadata["model"] == "models/gemini-2.0-flash"

    class _BrokenModels:
        async def get(self, *, model: str) -> object:
            raise RuntimeError("DNS failure")

    client._client = SimpleNamespace(aio=SimpleNamespace(models=_BrokenModels()))  # type: ignore[assignment]
    down = await client.health_check()
    assert down.status == "down"
