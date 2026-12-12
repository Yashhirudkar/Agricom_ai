"""Integration tests for /api/v1/chat, /api/v1/chat/stream, count-tokens, and Gemini health."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import pytest
from app.config.settings import AppEnvironment, Settings
from app.main import create_app
from app.models.schemas.chat import TokenUsage
from app.models.schemas.common import DependencyCheckResult
from app.services.gemini_client import GeminiGenerationResult, GeminiStreamChunk
from httpx import ASGITransport, AsyncClient


def _attach_fake_gemini(app: Any, *, healthy: bool = True) -> None:
    gemini = app.state.container.gemini_client

    async def _fake_generate(contents: Any) -> GeminiGenerationResult:
        last_text = contents[-1].parts[0].text
        return GeminiGenerationResult(
            text=f"Echo from Gemini: {last_text} (history={len(contents) - 1})",
            model="gemini-2.0-flash",
            usage=TokenUsage(prompt_tokens=8, response_tokens=11, total_tokens=19),
            finish_reason="STOP",
        )

    async def _fake_stream(contents: Any) -> AsyncIterator[GeminiStreamChunk]:
        yield GeminiStreamChunk(text="Streamed ", model="gemini-2.0-flash")
        yield GeminiStreamChunk(
            text="reply",
            model="gemini-2.0-flash",
            usage=TokenUsage(prompt_tokens=6, response_tokens=4, total_tokens=10),
        )

    async def _fake_count(contents: Any) -> int:
        return 7

    async def _fake_health() -> DependencyCheckResult:
        if healthy:
            return DependencyCheckResult(
                status="up",
                latency_ms=4.5,
                detail="Mock Gemini reachable.",
                metadata={"model": "models/gemini-2.0-flash"},
            )
        return DependencyCheckResult(
            status="down",
            latency_ms=10.0,
            detail="Mock Gemini unreachable.",
        )

    gemini.generate = _fake_generate
    gemini.stream = _fake_stream
    gemini.count_tokens = _fake_count
    gemini.health_check = _fake_health


@pytest.mark.asyncio
async def test_chat_endpoint_multi_turn_and_auth_integration() -> None:
    settings = Settings(
        app_env=AppEnvironment.TEST,
        api_keys=["test-api-key-123"],
        chat_max_message_chars=50,
    )
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        _attach_fake_gemini(app)
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            unauth = await client.post("/api/v1/chat", json={"message": "Hello"})
            assert unauth.status_code == 401

            headers = {"X-API-Key": "test-api-key-123"}
            first = await client.post("/api/v1/chat", headers=headers, json={"message": "Hello"})
            assert first.status_code == 200
            body1 = first.json()
            assert body1["response"] == "Echo from Gemini: Hello (history=0)"
            conv_id = body1["conversation_id"]
            assert body1["usage"]["total_tokens"] == 19

            second = await client.post(
                "/api/v1/chat",
                headers=headers,
                json={"message": "Next", "conversation_id": conv_id},
            )
            assert second.status_code == 200
            assert second.json()["response"] == "Echo from Gemini: Next (history=2)"


@pytest.mark.asyncio
async def test_chat_validation_errors_integration() -> None:
    settings = Settings(
        app_env=AppEnvironment.TEST,
        api_keys=["test-api-key-123"],
        chat_max_message_chars=10,
    )
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        _attach_fake_gemini(app)
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            headers = {"X-API-Key": "test-api-key-123"}
            empty = await client.post("/api/v1/chat", headers=headers, json={"message": "   "})
            assert empty.status_code == 422
            assert empty.json()["error_code"] == "VALIDATION_ERROR"

            too_long = await client.post(
                "/api/v1/chat", headers=headers, json={"message": "12345678901"}
            )
            assert too_long.status_code == 422
            assert too_long.json()["error_code"] == "MESSAGE_TOO_LONG"


@pytest.mark.asyncio
async def test_chat_sse_stream_integration() -> None:
    settings = Settings(app_env=AppEnvironment.TEST, api_keys=["test-api-key-123"])
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        _attach_fake_gemini(app)
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            resp = await client.post(
                "/api/v1/chat/stream",
                headers={"X-API-Key": "test-api-key-123"},
                json={"message": "Stream test"},
            )
            assert resp.status_code == 200
            assert resp.headers["content-type"].startswith("text/event-stream")
            blocks = [blk for blk in resp.text.strip().split("\n\n") if blk]
            parsed = []
            for blk in blocks:
                lines = blk.splitlines()
                ev_name = lines[0].replace("event: ", "", 1)
                ev_data = json.loads(lines[1].replace("data: ", "", 1))
                parsed.append((ev_name, ev_data))

            assert [name for name, _ in parsed] == ["start", "delta", "delta", "done"]
            assert parsed[-1][1]["response"] == "Streamed reply"
            assert parsed[-1][1]["usage"]["total_tokens"] == 10


@pytest.mark.asyncio
async def test_health_and_ready_check_gemini_connectivity() -> None:
    settings = Settings(app_env=AppEnvironment.TEST, api_keys=["test-api-key-123"])
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        async def _db_up() -> DependencyCheckResult:
            return DependencyCheckResult(status="up", latency_ms=1.0, detail="DB up")

        app.state.container.database.check_readiness = _db_up  # type: ignore[method-assign]
        _attach_fake_gemini(app, healthy=True)

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            health = await client.get("/health?check_gemini=true")
            assert health.status_code == 200
            assert health.json()["gemini"]["status"] == "up"

            ready_ok = await client.get("/ready")
            assert ready_ok.status_code == 200
            assert ready_ok.json()["checks"]["gemini"]["status"] == "up"

            chat_health = await client.get(
                "/api/v1/chat/health",
                headers={"X-API-Key": "test-api-key-123"},
            )
            assert chat_health.status_code == 200
            assert chat_health.json()["status"] == "up"

            count_resp = await client.post(
                "/api/v1/chat/count-tokens",
                headers={"X-API-Key": "test-api-key-123"},
                json={"message": "Count me"},
            )
            assert count_resp.status_code == 200
            assert count_resp.json()["total_tokens"] == 7

        # Gemini down should make /ready return 503 not_ready
        _attach_fake_gemini(app, healthy=False)
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            ready_down = await client.get("/ready")
            assert ready_down.status_code == 503
            assert ready_down.json()["status"] == "not_ready"
            assert ready_down.json()["checks"]["gemini"]["status"] == "down"
