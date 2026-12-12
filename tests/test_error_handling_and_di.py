"""Tests for global error handling, DI container, NestJS client signing, and retries."""

from __future__ import annotations

import httpx
import pytest
from app.config.settings import AppEnvironment, Settings
from app.core.exceptions import ExternalServiceError
from app.main import create_app
from app.services.nestjs_client import NestJsClient
from app.utils.retry import retry_async
from httpx import ASGITransport, AsyncClient


@pytest.mark.asyncio
async def test_unhandled_exception_redacted_in_production() -> None:
    prod_settings = Settings(
        app_env=AppEnvironment.PRODUCTION,
        debug=False,
        dev_mode=False,
        enable_docs=False,
        api_keys=["prod-key-987654"],
        internal_service_secret="prod-internal-secret-98765432109876543210",
        cors_allow_origins=["https://erp.agricom.example"],
    )
    app = create_app(prod_settings)

    @app.get("/_boom")
    async def _boom() -> None:
        raise RuntimeError("sensitive internal stack detail")

    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app, raise_app_exceptions=False)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            resp = await client.get("/_boom", headers={"X-API-Key": "prod-key-987654"})

    assert resp.status_code == 500
    body = resp.json()
    assert body["error_code"] == "INTERNAL_SERVER_ERROR"
    assert "sensitive internal stack detail" not in body["message"]


@pytest.mark.asyncio
async def test_retry_async_retries_transient_errors() -> None:
    calls = 0

    async def _flaky() -> str:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise ExternalServiceError("temporary 502")
        return "recovered"

    result = await retry_async(
        _flaky,
        max_attempts=3,
        initial_backoff_seconds=0.01,
        max_backoff_seconds=0.02,
        jitter_seconds=0.0,
        retry_on=(ExternalServiceError,),
    )
    assert result == "recovered"
    assert calls == 3


@pytest.mark.asyncio
async def test_nestjs_client_sends_internal_headers_via_mock_transport(
    test_settings: Settings,
) -> None:
    captured_headers: dict[str, str] = {}

    async def _handler(request: httpx.Request) -> httpx.Response:
        captured_headers.update(dict(request.headers))
        return httpx.Response(200, json={"erp": "ok"})

    client = NestJsClient(test_settings)
    client._client = httpx.AsyncClient(
        base_url="http://nestjs.local/api",
        transport=httpx.MockTransport(_handler),
    )

    try:
        payload = await client.request(
            "GET",
            "/sales-contracts",
            request_id="req-99",
            company_id=2,
            user_id=7,
        )
    finally:
        await client.close()

    assert payload == {"erp": "ok"}
    assert captured_headers["x-internal-service-id"] == "agricom-ai-service"
    assert captured_headers["x-company-id"] == "2"
    assert captured_headers["x-user-id"] == "7"
    assert captured_headers["x-request-id"] == "req-99"
    assert "x-internal-signature" in captured_headers
    assert "x-internal-timestamp" in captured_headers
