"""Tests for API Key, Internal Service Auth, HMAC, Rate Limiting, CORS, and Validation."""

from __future__ import annotations

import time

import pytest
from app.config.settings import AppEnvironment, Settings
from app.core.security import compute_internal_signature
from app.main import create_app
from httpx import ASGITransport, AsyncClient


@pytest.mark.asyncio
async def test_api_key_authentication_enforced(async_client: AsyncClient) -> None:
    missing = await async_client.post("/api/v1/internal/verify", json={"ping": "hello"})
    assert missing.status_code == 401
    assert missing.json()["error_code"] == "MISSING_API_KEY"

    invalid = await async_client.post(
        "/api/v1/internal/verify",
        headers={"X-API-Key": "wrong-key"},
        json={"ping": "hello"},
    )
    assert invalid.status_code == 403
    assert invalid.json()["error_code"] == "INVALID_API_KEY"


@pytest.mark.asyncio
async def test_internal_shared_secret_and_hmac_authentication(test_settings: Settings) -> None:
    app = create_app(test_settings)
    async with app.router.lifespan_context(app), AsyncClient(
        transport=ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        # 1) Shared-secret internal trust + context propagation
        ok_shared = await client.post(
            "/api/v1/internal/verify",
            headers={
                "X-API-Key": "test-api-key-123",
                "X-Internal-Service-ID": "agricom-nestjs-erp",
                "X-Internal-Service-Secret": "test-internal-secret-32-characters-min",
                "X-Company-ID": "4",
                "X-User-ID": "19",
                "X-User-Role": "Sales",
            },
            json={"ping": "erp-sync"},
        )
        assert ok_shared.status_code == 200
        data = ok_shared.json()
        assert data["caller"]["auth_mode"] == "shared-secret"
        assert data["caller"]["company_id"] == 4
        assert data["caller"]["user_id"] == 19
        assert data["caller"]["user_role"] == "Sales"
        assert data["echo"] == "erp-sync"

        # 2) Strict HMAC-SHA256 verification
        timestamp = str(int(time.time()))
        signature = compute_internal_signature(
            secret="test-internal-secret-32-characters-min",
            timestamp=timestamp,
            method="POST",
            path="/api/v1/internal/verify",
            service_id="agricom-nestjs-erp",
        )
        ok_hmac = await client.post(
            "/api/v1/internal/verify",
            headers={
                "X-API-Key": "test-api-key-123",
                "X-Internal-Service-ID": "agricom-nestjs-erp",
                "X-Internal-Timestamp": timestamp,
                "X-Internal-Signature": signature,
            },
            json={"ping": "hmac-ok"},
        )
        assert ok_hmac.status_code == 200
        assert ok_hmac.json()["caller"]["auth_mode"] == "hmac-sha256"

        # 3) Expired timestamp rejected
        old_ts = str(int(time.time()) - 9999)
        old_sig = compute_internal_signature(
            secret="test-internal-secret-32-characters-min",
            timestamp=old_ts,
            method="POST",
            path="/api/v1/internal/verify",
            service_id="agricom-nestjs-erp",
        )
        expired = await client.post(
            "/api/v1/internal/verify",
            headers={
                "X-API-Key": "test-api-key-123",
                "X-Internal-Service-ID": "agricom-nestjs-erp",
                "X-Internal-Timestamp": old_ts,
                "X-Internal-Signature": old_sig,
            },
            json={"ping": "stale"},
        )
        assert expired.status_code == 401
        assert expired.json()["error_code"] == "EXPIRED_INTERNAL_TIMESTAMP"


@pytest.mark.asyncio
async def test_request_validation_returns_structured_422(async_client: AsyncClient) -> None:
    response = await async_client.post(
        "/api/v1/internal/verify",
        headers={
            "X-API-Key": "test-api-key-123",
            "X-Internal-Service-ID": "agricom-nestjs-erp",
            "X-Internal-Service-Secret": "test-internal-secret-32-characters-min",
        },
        json={"ping": ""},
    )
    assert response.status_code == 422
    body = response.json()
    assert body["error_code"] == "VALIDATION_ERROR"
    assert body["details"][0]["field"] == "body.ping"


@pytest.mark.asyncio
async def test_rate_limiting_and_exempt_health_path() -> None:
    strict_settings = Settings(
        app_env=AppEnvironment.TEST,
        api_keys=["limit-key"],
        rate_limit_enabled=True,
        rate_limit_requests=2,
        rate_limit_window_seconds=60,
        rate_limit_exempt_paths=["/health"],
    )
    app = create_app(strict_settings)
    async with app.router.lifespan_context(app), AsyncClient(
        transport=ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        headers = {"X-API-Key": "limit-key"}
        r1 = await client.get("/version", headers=headers)
        r2 = await client.get("/version", headers=headers)
        r3 = await client.get("/version", headers=headers)
        assert r1.status_code == 200
        assert r2.status_code == 200
        assert r3.status_code == 429
        assert r3.headers["Retry-After"]
        assert r3.json()["error_code"] == "RATE_LIMIT_EXCEEDED"

        # Exempt /health remains accessible
        health = await client.get("/health", headers=headers)
        assert health.status_code == 200


@pytest.mark.asyncio
async def test_cors_preflight_headers(async_client: AsyncClient) -> None:
    response = await async_client.options(
        "/api/v1/internal/verify",
        headers={
            "Origin": "http://localhost:5000",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "X-API-Key,X-Internal-Service-ID",
        },
    )
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "http://localhost:5000"
