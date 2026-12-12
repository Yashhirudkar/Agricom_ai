"""Tests for /health, /version, /ready, and Swagger visibility."""

from __future__ import annotations

import pytest
from app.config.settings import AppEnvironment, Settings
from app.main import create_app
from app.models.schemas.common import DependencyCheckResult
from httpx import ASGITransport, AsyncClient


@pytest.mark.asyncio
async def test_health_endpoint(async_client: AsyncClient) -> None:
    response = await async_client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["environment"] == "test"
    assert body["uptime_seconds"] >= 0
    assert "X-Request-ID" in response.headers
    assert "X-Process-Time-Ms" in response.headers


@pytest.mark.asyncio
async def test_version_endpoint_redacts_secrets(async_client: AsyncClient) -> None:
    response = await async_client.get("/version")
    assert response.status_code == 200
    body = response.json()
    assert body["version"] == "0.1.0-test"
    assert body["ai_phase"] == "Phase 9A - ERP First Agent"
    assert "test-api-key-123" not in str(body)
    assert "test-internal-secret" not in str(body)
    assert body["config"]["database_schema"] == "ai"


@pytest.mark.asyncio
async def test_ready_returns_200_when_postgres_up(test_settings: Settings) -> None:
    app = create_app(test_settings)
    async with app.router.lifespan_context(app):
        async def _healthy_db() -> DependencyCheckResult:
            return DependencyCheckResult(
                status="up",
                latency_ms=1.2,
                detail="PostgreSQL mock up",
                metadata={"target_schema": "ai"},
            )

        app.state.container.database.check_readiness = _healthy_db  # type: ignore[method-assign]
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.get("/ready")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["checks"]["postgresql"]["status"] == "up"


@pytest.mark.asyncio
async def test_ready_returns_503_when_postgres_down(test_settings: Settings) -> None:
    app = create_app(test_settings)
    async with app.router.lifespan_context(app):
        async def _down_db() -> DependencyCheckResult:
            return DependencyCheckResult(
                status="down",
                latency_ms=2.5,
                detail="ConnectionRefusedError",
            )

        app.state.container.database.check_readiness = _down_db  # type: ignore[method-assign]
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.get("/ready")

    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "not_ready"
    assert body["checks"]["postgresql"]["status"] == "down"


@pytest.mark.asyncio
async def test_swagger_enabled_and_disableable() -> None:
    enabled_app = create_app(
        Settings(
            app_env=AppEnvironment.DEVELOPMENT,
            enable_docs=True,
            api_keys=["dev-key"],
        )
    )
    async with enabled_app.router.lifespan_context(enabled_app), AsyncClient(
        transport=ASGITransport(app=enabled_app), base_url="http://testserver"
    ) as client:
        docs_resp = await client.get("/docs")
        openapi_resp = await client.get("/openapi.json")
        assert docs_resp.status_code == 200
        assert openapi_resp.status_code == 200

    disabled_app = create_app(
        Settings(
            app_env=AppEnvironment.DEVELOPMENT,
            enable_docs=False,
            api_keys=["dev-key"],
        )
    )
    async with disabled_app.router.lifespan_context(disabled_app), AsyncClient(
        transport=ASGITransport(app=disabled_app), base_url="http://testserver"
    ) as client:
        docs_resp = await client.get("/docs")
        assert docs_resp.status_code == 404
