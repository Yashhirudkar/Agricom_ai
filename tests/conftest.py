"""Shared pytest fixtures for the Agricom AI Service foundation tests."""

from __future__ import annotations

from collections.abc import AsyncIterator

import pytest
from app.config.settings import AppEnvironment, Settings
from app.main import create_app
from httpx import ASGITransport, AsyncClient


@pytest.fixture
def test_settings() -> Settings:
    return Settings(
        app_name="Agricom AI Service (Test)",
        app_version="0.1.0-test",
        app_env=AppEnvironment.TEST,
        debug=True,
        enable_docs=True,
        api_keys=["test-api-key-123"],
        internal_service_id="agricom-nestjs-erp",
        internal_service_secret="test-internal-secret-32-characters-min",
        internal_auth_require_hmac=False,
        rate_limit_enabled=True,
        rate_limit_requests=50,
        rate_limit_window_seconds=60,
        log_format="console",
        log_level="WARNING",
        database_url="postgresql+asyncpg://postgres:admin@localhost:5432/agricom_test_db",
        gemini_api_key=None,
        google_api_key=None,
        openai_api_key=None,
        groq_api_key=None,
        openrouter_api_key=None,
        enable_provider_healthcheck=False,
        dev_mode=False,
        dev_erp_email=None,
        dev_erp_password=None,
    )


@pytest.fixture
async def async_client(test_settings: Settings) -> AsyncIterator[AsyncClient]:
    app = create_app(test_settings)
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app, raise_app_exceptions=False)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            yield client
