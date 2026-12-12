"""Tests for development-only automatic ERP JWT authentication, caching, refresh & prod guard."""

from __future__ import annotations

import base64
import json
import time
from typing import Any

import httpx
import pytest
from app.config.settings import AppEnvironment, Settings
from app.core.exceptions import AuthenticationError
from app.main import create_app
from app.services.dev_erp_auth import DevErpAuthManager, decode_jwt_exp
from app.services.nestjs_client import NestJsClient
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

TEST_HEADERS = {"X-API-Key": "test-api-key-123"}


def _make_jwt(exp_epoch: int) -> str:
    header = base64.urlsafe_b64encode(b'{"alg":"HS256","typ":"JWT"}').decode("ascii").rstrip("=")
    payload_bytes = json.dumps({"sub": 1, "exp": exp_epoch}).encode("utf-8")
    payload = base64.urlsafe_b64encode(payload_bytes).decode("ascii").rstrip("=")
    return f"{header}.{payload}.sig"


def _dev_settings(**overrides: Any) -> Settings:
    data: dict[str, Any] = {
        "app_env": AppEnvironment.DEVELOPMENT,
        "api_keys": ["test-api-key-123"],
        "dev_mode": True,
        "internal_ai_service_key": None,
        "dev_erp_email": "dev@agricom.test",
        "dev_erp_password": "dev-password-123",
        "dev_erp_company_id": None,
        "dev_erp_token_refresh_buffer_seconds": 60,
        "retry_max_attempts": 3,
        "retry_initial_backoff_seconds": 0.05,
        "retry_max_backoff_seconds": 0.1,
        "retry_jitter_seconds": 0.0,
        "gemini_api_key": None,
        "enable_provider_healthcheck": False,
    }
    data.update(overrides)
    return Settings(**data)


def test_production_forbids_dev_mode_and_jwt_exp_decoder() -> None:
    with pytest.raises(ValidationError):
        Settings(
            app_env=AppEnvironment.PRODUCTION,
            debug=False,
            dev_mode=True,
            api_keys=["prod-key-987654"],
            internal_service_secret="prod-internal-secret-98765432109876543210",
            cors_allow_origins=["https://erp.agricom.example"],
        )

    exp = int(time.time()) + 900
    tok = _make_jwt(exp)
    assert decode_jwt_exp(tok) == float(exp)


@pytest.mark.asyncio
async def test_dev_auth_startup_retry_cache_and_proactive_refresh() -> None:
    login_calls = 0
    refresh_calls = 0
    fresh_exp = int(time.time()) + 900
    fresh_jwt = _make_jwt(fresh_exp)
    refreshed_jwt = _make_jwt(fresh_exp + 900)

    async def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal login_calls, refresh_calls
        if request.url.path == "/api/auth/login":
            login_calls += 1
            if login_calls == 1:
                return httpx.Response(503, json={"message": "Starting up"})
            body = json.loads(request.content.decode("utf-8"))
            assert body["email"] == "dev@agricom.test"
            assert body["password"] == "dev-password-123"
            return httpx.Response(
                200,
                json={
                    "accessToken": fresh_jwt,
                    "refreshToken": "rt-dev-1",
                    "user": {"id": 9, "lastCompanyId": 3, "type": "user"},
                    "workspaces": [{"id": 3, "name": "Agricom HQ", "role": {"name": "Manager"}}],
                },
            )
        if request.url.path == "/api/auth/refresh":
            refresh_calls += 1
            return httpx.Response(200, json={"accessToken": refreshed_jwt})
        if request.url.path == "/api/shipments":
            auth_h = request.headers.get("authorization")
            assert auth_h in {f"Bearer {fresh_jwt}", f"Bearer {refreshed_jwt}"}
            assert request.headers.get("x-company-id") == "3"
            assert request.headers.get("x-user-id") == "9"
            assert request.headers.get("x-user-role") == "Manager"
            return httpx.Response(200, json={"data": [], "total": 0})
        return httpx.Response(404)

    http = httpx.AsyncClient(
        base_url="http://127.0.0.1:5000/api",
        transport=httpx.MockTransport(_handler),
    )
    settings = _dev_settings()
    auth_mgr = DevErpAuthManager(settings, http_client=http)
    client = NestJsClient(settings, dev_auth=auth_mgr)
    client._client = http

    # Startup retries on 503 and caches session
    session = await auth_mgr.authenticate_on_startup()
    assert session is not None
    assert login_calls == 2
    assert session.company_id == 3
    assert session.user_id == 9
    assert session.user_role == "Manager"

    # Subsequent calls reuse cache (no extra logins)
    await client.get("/shipments")
    await client.get("/shipments")
    assert login_calls == 2
    assert refresh_calls == 0

    # Simulate approaching expiration -> proactively refreshes before calling NestJS
    assert auth_mgr._session is not None
    auth_mgr._session.expires_at_epoch = time.time() + 10  # inside 60s refresh buffer
    await client.get("/shipments")
    assert refresh_calls == 1
    assert auth_mgr.cached_session is not None
    assert auth_mgr.cached_session.access_token == refreshed_jwt
    await http.aclose()


@pytest.mark.asyncio
async def test_dev_mode_false_only_forwards_incoming_jwt() -> None:
    seen_auth: list[str | None] = []

    async def _handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("authorization"))
        if not request.headers.get("authorization"):
            return httpx.Response(401, json={"message": "Unauthorized"})
        return httpx.Response(200, json={"data": [], "total": 0})

    http = httpx.AsyncClient(
        base_url="http://127.0.0.1:5000/api",
        transport=httpx.MockTransport(_handler),
    )
    settings = _dev_settings(dev_mode=False)
    auth_mgr = DevErpAuthManager(settings, http_client=http)
    assert auth_mgr.is_enabled is False
    client = NestJsClient(settings, dev_auth=auth_mgr)
    client._client = http

    # Without caller JWT & DEV_MODE=false -> must NOT inject dev JWT -> 401
    with pytest.raises(AuthenticationError):
        await client.get("/shipments")
    assert seen_auth[-1] is None

    # With caller JWT -> forwarded faithfully
    await client.get("/shipments", bearer_token="frontend.jwt.token", company_id=4)
    assert seen_auth[-1] == "Bearer frontend.jwt.token"
    await http.aclose()


@pytest.mark.asyncio
async def test_zero_manual_login_chat_retrieves_live_shipments_in_dev_mode() -> None:
    """User sends 'Show pending shipments' with only X-API-Key -> dev auto-auth supplies JWT."""
    jwt_tok = _make_jwt(int(time.time()) + 900)

    async def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/auth/login":
            return httpx.Response(
                200,
                json={
                    "accessToken": jwt_tok,
                    "user": {"id": 5, "lastCompanyId": 1, "type": "admin"},
                    "workspaces": [{"id": 1, "name": "Main", "role": {"name": "Admin"}}],
                },
            )
        if request.url.path == "/api/shipments":
            if request.headers.get("authorization") != f"Bearer {jwt_tok}":
                return httpx.Response(401, json={"message": "Unauthorized"})
            assert request.headers.get("x-company-id") == "1"
            assert request.headers.get("x-user-id") == "5"
            assert request.headers.get("x-user-role") == "Admin"
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": 25,
                            "businessReference": "REF-000025",
                            "status": "Pending",
                            "destination": "Dubai",
                            "quantity": 100,
                        }
                    ],
                    "total": 1,
                },
            )
        return httpx.Response(404)

    settings = _dev_settings()
    app = create_app(settings)
    http = httpx.AsyncClient(
        base_url="http://127.0.0.1:5000/api",
        transport=httpx.MockTransport(_handler),
    )
    async with app.router.lifespan_context(app):
        container = app.state.container
        container.dev_erp_auth._external_client = http
        container.dev_erp_auth._client = http
        container.nestjs_client._client = http
        await container.dev_erp_auth.authenticate_on_startup()

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            resp = await client.post(
                "/api/v1/chat",
                headers=TEST_HEADERS,
                json={"message": "Show pending shipments"},
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["erp_records_count"] == 1
            assert "REF-000025" in data["response"]
    await http.aclose()
