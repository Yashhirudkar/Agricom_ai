"""Tests for INTERNAL_AI_SERVICE_KEY auth, JWT isolation, audit logs, and memory chains."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from app.agent.orchestrator import ERPAgentOrchestrator
from app.config.settings import AppEnvironment, Settings
from app.core.security import build_internal_service_headers
from app.llm.models import LLMGenerationResponse
from app.models.schemas.chat import TokenUsage
from app.services.nestjs_client import NestJsClient
from app.tools.manager import ToolManager
from app.tools.permissions import ToolExecutionContext
from pydantic import SecretStr


def _make_settings(*, internal_key: str | None = "secret-ai-key-123456") -> Settings:
    return Settings(
        app_env=AppEnvironment.TEST,
        api_keys=["test-api-key"],
        internal_service_secret="test-internal-secret-32-characters-min",
        internal_ai_service_key=SecretStr(internal_key) if internal_key else None,
        nestjs_base_url="http://nestjs.local/api",
        enable_provider_healthcheck=False,
        dev_mode=False,
    )


class _StubLLMRouter:
    async def generate(self, *args: Any, **kwargs: Any) -> LLMGenerationResponse:
        # Always surface the prompt's LIVE_ERP_DATA cleanly without fabricating anything.
        return LLMGenerationResponse(
            text="Formatted live ERP response",
            provider="stub",
            model="stub-model",
            usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            latency_ms=1.0,
        )


def test_internal_ai_key_header_omitted_when_caller_jwt_present() -> None:
    settings = _make_settings()
    ai_headers = build_internal_service_headers(
        settings,
        method="GET",
        path="/shipments",
        ai_tool="search_shipments",
    )
    assert ai_headers["X-Internal-AI-Key"] == "secret-ai-key-123456"
    assert ai_headers["X-AI-Tool"] == "search_shipments"
    assert "Authorization" not in ai_headers

    jwt_headers = build_internal_service_headers(
        settings,
        method="GET",
        path="/shipments",
        bearer_token="Bearer human-jwt-token",
        ai_tool="search_shipments",
    )
    assert jwt_headers["Authorization"] == "Bearer human-jwt-token"
    assert "X-Internal-AI-Key" not in jwt_headers


@pytest.mark.asyncio
async def test_nestjs_client_sends_internal_ai_key_without_dev_login() -> None:
    settings = _make_settings()
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json={"data": [{"id": 1, "businessReference": "REF-000025"}]})

    client = NestJsClient(settings)
    client._client = httpx.AsyncClient(
        base_url="http://nestjs.local/api",
        transport=httpx.MockTransport(handler),
    )
    try:
        payload = await client.get("/shipments", ai_tool="search_shipments")
        assert len(payload["data"]) == 1
        assert captured[0].headers["X-Internal-AI-Key"] == "secret-ai-key-123456"
        assert captured[0].headers["X-AI-Tool"] == "search_shipments"
        assert "Authorization" not in captured[0].headers
        assert client._count_records(payload) == 1

        # Caller JWT takes precedence over internal AI key
        await client.get(
            "/shipments",
            bearer_token="human-user-jwt",
            ai_tool="search_shipments",
        )
        assert captured[1].headers["Authorization"] == "Bearer human-user-jwt"
        assert "X-Internal-AI-Key" not in captured[1].headers
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_agent_memory_chain_with_internal_ai_key() -> None:
    settings = _make_settings()
    observed_paths: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("X-Internal-AI-Key") == "secret-ai-key-123456"
        path = request.url.path.removeprefix("/api")
        observed_paths.append((path, request.headers.get("X-AI-Tool", "")))

        if path == "/shipments":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": 25,
                            "businessReference": "REF-000025",
                            "status": "Pending",
                            "salesContractId": 77,
                            "destination": "Jebel Ali",
                            "quantity": 250,
                            "salesContract": {
                                "id": 77,
                                "contractNumber": "SC-00077",
                                "buyer": {"id": 9, "entityName": "Al Noor Trading LLC"},
                            },
                        }
                    ],
                    "total": 1,
                },
            )
        if path == "/shipments/25":
            return httpx.Response(
                200,
                json={
                    "id": 25,
                    "businessReference": "REF-000025",
                    "status": "Pending",
                    "salesContractId": 77,
                    "destination": "Jebel Ali",
                    "salesContract": {
                        "id": 77,
                        "contractNumber": "SC-00077",
                        "buyer": {"id": 9, "entityName": "Al Noor Trading LLC"},
                    },
                },
            )
        if path == "/sales-contracts/77":
            return httpx.Response(
                200,
                json={
                    "id": 77,
                    "contractNumber": "SC-00077",
                    "businessReference": "REF-000025",
                    "status": "Active",
                    "buyer": {"id": 9, "entityName": "Al Noor Trading LLC"},
                },
            )
        if path == "/export-invoices":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": 501,
                            "invoiceNumber": "INV-00501",
                            "businessReference": "REF-000025",
                            "status": "Draft",
                        }
                    ],
                    "total": 1,
                },
            )
        return httpx.Response(404, json={"message": f"Unexpected path {path}"})

    nestjs_client = NestJsClient(settings)
    nestjs_client._client = httpx.AsyncClient(
        base_url="http://nestjs.local/api",
        transport=httpx.MockTransport(handler),
    )
    tool_manager = ToolManager(settings=settings, nestjs_client=nestjs_client)

    orchestrator = ERPAgentOrchestrator(
        tool_manager=tool_manager,
        nestjs_client=nestjs_client,
        llm_router=_StubLLMRouter(),  # type: ignore[arg-type]
    )
    ctx = ToolExecutionContext(user_id=None, role_name="super_admin")
    conv_id = "conv-memory-chain-test"

    try:
        r1 = await orchestrator.handle_query(
            message="Show pending shipments",
            conversation_id=conv_id,
            context=ctx,
        )
        assert r1 is not None and "search_shipments" in r1.tools_executed

        r2 = await orchestrator.handle_query(
            message="Give me REF numbers",
            conversation_id=conv_id,
            context=ctx,
        )
        assert r2 is not None and "REF-000025" in r2.response_text
        assert r2.used_memory is True

        r3 = await orchestrator.handle_query(
            message="Open first shipment",
            conversation_id=conv_id,
            context=ctx,
        )
        assert r3 is not None and "get_shipment" in r3.tools_executed

        r4 = await orchestrator.handle_query(
            message="Who is the customer?",
            conversation_id=conv_id,
            context=ctx,
        )
        assert r4 is not None and "Al Noor Trading LLC" in r4.response_text

        r5 = await orchestrator.handle_query(
            message="Show linked sales contract",
            conversation_id=conv_id,
            context=ctx,
        )
        assert r5 is not None and "get_sales_contract" in r5.tools_executed

        r6 = await orchestrator.handle_query(
            message="Show invoice",
            conversation_id=conv_id,
            context=ctx,
        )
        assert r6 is not None and "search_invoice" in r6.tools_executed
        assert json.dumps(observed_paths).find("/export-invoices") != -1
    finally:
        await nestjs_client.close()


def test_build_chat_tool_context_super_admin_only_without_caller_jwt() -> None:
    from types import SimpleNamespace

    from app.api.v1.chat import _build_chat_tool_context

    settings = _make_settings()
    req = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(settings=settings)),
        state=SimpleNamespace(request_id="req-test-1"),
    )

    internal_ctx = _build_chat_tool_context(req, None, None, None, None, None)  # type: ignore[arg-type]
    assert internal_ctx.is_super_admin is True
    assert internal_ctx.role_name == "super_admin"
    assert "*" in internal_ctx.granted_permissions

    jwt_ctx = _build_chat_tool_context(  # type: ignore[arg-type]
        req, "2", "15", "Sales Executive", None, "Bearer user-jwt"
    )
    assert jwt_ctx.is_super_admin is False
    assert jwt_ctx.role_name == "Sales Executive"
    assert jwt_ctx.bearer_token == "Bearer user-jwt"
