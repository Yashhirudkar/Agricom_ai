"""Tests for Phase 9A consistency: Executed Shipments + Multi-Entity Contracts + Memory."""

from __future__ import annotations

from typing import Any

import httpx
import pytest
from app.agent.orchestrator import ERPAgentOrchestrator
from app.config.settings import AppEnvironment, Settings
from app.llm.models import LLMGenerationResponse
from app.models.schemas.chat import TokenUsage
from app.services.nestjs_client import NestJsClient
from app.tools.manager import ToolManager
from app.tools.permissions import ToolExecutionContext
from pydantic import SecretStr


def _settings() -> Settings:
    return Settings(
        app_env=AppEnvironment.TEST,
        api_keys=["test-api-key"],
        internal_service_secret="test-internal-secret-32-characters-min",
        internal_ai_service_key=SecretStr("secret-ai-key-123"),
        nestjs_base_url="http://nestjs.local/api",
        enable_provider_healthcheck=False,
        dev_mode=False,
    )


class _StubRouter:
    async def generate(self, *args: Any, **kwargs: Any) -> LLMGenerationResponse:
        return LLMGenerationResponse(
            text="Formatted live ERP answer",
            provider="stub",
            model="stub-model",
            usage=TokenUsage(prompt_tokens=5, response_tokens=5, total_tokens=10),
            latency_ms=1.0,
        )


@pytest.mark.asyncio
async def test_executed_shipments_uses_tab_executed_and_supports_ref_and_open() -> None:
    observed: list[tuple[str, dict[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix("/api")
        params = dict(request.url.params)
        observed.append((path, params))
        if path == "/shipments":
            if params.get("tab") == "executed":
                return httpx.Response(
                    200,
                    json={
                        "data": [
                            {
                                "id": 11,
                                "businessReference": "REF-000001",
                                "status": "Executed",
                                "executionStatus": "Loading Completed",
                            },
                            {
                                "id": 15,
                                "businessReference": "REF-000015",
                                "status": "Executed",
                                "executionStatus": "Loading Completed",
                            },
                        ],
                        "total": 25,
                    },
                )
            return httpx.Response(200, json={"data": [], "total": 71})
        if path == "/shipments/11":
            return httpx.Response(
                200,
                json={
                    "id": 11,
                    "businessReference": "REF-000001",
                    "status": "Executed",
                    "executionStatus": "Loading Completed",
                },
            )
        return httpx.Response(404)

    client = NestJsClient(_settings())
    client._client = httpx.AsyncClient(
        base_url="http://nestjs.local/api", transport=httpx.MockTransport(handler)
    )
    orch = ERPAgentOrchestrator(
        tool_manager=ToolManager(settings=_settings(), nestjs_client=client),
        nestjs_client=client,
        llm_router=_StubRouter(),  # type: ignore[arg-type]
    )
    ctx = ToolExecutionContext(user_id=None, role_name="super_admin")
    conv = "conv-executed"

    try:
        r1 = await orch.handle_query(
            message="Show executed shipments", conversation_id=conv, context=ctx
        )
        assert r1 is not None
        assert observed[-1] == ("/shipments", {"page": "1", "limit": "50", "tab": "executed"})
        assert "isExecuted" not in observed[-1][1]

        r2 = await orch.handle_query(
            message="How many executed shipments?", conversation_id=conv, context=ctx
        )
        assert r2 is not None and "25" in r2.response_text

        r3 = await orch.handle_query(
            message="Show REF numbers of executed shipments", conversation_id=conv, context=ctx
        )
        assert (
            r3 is not None
            and "REF-000001" in r3.response_text
            and "REF-000015" in r3.response_text
        )

        r4 = await orch.handle_query(
            message="Open first executed shipment", conversation_id=conv, context=ctx
        )
        assert r4 is not None and "get_shipment" in r4.tools_executed
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_multi_entity_contracts_resolution_and_chain() -> None:
    observed: list[tuple[str, dict[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix("/api")
        params = dict(request.url.params)
        observed.append((path, params))

        if path == "/masters/partners":
            q = params.get("search", "").lower()
            if "veles" in q:
                return httpx.Response(
                    200, json={"data": [{"id": 4293, "entityName": "VELES AGRO"}], "total": 1}
                )
            if "first global" in q:
                return httpx.Response(
                    200,
                    json={
                        "data": [{"id": 1036, "entityName": "FIRST GLOBAL INDUSTRIAL"}],
                        "total": 1,
                    },
                )
            return httpx.Response(200, json={"data": [], "total": 0})

        if path == "/companies":
            return httpx.Response(200, json={"data": [], "total": 0})

        if path == "/GetUsers":
            q = params.get("search", "").lower()
            if "pallavi" in q:
                return httpx.Response(
                    200, json={"users": [{"id": 5, "name": "PALLAVI KHANDAIT BHAKTE"}]}
                )
            return httpx.Response(200, json={"users": []})

        if path == "/sales-contracts":
            if params.get("salesExecutiveId") == "5":
                return httpx.Response(
                    200,
                    json={
                        "data": [
                            {"id": 31, "contractNumber": "EA.2752627", "status": "Active"},
                        ],
                        "total": 1,
                    },
                )
            if params.get("partnerId") == "4293":
                return httpx.Response(
                    200,
                    json={
                        "data": [{"id": 25, "contractNumber": "VA.2592627", "status": "Active"}],
                        "total": 1,
                    },
                )
            if params.get("partnerId") == "1036":
                return httpx.Response(
                    200,
                    json={
                        "data": [{"id": 21, "contractNumber": "FA.2472627", "status": "Active"}],
                        "total": 1,
                    },
                )
            return httpx.Response(200, json={"data": [], "total": 0})

        if path == "/sales-contracts/25":
            return httpx.Response(
                200,
                json={
                    "id": 25,
                    "contractNumber": "VA.2592627",
                    "buyer": {"id": 4293, "entityName": "VELES AGRO"},
                    "businessTransaction": {"businessReference": "REF-000020"},
                },
            )
        if path == "/shipments":
            assert params.get("salesContractId") == "25"
            return httpx.Response(
                200, json={"data": [{"id": 35, "businessReference": "REF-000020"}], "total": 1}
            )
        if path == "/export-invoices":
            return httpx.Response(
                200, json={"data": [{"id": 91, "exportInvoiceNo": "INV-91"}], "total": 1}
            )
        if path == "/packing-lists":
            return httpx.Response(
                200, json={"data": [{"id": 81, "packingListNo": "PL-81"}], "total": 1}
            )
        return httpx.Response(404)

    client = NestJsClient(_settings())
    client._client = httpx.AsyncClient(
        base_url="http://nestjs.local/api", transport=httpx.MockTransport(handler)
    )
    orch = ERPAgentOrchestrator(
        tool_manager=ToolManager(settings=_settings(), nestjs_client=client),
        nestjs_client=client,
        llm_router=_StubRouter(),  # type: ignore[arg-type]
    )
    ctx = ToolExecutionContext(user_id=None, role_name="super_admin")

    try:
        # 1. Sales executive resolution (Pallavi)
        rp = await orch.handle_query(
            message="Show contracts of Pallavi", conversation_id="c-pallavi", context=ctx
        )
        assert rp is not None and rp.records_returned == 1

        # 1b. "Show contracts of First Global" must NOT treat "First" as ordinal_index=0
        rfg = await orch.handle_query(
            message="Show contracts of First Global", conversation_id="c-fg", context=ctx
        )
        assert rfg is not None and rfg.records_returned == 1

        # 2. Missing entity tells user which customer doesn't exist (not generic contract missing)
        rm = await orch.handle_query(
            message="Show contracts of GhostBuyer", conversation_id="c-ghost", context=ctx
        )
        assert rm is not None and "No customer named GhostBuyer exists." in rm.response_text

        # 3. Customer -> Open first contract -> Shipment -> Invoice -> Packing list chain
        rv = await orch.handle_query(
            message="Show contracts of VELES", conversation_id="c-chain", context=ctx
        )
        assert rv is not None and rv.records_returned == 1

        ro = await orch.handle_query(
            message="Open first contract", conversation_id="c-chain", context=ctx
        )
        assert ro is not None and "get_sales_contract" in ro.tools_executed

        rs = await orch.handle_query(
            message="Show shipment", conversation_id="c-chain", context=ctx
        )
        assert rs is not None and rs.records_returned == 1

        ri = await orch.handle_query(
            message="Show invoice", conversation_id="c-chain", context=ctx
        )
        assert ri is not None and ri.records_returned == 1

        rpl = await orch.handle_query(
            message="Show packing list", conversation_id="c-chain", context=ctx
        )
        assert rpl is not None and rpl.records_returned == 1
        assert ("/packing-lists", {"limit": "50", "shipmentId": "35"}) in observed
    finally:
        await client.close()
