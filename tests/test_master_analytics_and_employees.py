"""Tests for Employee/HRMS Q&A, REF normalization, and Live Analytics/Chart Engine."""

from __future__ import annotations

import json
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
    async def generate(self, req: Any, *args: Any, **kwargs: Any) -> LLMGenerationResponse:
        prompt = req.messages[-1].content if getattr(req, "messages", None) else ""
        return LLMGenerationResponse(
            text=f"Formatted ERP answer\n{prompt}",
            provider="stub",
            model="stub-model",
            usage=TokenUsage(prompt_tokens=5, response_tokens=5, total_tokens=10),
            latency_ms=1.0,
        )


@pytest.mark.asyncio
async def test_employee_role_ref18_and_analytics_charts() -> None:
    observed: list[tuple[str, dict[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix("/api")
        params = dict(request.url.params)
        observed.append((path, params))

        if path == "/employees":
            return httpx.Response(
                200,
                json={
                    "data": [{"id": 30, "firstName": "PALLAVI", "lastName": "BHAKTE"}],
                    "total": 1,
                },
            )
        if path == "/employees/30":
            return httpx.Response(
                200,
                json={
                    "id": 30,
                    "firstName": "PALLAVI",
                    "lastName": "BHAKTE",
                    "department": {"id": 1, "name": "Sales Department"},
                    "designation": {"id": 1, "name": "Sales Executive"},
                    "user": {"id": 5, "userCompanies": [{"companyId": 1, "roleId": 3}]},
                },
            )
        if path == "/GetRoleById":
            return httpx.Response(200, json={"id": 3, "name": "Sales"})
        if path == "/GetRolePermissions":
            return httpx.Response(200, json={"id": 3, "roleActionPermissions": [{"id": 1}]})
        if path == "/shipments/stats":
            return httpx.Response(
                200,
                json={
                    "total": 96,
                    "pendingCount": 71,
                    "executedCount": 25,
                    "totalContainers": 96,
                    "totalQuantity": 2206,
                },
            )
        if path == "/shipments":
            if params.get("businessReference") == "REF-000018":
                return httpx.Response(
                    200,
                    json={
                        "data": [
                            {"id": 24, "businessReference": "REF-000018", "noOfContainers": 1}
                        ],
                        "total": 1,
                    },
                )
            return httpx.Response(200, json={"data": [], "total": 0})
        if path == "/shipments/24/stuffing-execution":
            return httpx.Response(
                200,
                json={
                    "shipmentId": 24,
                    "shipmentStatus": "Executed",
                    "autoPopulated": {"businessRefNo": "REF-000018"},
                },
            )
        if path == "/purchase-contracts":
            if params.get("businessReference") == "REF-000018":
                return httpx.Response(
                    200,
                    json={
                        "data": [
                            {
                                "id": 22,
                                "contractNumber": "PC-VA.2512627",
                                "seller": {"entityName": "EXPORT GRAIN"},
                            }
                        ],
                        "total": 1,
                    },
                )
            return httpx.Response(
                200,
                json={
                    "data": [{"id": 22, "seller": {"entityName": "EXPORT GRAIN"}, "quantity": 44}],
                    "total": 1,
                },
            )
        if path == "/purchase-contracts/22":
            return httpx.Response(
                200,
                json={
                    "id": 22,
                    "contractNumber": "PC-VA.2512627",
                    "seller": {"entityName": "EXPORT GRAIN"},
                },
            )
        if path == "/reports/sales/executives":
            return httpx.Response(
                200,
                json=[
                    {
                        "name": "PALLAVI",
                        "confirmedOrders": 15,
                        "totalQuantity": 1418,
                        "totalValue": 1000,
                    },
                    {
                        "name": "RAHUL",
                        "confirmedOrders": 4,
                        "totalQuantity": 300,
                        "totalValue": 500,
                    },
                ],
            )
        if path == "/reports/sales/products":
            return httpx.Response(
                200,
                json=[
                    {
                        "name": "BROWN LINSEED",
                        "totalQuantity": 728,
                        "totalValue": 332430,
                        "ordersCount": 3,
                    }
                ],
            )
        if path == "/reports/sales/monthly":
            return httpx.Response(
                200,
                json=[
                    {"month": "Oct", "ordersCount": 2, "totalQuantity": 100, "totalValue": 50000},
                    {"month": "Nov", "ordersCount": 5, "totalQuantity": 300, "totalValue": 150000},
                ],
            )
        if path == "/enquiries":
            return httpx.Response(
                200,
                json={"data": [{"status": "CONFIRMED"}, {"status": "CLOSED"}], "total": 2},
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
        r_emp = await orch.handle_query(
            message="Check role of Pallavi", conversation_id="m1", context=ctx
        )
        assert r_emp is not None and r_emp.records_returned == 1

        r_sup = await orch.handle_query(
            message="Supplier of REF-00018", conversation_id="m2", context=ctx
        )
        assert (
            r_sup is not None
            and (
                "/purchase-contracts",
                {"page": "1", "limit": "10", "businessReference": "REF-000018"},
            )
            in observed
        )

        r_cont = await orch.handle_query(
            message="Container of REF-00018", conversation_id="m3", context=ctx
        )
        assert r_cont is not None and "REF-000018" in r_cont.response_text

        r_cnt = await orch.handle_query(
            message="Count shipments", conversation_id="m4", context=ctx
        )
        assert r_cnt is not None and "96" in r_cnt.response_text

        r_pie = await orch.handle_query(message="Pie chart", conversation_id="m5", context=ctx)
        assert r_pie is not None and '"type": "pie"' in r_pie.response_text

        r_bar = await orch.handle_query(message="Bar chart", conversation_id="m6", context=ctx)
        assert r_bar is not None and '"type": "bar"' in r_bar.response_text

        r_line = await orch.handle_query(message="Line chart", conversation_id="m7", context=ctx)
        assert r_line is not None and '"type": "line"' in r_line.response_text

        r_conv = await orch.handle_query(
            message="Enquiry conversion %", conversation_id="m8", context=ctx
        )
        assert r_conv is not None and "50.00%" in r_conv.response_text
        assert json.loads(r_pie.response_text.split("```json\n")[1].split("\n```")[0])[
            "values"
        ] == [15, 4]
    finally:
        await client.close()
