"""Unit & integration tests for Phase 3B ERP Tool Gateway (strictly mocked NestJS HTTP)."""

from __future__ import annotations

import asyncio

import httpx
import pytest
from app.config.settings import AppEnvironment, Settings
from app.core.exceptions import ConfigurationError
from app.main import create_app
from app.models.schemas.common import DependencyCheckResult
from app.services.nestjs_client import NestJsClient
from app.tools import (
    BaseTool,
    PermissionLevel,
    ToolExecutionContext,
    ToolManager,
    ToolRegistry,
    ToolResultStatus,
    resolve_permission_levels_for_role,
)
from httpx import ASGITransport, AsyncClient
from pydantic import BaseModel, Field


def _settings(**overrides: object) -> Settings:
    base: dict[str, object] = {
        "app_env": AppEnvironment.TEST,
        "api_keys": ["test-api-key-123"],
        "internal_service_id": "agricom-nestjs-erp",
        "internal_service_secret": "test-internal-secret-32-characters-min",
        "retry_max_attempts": 2,
        "retry_initial_backoff_seconds": 0.05,
        "retry_max_backoff_seconds": 0.1,
        "retry_jitter_seconds": 0.0,
        "gemini_api_key": None,
    }
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


class _WriteInput(BaseModel):
    note: str = Field(min_length=2)


class _WriteOutput(BaseModel):
    saved: bool
    note: str


class _SampleWriteTool(BaseTool[_WriteInput, _WriteOutput]):
    name = "sample_write_tool"
    description = "Test write tool."
    category = "test"
    input_schema = _WriteInput
    output_schema = _WriteOutput
    permission_level = PermissionLevel.WRITE
    required_permissions = ("shipment:update",)

    async def execute(self, input_data: _WriteInput, context: ToolExecutionContext) -> _WriteOutput:
        return _WriteOutput(saved=True, note=input_data.note)


class _SlowTool(BaseTool[_WriteInput, _WriteOutput]):
    name = "sample_slow_tool"
    description = "Simulates timeout."
    category = "test"
    input_schema = _WriteInput
    output_schema = _WriteOutput
    permission_level = PermissionLevel.READ

    async def execute(self, input_data: _WriteInput, context: ToolExecutionContext) -> _WriteOutput:
        await asyncio.sleep(0.5)
        return _WriteOutput(saved=True, note=input_data.note)


def test_auto_discovery_registers_all_18_erp_and_diagnostic_tools() -> None:
    settings = _settings()
    client = NestJsClient(settings)
    manager = ToolManager(settings=settings, nestjs_client=client, auto_discover=True)
    names = set(manager.registry.list_names())

    expected_real_erp = {
        "search_customer",
        "get_customer",
        "search_supplier",
        "get_supplier",
        "search_sales_contract",
        "get_sales_contract",
        "search_purchase_contract",
        "get_purchase_contract",
        "search_shipments",
        "get_shipment",
        "search_invoice",
        "get_invoice",
        "search_product",
        "get_product",
        "dashboard_summary",
    }
    expected_diagnostics = {
        "get_system_time",
        "ping_erp",
        "get_dashboard_summary_mock",
    }
    assert expected_real_erp | expected_diagnostics == names
    assert len(names) == 18

    for meta in manager.list_metadata():
        if meta.name in expected_real_erp:
            assert meta.is_mock is False

    with pytest.raises(ConfigurationError):
        manager.registry.register(_SampleWriteTool(), replace=False)
        manager.registry.register(_SampleWriteTool(), replace=False)


@pytest.mark.asyncio
async def test_tool_permissions_validation_and_timeout_envelopes() -> None:
    registry = ToolRegistry()
    registry.register(_SampleWriteTool(timeout_seconds=1.0))
    registry.register(_SlowTool(timeout_seconds=0.05))
    manager = ToolManager(
        settings=_settings(),
        nestjs_client=NestJsClient(_settings()),
        registry=registry,
        auto_discover=False,
    )

    read_ctx = ToolExecutionContext(
        correlation_id="corr-1",
        permission_levels=resolve_permission_levels_for_role("viewer"),
    )
    denied = await manager.execute_tool("sample_write_tool", {"note": "hi"}, context=read_ctx)
    assert not denied.success
    assert denied.status == ToolResultStatus.AUTHORIZATION_ERROR
    assert denied.error is not None
    assert denied.error.code == "TOOL_PERMISSION_DENIED"
    assert denied.correlation_id == "corr-1"

    sales_ctx = ToolExecutionContext(
        correlation_id="corr-2",
        permission_levels=resolve_permission_levels_for_role("sales"),
        granted_permissions={"sales-contract:read"},
    )
    rbac_denied = await manager.execute_tool("sample_write_tool", {"note": "hi"}, context=sales_ctx)
    assert rbac_denied.status == ToolResultStatus.AUTHORIZATION_ERROR
    assert rbac_denied.error is not None
    assert rbac_denied.error.code == "TOOL_RBAC_DENIED"

    ok_ctx = ToolExecutionContext(
        correlation_id="corr-3",
        permission_levels={PermissionLevel.WRITE},
        granted_permissions={"shipment:update"},
    )
    invalid = await manager.execute_tool("sample_write_tool", {"note": "x"}, context=ok_ctx)
    assert invalid.status == ToolResultStatus.VALIDATION_ERROR
    assert invalid.error is not None
    assert invalid.error.details[0]["field"] == "note"

    ok = await manager.execute_tool("sample_write_tool", {"note": "ok note"}, context=ok_ctx)
    assert ok.success
    assert ok.status == ToolResultStatus.SUCCESS
    assert ok.data == {"saved": True, "note": "ok note"}

    timed_out = await manager.execute_tool("sample_slow_tool", {"note": "wait"}, context=ok_ctx)
    assert not timed_out.success
    assert timed_out.status == ToolResultStatus.TIMEOUT
    assert timed_out.error is not None
    assert timed_out.error.code == "TOOL_TIMEOUT"


@pytest.mark.asyncio
async def test_nestjs_client_verbs_retries_correlation_and_error_mapping() -> None:
    settings = _settings()
    seen: list[tuple[str, str, dict[str, str]]] = []
    attempts = 0

    async def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        seen.append((request.method, request.url.path, dict(request.headers)))
        if request.url.path.endswith("/flaky"):
            attempts += 1
            if attempts == 1:
                return httpx.Response(503, json={"message": "busy"})
            return httpx.Response(200, json={"retried": True})
        if request.url.path.endswith("/forbidden"):
            return httpx.Response(403, text="Forbidden role")
        if request.url.path.endswith("/timeout"):
            raise httpx.ReadTimeout("Timed out reading socket")
        return httpx.Response(200, json={"method": request.method})

    client = NestJsClient(settings)
    client._client = httpx.AsyncClient(
        base_url="http://nestjs.local/api",
        transport=httpx.MockTransport(_handler),
    )

    try:
        for verb_call in (
            client.get(
                "/ping",
                correlation_id="corr-verb",
                company_id=5,
                user_id=9,
                user_role="Sales",
                bearer_token="jwt123",
            ),
            client.post("/create", json={"x": 1}, correlation_id="corr-verb"),
            client.put("/replace", json={"x": 2}, correlation_id="corr-verb"),
            client.delete("/remove", correlation_id="corr-verb"),
        ):
            res = await verb_call
            assert "method" in res

        retried = await client.get("/flaky", correlation_id="corr-retry")
        assert retried == {"retried": True}
        assert attempts == 2

        with pytest.raises(Exception) as auth_exc:
            await client.get("/forbidden")
        assert getattr(auth_exc.value, "error_code", None) == "NESTJS_FORBIDDEN"

        with pytest.raises(Exception) as timeout_exc:
            await client.get("/timeout")
        assert getattr(timeout_exc.value, "error_code", None) == "NESTJS_TIMEOUT"
    finally:
        await client.close()

    assert seen[0][2]["x-correlation-id"] == "corr-verb"
    assert seen[0][2]["x-user-role"] == "Sales"
    assert seen[0][2]["authorization"] == "Bearer jwt123"


@pytest.mark.asyncio
async def test_all_15_real_erp_tools_with_mocked_nestjs_endpoints() -> None:
    app = create_app(_settings())
    recorded_requests: list[tuple[str, dict[str, str], dict[str, str]]] = []

    async def _erp_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        params = dict(request.url.params)
        recorded_requests.append((path, params, dict(request.headers)))

        if path == "/api/":
            return httpx.Response(200, json={"status": "erp-alive"})
        if path == "/api/masters/partner-roles/options":
            return httpx.Response(
                200,
                json={"data": [{"id": 11, "name": "Buyer"}, {"id": 22, "name": "Supplier"}]},
            )
        if path == "/api/masters/partners":
            role_id = params.get("partnerRoleId")
            return httpx.Response(
                200,
                json={
                    "data": [{"id": 101 if role_id == "11" else 202, "partnerRoleId": role_id}],
                    "total": 1,
                },
            )
        if path == "/api/masters/partners/101":
            return httpx.Response(200, json={"id": 101, "entityName": "Kenya Agro Buyers Ltd"})
        if path == "/api/masters/partners/202":
            return httpx.Response(200, json={"id": 202, "entityName": "Gujarat Mills Co"})
        if path == "/api/sales-contracts":
            return httpx.Response(
                200,
                json={"data": [{"id": 42, "contractNumber": "BA.K1/2627"}], "total": 1},
            )
        if path == "/api/sales-contracts/42":
            return httpx.Response(200, json={"id": 42, "contractNumber": "BA.K1/2627"})
        if path == "/api/purchase-contracts":
            return httpx.Response(
                200,
                json={"data": [{"id": 55, "contractNumber": "PC-MTT-001001"}], "total": 1},
            )
        if path == "/api/purchase-contracts/55":
            return httpx.Response(200, json={"id": 55, "contractNumber": "PC-MTT-001001"})
        if path == "/api/shipments":
            payload = {"data": [{"id": 88, "shipmentNo": "SHP-88"}], "total": 1}
            return httpx.Response(200, json=payload)
        if path == "/api/shipments/88":
            return httpx.Response(200, json={"id": 88, "shipmentNo": "SHP-88"})
        if path == "/api/export-invoices":
            return httpx.Response(
                200,
                json={"data": [{"id": 7, "invoiceNumber": "EXP-001-K"}], "total": 1},
            )
        if path == "/api/export-invoices/7":
            return httpx.Response(200, json={"id": 7, "invoiceNumber": "EXP-001-K"})
        if path == "/api/masters/products":
            return httpx.Response(
                200,
                json={"data": [{"id": 15, "name": "IR64 Parboiled Rice"}], "total": 1},
            )
        if path == "/api/masters/products/15":
            return httpx.Response(200, json={"id": 15, "name": "IR64 Parboiled Rice"})
        if path == "/api/reports/sales/summary":
            payload = {
                "totalOrders": 12,
                "totalQuantityMt": 1850.25,
                "companyId": params.get("companyId"),
            }
            return httpx.Response(200, json=payload)
        if path == "/api/sales-contracts/9999":
            return httpx.Response(404, json={"message": "Not found"})
        return httpx.Response(404, json={"message": "Unhandled mock path"})

    async with app.router.lifespan_context(app):
        app.state.container.nestjs_client._client = httpx.AsyncClient(
            base_url="http://nestjs.local/api",
            transport=httpx.MockTransport(_erp_handler),
        )

        async def _db_up() -> DependencyCheckResult:
            return DependencyCheckResult(status="up", latency_ms=1.0, detail="DB up")

        app.state.container.database.check_readiness = _db_up  # type: ignore[method-assign]

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            headers = {
                "X-API-Key": "test-api-key-123",
                "X-Company-ID": "3",
                "X-User-ID": "9",
                "X-User-Role": "Manager",
                "Authorization": "Bearer user-jwt-token",
            }

            health_resp = await client.get("/api/v1/tools/health", headers=headers)
            assert health_resp.status_code == 200
            assert health_resp.json()["total_tools"] == 18
            assert health_resp.json()["nestjs"]["status"] == "up"

            cases: list[tuple[str, dict[str, object], object]] = [
                (
                    "search_customer",
                    {"query": "Kenya"},
                    lambda d: d["resolved_partner_role_id"] == 11 and d["items"][0]["id"] == 101,
                ),
                (
                    "get_customer",
                    {"partner_id": 101},
                    lambda d: d["partner"]["entityName"] == "Kenya Agro Buyers Ltd",
                ),
                (
                    "search_supplier",
                    {"query": "Gujarat"},
                    lambda d: d["resolved_partner_role_id"] == 22 and d["items"][0]["id"] == 202,
                ),
                (
                    "get_supplier",
                    {"partner_id": 202},
                    lambda d: d["partner"]["entityName"] == "Gujarat Mills Co",
                ),
                (
                    "search_sales_contract",
                    {"status": "Active"},
                    lambda d: d["items"][0]["contractNumber"] == "BA.K1/2627",
                ),
                ("get_sales_contract", {"contract_id": 42}, lambda d: d["contract"]["id"] == 42),
                (
                    "search_purchase_contract",
                    {"sales_contract_id": 42},
                    lambda d: d["items"][0]["contractNumber"] == "PC-MTT-001001",
                ),
                (
                    "get_purchase_contract",
                    {"contract_id": 55},
                    lambda d: d["contract"]["id"] == 55,
                ),
                (
                    "search_shipments",
                    {"status": "Executed"},
                    lambda d: d["items"][0]["shipmentNo"] == "SHP-88",
                ),
                ("get_shipment", {"shipment_id": 88}, lambda d: d["shipment"]["id"] == 88),
                (
                    "search_invoice",
                    {"sales_contract_id": 42},
                    lambda d: d["items"][0]["invoiceNumber"] == "EXP-001-K",
                ),
                ("get_invoice", {"invoice_id": 7}, lambda d: d["invoice"]["id"] == 7),
                (
                    "search_product",
                    {"query": "Rice"},
                    lambda d: d["items"][0]["name"] == "IR64 Parboiled Rice",
                ),
                ("get_product", {"product_id": 15}, lambda d: d["product"]["id"] == 15),
                (
                    "dashboard_summary",
                    {"year": "2026"},
                    lambda d: d["summary"]["totalOrders"] == 12
                    and d["summary"]["companyId"] == "3",
                ),
            ]

            for tool_name, args, assertion in cases:
                resp = await client.post(
                    f"/api/v1/tools/{tool_name}/execute",
                    headers=headers,
                    json={"arguments": args},
                )
                assert resp.status_code == 200, f"{tool_name} HTTP status failed"
                body = resp.json()
                assert body["success"] is True, f"{tool_name} failed: {body}"
                assert body["metadata"]["is_mock"] is False
                assert assertion(body["data"]), f"{tool_name} assertion failed: {body['data']}"

            # Verify 404 from NestJS maps cleanly into failure ToolResponse
            missing = await client.post(
                "/api/v1/tools/get_sales_contract/execute",
                headers=headers,
                json={"arguments": {"contract_id": 9999}},
            )
            assert missing.status_code == 200
            assert missing.json()["success"] is False
            assert missing.json()["error"]["code"] == "NESTJS_NOT_FOUND"

            # Verify /ready?check_erp=true reports all 18 tools
            ready_erp = await client.get("/ready?check_erp=true")
            assert ready_erp.status_code == 200
            assert ready_erp.json()["checks"]["erp_tools"]["metadata"]["total_tools"] == 18

    # Verify NestJS received forwarded Authorization & X-Company-ID headers
    partner_req = next(req for req in recorded_requests if req[0] == "/api/masters/partners")
    assert partner_req[2]["authorization"] == "Bearer user-jwt-token"
    assert partner_req[2]["x-company-id"] == "3"
