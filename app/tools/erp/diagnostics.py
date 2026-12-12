"""Temporary Phase 3A diagnostic & mock gateway tools (`get_system_time`, `ping_erp`, mock)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone
from typing import Any

from pydantic import BaseModel, Field

from app.services.nestjs_client import NestJsClient
from app.tools.base import BaseTool
from app.tools.erp._shared import NestJsApiTool
from app.tools.permissions import PermissionLevel, ToolExecutionContext


class EmptyInput(BaseModel):
    pass


class SystemTimeOutput(BaseModel):
    utc_iso: str
    ist_iso: str
    unix_epoch: int


class GetSystemTimeTool(BaseTool[EmptyInput, SystemTimeOutput]):
    name = "get_system_time"
    description = "Return current AI Service server UTC and IST timestamps."
    category = "diagnostics"
    input_schema = EmptyInput
    output_schema = SystemTimeOutput
    permission_level = PermissionLevel.READ
    required_permissions = ()
    is_mock = False

    async def execute(
        self, input_data: EmptyInput, context: ToolExecutionContext
    ) -> SystemTimeOutput:
        now_utc = datetime.now(UTC)
        ist_tz = timezone(timedelta(hours=5, minutes=30))
        return SystemTimeOutput(
            utc_iso=now_utc.isoformat(),
            ist_iso=now_utc.astimezone(ist_tz).isoformat(),
            unix_epoch=int(now_utc.timestamp()),
        )


class PingErpOutput(BaseModel):
    status: str
    latency_ms: float | None = None
    detail: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class PingErpTool(NestJsApiTool[EmptyInput, PingErpOutput]):
    name = "ping_erp"
    description = "Probe NestJS ERP connectivity, internal authentication, and latency."
    category = "diagnostics"
    input_schema = EmptyInput
    output_schema = PingErpOutput
    permission_level = PermissionLevel.READ
    required_permissions = ()
    is_mock = False

    def __init__(self, *, nestjs_client: NestJsClient, timeout_seconds: float = 15.0) -> None:
        super().__init__(nestjs_client=nestjs_client, timeout_seconds=timeout_seconds)

    async def execute(
        self, input_data: EmptyInput, context: ToolExecutionContext
    ) -> PingErpOutput:
        result = await self._nestjs.ping()
        return PingErpOutput(
            status=result.status,
            latency_ms=result.latency_ms,
            detail=result.detail,
            metadata=result.metadata,
        )


class DashboardMockInput(BaseModel):
    period: str = Field(default="current_month", max_length=32)


class DashboardMockOutput(BaseModel):
    period: str
    source: str
    active_sales_contracts: int
    active_shipments: int
    pending_export_invoices: int
    total_contracted_mt: float
    note: str


class GetDashboardSummaryMockTool(BaseTool[DashboardMockInput, DashboardMockOutput]):
    name = "get_dashboard_summary_mock"
    description = "Temporary deterministic mock ERP dashboard summary for Phase 3A testing."
    category = "diagnostics"
    input_schema = DashboardMockInput
    output_schema = DashboardMockOutput
    permission_level = PermissionLevel.MANAGER
    required_permissions = ("sales_report:read",)
    is_mock = True

    async def execute(
        self, input_data: DashboardMockInput, context: ToolExecutionContext
    ) -> DashboardMockOutput:
        return DashboardMockOutput(
            period=input_data.period,
            source="phase3a-mock",
            active_sales_contracts=12,
            active_shipments=18,
            pending_export_invoices=4,
            total_contracted_mt=2450.5,
            note="Temporary mock output pending live NestJS internal endpoint wiring.",
        )
