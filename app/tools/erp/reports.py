"""Real Dashboard reporting tool wired to NestJS /reports/sales/summary."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.tools.erp._shared import NestJsApiTool
from app.tools.permissions import PermissionLevel, ToolExecutionContext


class DashboardSummaryInput(BaseModel):
    year: str | None = Field(default=None, max_length=8)
    month: str | None = Field(default=None, max_length=4)
    date_range: str | None = Field(default=None, max_length=40)
    business_reference: str | None = Field(default=None, max_length=64)


class DashboardSummaryOutput(BaseModel):
    summary: dict[str, Any]


class DashboardSummaryTool(NestJsApiTool[DashboardSummaryInput, DashboardSummaryOutput]):
    name = "dashboard_summary"
    description = "Fetch live sales dashboard summary metrics via NestJS /reports/sales/summary."
    category = "reports"
    input_schema = DashboardSummaryInput
    output_schema = DashboardSummaryOutput
    permission_level = PermissionLevel.MANAGER
    required_permissions = ("sales_report:read",)
    is_mock = False

    async def execute(
        self, input_data: DashboardSummaryInput, context: ToolExecutionContext
    ) -> DashboardSummaryOutput:
        params: dict[str, Any] = {}
        if context.company_id is not None:
            params["companyId"] = context.company_id
        if input_data.year:
            params["year"] = input_data.year
        if input_data.month:
            params["month"] = input_data.month
        if input_data.date_range:
            params["dateRange"] = input_data.date_range
        if input_data.business_reference:
            params["businessReference"] = input_data.business_reference

        raw = await self._erp_get("/reports/sales/summary", context, params=params)
        return DashboardSummaryOutput(summary=self.normalize_single_response(raw))
