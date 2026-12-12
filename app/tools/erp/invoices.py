"""Real Export Invoice tools wired to NestJS /export-invoices endpoints."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.tools.erp._shared import NestJsApiTool
from app.tools.permissions import PermissionLevel, ToolExecutionContext


class SearchInvoiceInput(BaseModel):
    query: str | None = Field(default=None, max_length=120)
    business_reference: str | None = Field(default=None, max_length=64)
    sales_contract_id: int | None = Field(default=None, ge=1)
    shipment_id: int | None = Field(default=None, ge=1)
    status: str | None = Field(default=None, max_length=40)
    currency: str | None = Field(default=None, max_length=10)
    page: int = Field(default=1, ge=1)
    limit: int = Field(default=20, ge=1, le=100)


class SearchInvoiceOutput(BaseModel):
    items: list[dict[str, Any]] = Field(default_factory=list)
    total: int = 0
    page: int = 1
    limit: int = 20


class SearchInvoiceTool(NestJsApiTool[SearchInvoiceInput, SearchInvoiceOutput]):
    name = "search_invoice"
    description = "Search Export Invoices via NestJS /export-invoices."
    category = "invoices"
    input_schema = SearchInvoiceInput
    output_schema = SearchInvoiceOutput
    permission_level = PermissionLevel.READ
    required_permissions = ("export_invoice:read",)
    is_mock = False

    async def execute(
        self, input_data: SearchInvoiceInput, context: ToolExecutionContext
    ) -> SearchInvoiceOutput:
        params: dict[str, Any] = {
            "page": input_data.page,
            "limit": input_data.limit,
        }
        if input_data.query:
            params["search"] = input_data.query
        if input_data.business_reference:
            params["businessReference"] = input_data.business_reference
        if input_data.sales_contract_id is not None:
            params["salesContractId"] = input_data.sales_contract_id
        if input_data.shipment_id is not None:
            params["shipmentId"] = input_data.shipment_id
        if input_data.status:
            params["status"] = input_data.status
        if input_data.currency:
            params["currency"] = input_data.currency

        raw = await self._erp_get("/export-invoices", context, params=params)
        items, total, _ = self.normalize_list_response(raw)
        return SearchInvoiceOutput(
            items=items,
            total=total,
            page=input_data.page,
            limit=input_data.limit,
        )


class GetInvoiceInput(BaseModel):
    invoice_id: int = Field(ge=1)


class GetInvoiceOutput(BaseModel):
    invoice: dict[str, Any]


class GetInvoiceTool(NestJsApiTool[GetInvoiceInput, GetInvoiceOutput]):
    name = "get_invoice"
    description = "Fetch Export Invoice details by ID via NestJS /export-invoices/:id."
    category = "invoices"
    input_schema = GetInvoiceInput
    output_schema = GetInvoiceOutput
    permission_level = PermissionLevel.READ
    required_permissions = ("export_invoice:read",)
    is_mock = False

    async def execute(
        self, input_data: GetInvoiceInput, context: ToolExecutionContext
    ) -> GetInvoiceOutput:
        raw = await self._erp_get(f"/export-invoices/{input_data.invoice_id}", context)
        return GetInvoiceOutput(invoice=self.normalize_single_response(raw))
