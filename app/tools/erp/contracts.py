"""Real Sales Contract tools wired to NestJS /sales-contracts endpoints."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.tools.erp._shared import NestJsApiTool
from app.tools.permissions import PermissionLevel, ToolExecutionContext


class SearchSalesContractInput(BaseModel):
    query: str | None = Field(default=None, max_length=120)
    business_reference: str | None = Field(default=None, max_length=64)
    status: str | None = Field(default=None, max_length=40)
    buyer_id: int | None = Field(default=None, ge=1)
    seller_id: int | None = Field(default=None, ge=1)
    broker_id: int | None = Field(default=None, ge=1)
    partner_id: int | None = Field(default=None, ge=1)
    sales_executive_id: int | None = Field(default=None, ge=1)
    company_id: int | None = Field(default=None, ge=1)
    financial_year: str | None = Field(default=None, max_length=16)
    page: int = Field(default=1, ge=1)
    limit: int = Field(default=20, ge=1, le=100)


class SearchSalesContractOutput(BaseModel):
    items: list[dict[str, Any]] = Field(default_factory=list)
    total: int = 0
    page: int = 1
    limit: int = 20


class SearchSalesContractTool(
    NestJsApiTool[SearchSalesContractInput, SearchSalesContractOutput]
):
    name = "search_sales_contract"
    description = "Search Sales Contracts via NestJS /sales-contracts."
    category = "sales_contracts"
    input_schema = SearchSalesContractInput
    output_schema = SearchSalesContractOutput
    permission_level = PermissionLevel.READ
    required_permissions = ("sales-contract:read",)
    is_mock = False

    async def execute(
        self, input_data: SearchSalesContractInput, context: ToolExecutionContext
    ) -> SearchSalesContractOutput:
        params: dict[str, Any] = {
            "page": input_data.page,
            "limit": input_data.limit,
        }
        if input_data.query:
            params["search"] = input_data.query
        if input_data.business_reference:
            params["businessReference"] = input_data.business_reference
        if input_data.status:
            params["status"] = input_data.status
        if input_data.buyer_id is not None:
            params["buyerId"] = input_data.buyer_id
        if input_data.seller_id is not None:
            params["sellerId"] = input_data.seller_id
        if input_data.broker_id is not None:
            params["brokerId"] = input_data.broker_id
        if input_data.partner_id is not None:
            params["partnerId"] = input_data.partner_id
        if input_data.sales_executive_id is not None:
            params["salesExecutiveId"] = input_data.sales_executive_id
        if input_data.company_id is not None:
            params["companyId"] = input_data.company_id
        if input_data.financial_year:
            params["financialYear"] = input_data.financial_year

        raw = await self._erp_get("/sales-contracts", context, params=params)
        items, total, _ = self.normalize_list_response(raw)
        return SearchSalesContractOutput(
            items=items,
            total=total,
            page=input_data.page,
            limit=input_data.limit,
        )


class GetSalesContractInput(BaseModel):
    contract_id: int = Field(ge=1)


class GetSalesContractOutput(BaseModel):
    contract: dict[str, Any]


class GetSalesContractTool(NestJsApiTool[GetSalesContractInput, GetSalesContractOutput]):
    name = "get_sales_contract"
    description = "Fetch Sales Contract details by ID from NestJS /sales-contracts/:id."
    category = "sales_contracts"
    input_schema = GetSalesContractInput
    output_schema = GetSalesContractOutput
    permission_level = PermissionLevel.READ
    required_permissions = ("sales-contract:read",)
    is_mock = False

    async def execute(
        self, input_data: GetSalesContractInput, context: ToolExecutionContext
    ) -> GetSalesContractOutput:
        raw = await self._erp_get(f"/sales-contracts/{input_data.contract_id}", context)
        return GetSalesContractOutput(contract=self.normalize_single_response(raw))
