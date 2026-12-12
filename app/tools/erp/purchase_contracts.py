"""Real Purchase Contract tools wired to NestJS /purchase-contracts endpoints."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.tools.erp._shared import NestJsApiTool
from app.tools.permissions import PermissionLevel, ToolExecutionContext


class SearchPurchaseContractInput(BaseModel):
    query: str | None = Field(default=None, max_length=120)
    business_reference: str | None = Field(default=None, max_length=64)
    status: str | None = Field(default=None, max_length=40)
    buyer_id: int | None = Field(default=None, ge=1)
    sales_contract_id: int | None = Field(default=None, ge=1)
    financial_year: str | None = Field(default=None, max_length=16)
    page: int = Field(default=1, ge=1)
    limit: int = Field(default=20, ge=1, le=100)


class SearchPurchaseContractOutput(BaseModel):
    items: list[dict[str, Any]] = Field(default_factory=list)
    total: int = 0
    page: int = 1
    limit: int = 20


class SearchPurchaseContractTool(
    NestJsApiTool[SearchPurchaseContractInput, SearchPurchaseContractOutput]
):
    name = "search_purchase_contract"
    description = "Search Purchase Contracts (SC & MTT) via NestJS /purchase-contracts."
    category = "purchase_contracts"
    input_schema = SearchPurchaseContractInput
    output_schema = SearchPurchaseContractOutput
    permission_level = PermissionLevel.READ
    required_permissions = ("purchase-contract:read",)
    is_mock = False

    async def execute(
        self, input_data: SearchPurchaseContractInput, context: ToolExecutionContext
    ) -> SearchPurchaseContractOutput:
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
        if input_data.sales_contract_id is not None:
            params["salesContractId"] = input_data.sales_contract_id
        if input_data.financial_year:
            params["financialYear"] = input_data.financial_year

        raw = await self._erp_get("/purchase-contracts", context, params=params)
        items, total, _ = self.normalize_list_response(raw)
        return SearchPurchaseContractOutput(
            items=items,
            total=total,
            page=input_data.page,
            limit=input_data.limit,
        )


class GetPurchaseContractInput(BaseModel):
    contract_id: int = Field(ge=1)


class GetPurchaseContractOutput(BaseModel):
    contract: dict[str, Any]


class GetPurchaseContractTool(
    NestJsApiTool[GetPurchaseContractInput, GetPurchaseContractOutput]
):
    name = "get_purchase_contract"
    description = "Fetch Purchase Contract details by ID from NestJS /purchase-contracts/:id."
    category = "purchase_contracts"
    input_schema = GetPurchaseContractInput
    output_schema = GetPurchaseContractOutput
    permission_level = PermissionLevel.READ
    required_permissions = ("purchase-contract:read",)
    is_mock = False

    async def execute(
        self, input_data: GetPurchaseContractInput, context: ToolExecutionContext
    ) -> GetPurchaseContractOutput:
        raw = await self._erp_get(f"/purchase-contracts/{input_data.contract_id}", context)
        return GetPurchaseContractOutput(contract=self.normalize_single_response(raw))
