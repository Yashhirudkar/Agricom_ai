"""Real Shipment tools wired to NestJS /shipments endpoints."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.tools.erp._shared import NestJsApiTool
from app.tools.permissions import PermissionLevel, ToolExecutionContext


class SearchShipmentsInput(BaseModel):
    query: str | None = Field(default=None, max_length=120)
    business_reference: str | None = Field(default=None, max_length=64)
    status: str | None = Field(default=None, max_length=40)
    tab: str | None = Field(default=None, max_length=20)
    timeline: str | None = Field(default=None, max_length=20)
    sales_contract_id: int | None = Field(default=None, ge=1)
    buyer_id: int | None = Field(default=None, ge=1)
    seller_id: int | None = Field(default=None, ge=1)
    product_id: int | None = Field(default=None, ge=1)
    country: str | None = Field(default=None, max_length=80)
    currency: str | None = Field(default=None, max_length=10)
    financial_year: str | None = Field(default=None, max_length=16)
    page: int = Field(default=1, ge=1)
    limit: int = Field(default=20, ge=1, le=100)


class SearchShipmentsOutput(BaseModel):
    items: list[dict[str, Any]] = Field(default_factory=list)
    total: int = 0
    page: int = 1
    limit: int = 20


class SearchShipmentsTool(NestJsApiTool[SearchShipmentsInput, SearchShipmentsOutput]):
    name = "search_shipments"
    description = "Search Shipments via NestJS /shipments."
    category = "shipments"
    input_schema = SearchShipmentsInput
    output_schema = SearchShipmentsOutput
    permission_level = PermissionLevel.READ
    required_permissions = ("shipment:read",)
    is_mock = False

    async def execute(
        self, input_data: SearchShipmentsInput, context: ToolExecutionContext
    ) -> SearchShipmentsOutput:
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
        if input_data.tab:
            params["tab"] = input_data.tab
        if input_data.timeline:
            params["timeline"] = input_data.timeline
        if input_data.sales_contract_id is not None:
            params["salesContractId"] = input_data.sales_contract_id
        if input_data.buyer_id is not None:
            params["buyerId"] = input_data.buyer_id
        if input_data.seller_id is not None:
            params["sellerId"] = input_data.seller_id
        if input_data.product_id is not None:
            params["productId"] = input_data.product_id
        if input_data.country:
            params["country"] = input_data.country
        if input_data.currency:
            params["currency"] = input_data.currency
        if input_data.financial_year:
            params["financialYear"] = input_data.financial_year

        raw = await self._erp_get("/shipments", context, params=params)
        items, total, _ = self.normalize_list_response(raw)
        return SearchShipmentsOutput(
            items=items,
            total=total,
            page=input_data.page,
            limit=input_data.limit,
        )


class GetShipmentInput(BaseModel):
    shipment_id: int = Field(ge=1)


class GetShipmentOutput(BaseModel):
    shipment: dict[str, Any]


class GetShipmentTool(NestJsApiTool[GetShipmentInput, GetShipmentOutput]):
    name = "get_shipment"
    description = "Fetch Shipment details and readiness state by ID via NestJS /shipments/:id."
    category = "shipments"
    input_schema = GetShipmentInput
    output_schema = GetShipmentOutput
    permission_level = PermissionLevel.READ
    required_permissions = ("shipment:read",)
    is_mock = False

    async def execute(
        self, input_data: GetShipmentInput, context: ToolExecutionContext
    ) -> GetShipmentOutput:
        raw = await self._erp_get(f"/shipments/{input_data.shipment_id}", context)
        return GetShipmentOutput(shipment=self.normalize_single_response(raw))
