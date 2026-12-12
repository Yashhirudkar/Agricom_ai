"""Real Product tools wired to NestJS /masters/products endpoints."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.tools.erp._shared import NestJsApiTool
from app.tools.permissions import PermissionLevel, ToolExecutionContext


class SearchProductInput(BaseModel):
    query: str | None = Field(default=None, max_length=120)
    category_id: int | None = Field(default=None, ge=1)
    country: str | None = Field(default=None, max_length=80)
    hs_code: str | None = Field(default=None, max_length=32)
    is_active: bool | None = Field(default=True)
    page: int = Field(default=1, ge=1)
    limit: int = Field(default=20, ge=1, le=100)


class SearchProductOutput(BaseModel):
    items: list[dict[str, Any]] = Field(default_factory=list)
    total: int = 0
    page: int = 1
    limit: int = 20


class SearchProductTool(NestJsApiTool[SearchProductInput, SearchProductOutput]):
    name = "search_product"
    description = "Search traded commodities and products via NestJS /masters/products."
    category = "products"
    input_schema = SearchProductInput
    output_schema = SearchProductOutput
    permission_level = PermissionLevel.READ
    required_permissions = ("product:read",)
    is_mock = False

    async def execute(
        self, input_data: SearchProductInput, context: ToolExecutionContext
    ) -> SearchProductOutput:
        params: dict[str, Any] = {
            "page": input_data.page,
            "limit": input_data.limit,
        }
        if input_data.query:
            params["search"] = input_data.query
        if input_data.category_id is not None:
            params["categoryId"] = input_data.category_id
        if input_data.country:
            params["country"] = input_data.country
        if input_data.hs_code:
            params["hsCode"] = input_data.hs_code
        if input_data.is_active is not None:
            params["isActive"] = str(input_data.is_active).lower()

        raw = await self._erp_get("/masters/products", context, params=params)
        items, total, _ = self.normalize_list_response(raw)
        return SearchProductOutput(
            items=items,
            total=total,
            page=input_data.page,
            limit=input_data.limit,
        )


class GetProductInput(BaseModel):
    product_id: int = Field(ge=1)


class GetProductOutput(BaseModel):
    product: dict[str, Any]


class GetProductTool(NestJsApiTool[GetProductInput, GetProductOutput]):
    name = "get_product"
    description = "Fetch full product details by ID via NestJS /masters/products/:id."
    category = "products"
    input_schema = GetProductInput
    output_schema = GetProductOutput
    permission_level = PermissionLevel.READ
    required_permissions = ("product:read",)
    is_mock = False

    async def execute(
        self, input_data: GetProductInput, context: ToolExecutionContext
    ) -> GetProductOutput:
        raw = await self._erp_get(f"/masters/products/{input_data.product_id}", context)
        return GetProductOutput(product=self.normalize_single_response(raw))
