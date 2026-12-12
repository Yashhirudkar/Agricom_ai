"""Real Customer & Supplier tools wired to NestJS PartnerController & PartnerRoleController."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.tools.erp._shared import NestJsApiTool
from app.tools.permissions import PermissionLevel, ToolExecutionContext


class PartnerSearchInput(BaseModel):
    query: str | None = Field(default=None, max_length=120)
    partner_role_id: int | None = Field(default=None, ge=1)
    include_all_roles: bool = Field(default=False)
    country: str | None = Field(default=None, max_length=80)
    dnb_risk_factor: str | None = Field(default=None, max_length=32)
    is_active: bool | None = Field(default=True)
    page: int = Field(default=1, ge=1)
    limit: int = Field(default=20, ge=1, le=100)


class PartnerSearchOutput(BaseModel):
    items: list[dict[str, Any]] = Field(default_factory=list)
    total: int = 0
    page: int = 1
    limit: int = 20
    resolved_partner_role_id: int | None = None


class PartnerGetInput(BaseModel):
    partner_id: int = Field(ge=1)


class PartnerGetOutput(BaseModel):
    partner: dict[str, Any]


async def _resolve_role_id_by_keywords(
    tool: NestJsApiTool[Any, Any],
    context: ToolExecutionContext,
    keywords: tuple[str, ...],
) -> int | None:
    """Lookup tenant partnerRoleId dynamically from /masters/partner-roles/options."""
    raw_roles = await tool._erp_get(
        "/masters/partner-roles/options",
        context,
        params={"limit": 100},
    )
    roles, _, _ = tool.normalize_list_response(raw_roles)
    for role in roles:
        role_name = str(role.get("name", "")).strip().lower()
        if any(kw in role_name for kw in keywords) and isinstance(role.get("id"), int):
            return int(role["id"])
    return None


class SearchCustomerTool(NestJsApiTool[PartnerSearchInput, PartnerSearchOutput]):
    name = "search_customer"
    description = "Search customers/buyers from NestJS /masters/partners."
    category = "customers"
    input_schema = PartnerSearchInput
    output_schema = PartnerSearchOutput
    permission_level = PermissionLevel.READ
    required_permissions = ("partner:read",)
    is_mock = False

    async def execute(
        self, input_data: PartnerSearchInput, context: ToolExecutionContext
    ) -> PartnerSearchOutput:
        role_id = input_data.partner_role_id
        if role_id is None and not input_data.include_all_roles:
            role_id = await _resolve_role_id_by_keywords(
                self, context, ("buyer", "customer", "importer")
            )

        params: dict[str, Any] = {
            "page": input_data.page,
            "limit": input_data.limit,
        }
        if role_id is not None:
            params["partnerRoleId"] = role_id
        if input_data.query:
            params["search"] = input_data.query
        if input_data.country:
            params["country"] = input_data.country
        if input_data.dnb_risk_factor:
            params["dnbRiskFactor"] = input_data.dnb_risk_factor
        if input_data.is_active is not None:
            params["isActive"] = str(input_data.is_active).lower()

        raw = await self._erp_get("/masters/partners", context, params=params)
        items, total, _ = self.normalize_list_response(raw)
        return PartnerSearchOutput(
            items=items,
            total=total,
            page=input_data.page,
            limit=input_data.limit,
            resolved_partner_role_id=role_id,
        )


class GetCustomerTool(NestJsApiTool[PartnerGetInput, PartnerGetOutput]):
    name = "get_customer"
    description = "Get full customer profile by ID from NestJS /masters/partners/:id."
    category = "customers"
    input_schema = PartnerGetInput
    output_schema = PartnerGetOutput
    permission_level = PermissionLevel.READ
    required_permissions = ("partner:read",)
    is_mock = False

    async def execute(
        self, input_data: PartnerGetInput, context: ToolExecutionContext
    ) -> PartnerGetOutput:
        raw = await self._erp_get(f"/masters/partners/{input_data.partner_id}", context)
        return PartnerGetOutput(partner=self.normalize_single_response(raw))


class SearchSupplierTool(NestJsApiTool[PartnerSearchInput, PartnerSearchOutput]):
    name = "search_supplier"
    description = "Search suppliers/sellers from NestJS /masters/partners."
    category = "suppliers"
    input_schema = PartnerSearchInput
    output_schema = PartnerSearchOutput
    permission_level = PermissionLevel.READ
    required_permissions = ("partner:read",)
    is_mock = False

    async def execute(
        self, input_data: PartnerSearchInput, context: ToolExecutionContext
    ) -> PartnerSearchOutput:
        role_id = input_data.partner_role_id
        if role_id is None:
            role_id = await _resolve_role_id_by_keywords(
                self, context, ("supplier", "seller", "vendor")
            )

        params: dict[str, Any] = {
            "page": input_data.page,
            "limit": input_data.limit,
        }
        if role_id is not None:
            params["partnerRoleId"] = role_id
        if input_data.query:
            params["search"] = input_data.query
        if input_data.country:
            params["country"] = input_data.country
        if input_data.dnb_risk_factor:
            params["dnbRiskFactor"] = input_data.dnb_risk_factor
        if input_data.is_active is not None:
            params["isActive"] = str(input_data.is_active).lower()

        raw = await self._erp_get("/masters/partners", context, params=params)
        items, total, _ = self.normalize_list_response(raw)
        return PartnerSearchOutput(
            items=items,
            total=total,
            page=input_data.page,
            limit=input_data.limit,
            resolved_partner_role_id=role_id,
        )


class GetSupplierTool(NestJsApiTool[PartnerGetInput, PartnerGetOutput]):
    name = "get_supplier"
    description = "Get full supplier profile by ID from NestJS /masters/partners/:id."
    category = "suppliers"
    input_schema = PartnerGetInput
    output_schema = PartnerGetOutput
    permission_level = PermissionLevel.READ
    required_permissions = ("partner:read",)
    is_mock = False

    async def execute(
        self, input_data: PartnerGetInput, context: ToolExecutionContext
    ) -> PartnerGetOutput:
        raw = await self._erp_get(f"/masters/partners/{input_data.partner_id}", context)
        return PartnerGetOutput(partner=self.normalize_single_response(raw))
