"""Auto-synthesized BaseTool wrappers from live NestJS / OpenAPI / Swagger metadata."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field

from app.services.nestjs_client import NestJsClient
from app.tools.base import BaseTool
from app.tools.erp._shared import NestJsApiTool
from app.tools.models import ToolMetadata
from app.tools.permissions import PermissionLevel, ToolExecutionContext

if TYPE_CHECKING:
    from app.erp_engine.models import ErpEndpointMetadata, ErpEntityMetadata

_SKIP_PREFIXES = ("/internal/ai", "/health", "/metrics", "/docs", "/swagger")


class DynamicMetadataInput(BaseModel):
    """Flexible validated input for auto-discovered NestJS endpoints."""

    model_config = ConfigDict(extra="allow")

    id: int | str | None = None
    search: str | None = None
    query: str | None = None
    status: str | None = None
    limit: int | None = Field(default=None, ge=1, le=500)
    page: int | None = Field(default=None, ge=1)
    params: dict[str, Any] = Field(default_factory=dict)
    body: dict[str, Any] = Field(default_factory=dict)


class DynamicMetadataOutput(BaseModel):
    """Standardized output payload returned by any dynamic ERP endpoint tool."""

    model_config = ConfigDict(extra="allow")

    endpoint: str
    method: str
    entity_name: str | None = None
    items: list[dict[str, Any]] = Field(default_factory=list)
    total: int = 0
    record: dict[str, Any] | None = None
    raw: Any = None


def derive_dynamic_tool_name(endpoint: ErpEndpointMetadata) -> str:
    """Create a deterministic, collision-safe tool identifier from HTTP method & route."""
    method = endpoint.method.lower()
    raw_path = endpoint.path.lstrip("/")
    raw_path = re.sub(r":([a-zA-Z0-9_]+)", r"by_\1", raw_path)
    raw_path = re.sub(r"\{([a-zA-Z0-9_]+)\}", r"by_\1", raw_path)
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", raw_path).strip("_").lower()
    if not slug:
        slug = "root"
    return f"erp_{method}_{slug}"[:72]


class DynamicErpApiTool(BaseTool[DynamicMetadataInput, DynamicMetadataOutput]):
    """Zero-code BaseTool wrapping any discovered NestJS controller/route/DTO endpoint."""

    input_schema = DynamicMetadataInput
    output_schema = DynamicMetadataOutput
    is_mock = False

    def __init__(
        self,
        *,
        endpoint: ErpEndpointMetadata,
        entity: ErpEntityMetadata | None,
        nestjs_client: NestJsClient,
        timeout_seconds: float = 15.0,
        tool_name: str | None = None,
    ) -> None:
        super().__init__(timeout_seconds=timeout_seconds)
        self._endpoint = endpoint
        self._entity = entity
        self._nestjs = nestjs_client

        self.name = tool_name or derive_dynamic_tool_name(endpoint)
        self.category = (
            (endpoint.module_name or (entity.name if entity else "dynamic_erp"))
            .strip()
            .lower()
            .replace(" ", "_")
        )
        entity_label = endpoint.entity_name or endpoint.module_name or "ERP resource"
        self.description = (
            f"Auto-discovered {endpoint.method} {endpoint.path} for {entity_label} "
            f"(action={endpoint.crud_action}, controller={endpoint.controller or 'nestjs'})."
        )
        self.required_permissions = tuple(endpoint.permissions)
        if endpoint.method == "DELETE" or endpoint.crud_action == "DELETE":
            self.permission_level = PermissionLevel.ADMIN
            self.requires_approval = True
        elif endpoint.method in {"POST", "PUT", "PATCH"} or endpoint.crud_action in {
            "CREATE",
            "UPDATE",
        }:
            self.permission_level = PermissionLevel.WRITE
            # Allow read-like POST search endpoints without gate; write mutations require approval
            self.requires_approval = not endpoint.path.lower().endswith("/search")
        else:
            self.permission_level = PermissionLevel.READ
            self.requires_approval = False

    def get_metadata(self) -> ToolMetadata:
        schema = dict(self.input_schema.model_json_schema())
        props = dict(schema.get("properties") or {})
        for p in self._endpoint.path_params:
            if p not in props:
                props[p] = {"type": "string", "description": f"Path parameter '{p}'"}
        if self._entity is not None:
            for sf in self._entity.search_fields[:5]:
                if sf not in props:
                    props[sf] = {
                        "type": "string",
                        "description": f"Filterable field '{sf}' on {self._entity.name}",
                    }
            for st_f in self._entity.status_fields[:3]:
                if st_f not in props:
                    enum_vals = self._entity.enums.get(st_f) or []
                    props[st_f] = (
                        {"type": "string", "enum": enum_vals} if enum_vals else {"type": "string"}
                    )
        schema["properties"] = props
        if self._endpoint.path_params:
            schema["required"] = list(self._endpoint.path_params)

        return ToolMetadata(
            name=self.name,
            description=self.description,
            category=self.category,
            permission_level=self.permission_level,
            required_permissions=list(self.required_permissions),
            input_schema=schema,
            output_schema=self.output_schema.model_json_schema(),
            is_mock=False,
            requires_approval=self.requires_approval,
            source="metadata_api",
            http_method=self._endpoint.method,
            api_path=self._endpoint.path,
        )

    def _render_path(self, args: dict[str, Any]) -> tuple[str, set[str]]:
        path = self._endpoint.path
        consumed: set[str] = set()
        for p_name in self._endpoint.path_params:
            val = args.get(p_name)
            if val is None and len(self._endpoint.path_params) == 1:
                val = args.get("id")
                if val is not None:
                    consumed.add("id")
            if val is not None:
                path = path.replace(f":{p_name}", str(val)).replace(f"{{{p_name}}}", str(val))
                consumed.add(p_name)
        return path, consumed

    async def execute(
        self,
        input_data: DynamicMetadataInput,
        context: ToolExecutionContext,
    ) -> DynamicMetadataOutput:
        all_args = input_data.model_dump(exclude_none=True)
        extra_params = dict(all_args.pop("params", {}) or {})
        extra_body = dict(all_args.pop("body", {}) or {})
        rendered_path, consumed = self._render_path(all_args)
        remaining = {k: v for k, v in all_args.items() if k not in consumed}

        if self._endpoint.method in {"GET", "DELETE"}:
            query_params = {**extra_params, **remaining} or None
            body_payload = extra_body or None
        else:
            query_params = extra_params or None
            body_payload = {**extra_body, **remaining} or None

        raw = await self._nestjs.request(
            self._endpoint.method,
            rendered_path,
            params=query_params,
            json=body_payload,
            request_id=context.correlation_id,
            correlation_id=context.correlation_id,
            company_id=context.company_id,
            user_id=context.user_id,
            user_role=context.role_name,
            bearer_token=context.bearer_token,
            ai_tool=self.name,
        )

        if isinstance(raw, dict) and not isinstance(raw.get("data"), list) and "items" not in raw:
            return DynamicMetadataOutput(
                endpoint=rendered_path,
                method=self._endpoint.method,
                entity_name=self._endpoint.entity_name,
                items=[raw],
                total=1,
                record=raw,
                raw=raw,
            )

        items, total, _ = NestJsApiTool.normalize_list_response(raw)
        return DynamicMetadataOutput(
            endpoint=rendered_path,
            method=self._endpoint.method,
            entity_name=self._endpoint.entity_name,
            items=items,
            total=total or len(items),
            record=items[0] if len(items) == 1 else None,
            raw=raw,
        )


def build_dynamic_tools_from_metadata(
    *,
    endpoints: list[ErpEndpointMetadata],
    entities: dict[str, ErpEntityMetadata],
    nestjs_client: NestJsClient,
    timeout_seconds: float = 15.0,
) -> list[DynamicErpApiTool]:
    """Synthesize DynamicErpApiTool wrappers for discovered endpoints without manual code."""
    tools: list[DynamicErpApiTool] = []
    seen_names: set[str] = set()
    for ep in endpoints:
        low_path = ep.path.lower()
        if any(low_path.startswith(pref) for pref in _SKIP_PREFIXES):
            continue
        base_name = derive_dynamic_tool_name(ep)
        candidate = base_name
        suffix = 2
        while candidate in seen_names:
            candidate = f"{base_name}_{suffix}"
            suffix += 1
        seen_names.add(candidate)
        entity = entities.get(ep.entity_name) if ep.entity_name else None
        tools.append(
            DynamicErpApiTool(
                endpoint=ep,
                entity=entity,
                nestjs_client=nestjs_client,
                timeout_seconds=timeout_seconds,
                tool_name=candidate,
            )
        )
    return tools
