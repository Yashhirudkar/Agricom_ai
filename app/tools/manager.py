"""Tool Manager orchestrating tool discovery, permission checks, execution, and health."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

from app.config.settings import Settings
from app.core.exceptions import NotFoundError
from app.core.logging import get_logger
from app.services.nestjs_client import NestJsClient
from app.tools.models import ToolGatewayHealthResponse, ToolMetadata, ToolResponse
from app.tools.permissions import ToolExecutionContext
from app.tools.registry import ToolRegistry

if TYPE_CHECKING:
    from app.erp_engine.metadata_client import ErpMetadataRegistry

logger = get_logger("agricom.ai.tools.manager")


class ToolManager:
    """Single entry point for inspecting and invoking registered ERP tools."""

    def __init__(
        self,
        *,
        settings: Settings,
        nestjs_client: NestJsClient,
        registry: ToolRegistry | None = None,
        auto_discover: bool = True,
    ) -> None:
        self._settings = settings
        self._nestjs_client = nestjs_client
        self._registry = registry or ToolRegistry()
        if auto_discover:
            self._registry.discover_tools(
                package_name="app.tools.erp",
                dependencies={
                    "settings": settings,
                    "nestjs_client": nestjs_client,
                    "timeout_seconds": settings.tool_default_timeout_seconds,
                },
            )

    @property
    def registry(self) -> ToolRegistry:
        return self._registry

    def sync_metadata_tools(self, metadata_registry: ErpMetadataRegistry) -> int:
        """Auto-register BaseTools from live NestJS / OpenAPI metadata without duplicates."""
        if not metadata_registry.is_loaded:
            return 0
        from app.tools.dynamic import build_dynamic_tools_from_metadata

        graph = metadata_registry.graph
        dynamic_tools = build_dynamic_tools_from_metadata(
            endpoints=graph.endpoints,
            entities=graph.entities,
            nestjs_client=self._nestjs_client,
            timeout_seconds=self._settings.tool_default_timeout_seconds,
        )
        added = 0
        for dt in dynamic_tools:
            existing = self._registry._tools.get(dt.name)
            if existing is None or getattr(existing, "requires_approval", None) is not None and (
                existing.__class__.__name__ == "DynamicErpApiTool"
            ):
                self._registry.register(dt, replace=True)
                added += 1
        logger.info("metadata_tools_synced", count=added, version=graph.version[:12])
        return added

    def list_metadata(self, name: str | None = None) -> list[ToolMetadata]:
        return self._registry.get_metadata(name)

    async def execute_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        context: ToolExecutionContext | None = None,
    ) -> ToolResponse:
        """Lookup and execute a registered tool with standardized error envelopes."""
        ctx = context or ToolExecutionContext(correlation_id=str(uuid.uuid4()))
        if not ctx.correlation_id:
            ctx = ctx.model_copy(update={"correlation_id": str(uuid.uuid4())})

        try:
            tool = self._registry.get(tool_name)
        except NotFoundError as exc:
            return ToolResponse.fail(
                tool_name=tool_name,
                code=exc.error_code,
                message=exc.message,
                correlation_id=ctx.correlation_id,
            )
        return await tool.run(arguments or {}, ctx)

    async def health_check(self) -> ToolGatewayHealthResponse:
        """Verify NestJS connectivity, auth status, latency, and tool availability."""
        nestjs_status = await self._nestjs_client.ping()
        reg_health = self._registry.health_status()

        overall = (
            "healthy"
            if nestjs_status.status == "up" and reg_health["total_tools"] > 0
            else "degraded"
        )
        return ToolGatewayHealthResponse(
            status=overall,
            total_tools=reg_health["total_tools"],
            available_tools=reg_health["available_tools"],
            nestjs=nestjs_status,
        )
