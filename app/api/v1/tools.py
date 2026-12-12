"""ERP Tool Gateway discovery, health, and test execution endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Header, Request

from app.api.dependencies import get_tool_manager
from app.config.settings import AppEnvironment, Settings, get_settings
from app.core.security import require_api_key, require_internal_service
from app.tools.manager import ToolManager
from app.tools.models import (
    ToolExecuteRequest,
    ToolGatewayHealthResponse,
    ToolMetadata,
    ToolResponse,
)
from app.tools.permissions import (
    ToolExecutionContext,
    resolve_permission_levels_for_role,
)


async def _enforce_tools_security(
    request: Request,
    settings: Settings = Depends(get_settings),
    _api_key: str = Depends(require_api_key),
) -> None:
    """Enforce API Key always, plus internal service auth in production or when configured."""
    active_settings = getattr(request.app.state, "settings", None) or settings
    if (
        active_settings.require_internal_service_on_chat
        or active_settings.app_env == AppEnvironment.PRODUCTION
    ):
        await require_internal_service(
            request=request,
            settings=active_settings,
            x_internal_service_id=request.headers.get("X-Internal-Service-ID"),
            x_internal_service_secret=request.headers.get("X-Internal-Service-Secret"),
            x_internal_signature=request.headers.get("X-Internal-Signature"),
            x_internal_timestamp=request.headers.get("X-Internal-Timestamp"),
            x_company_id=request.headers.get("X-Company-ID"),
            x_user_id=request.headers.get("X-User-ID"),
            x_user_role=request.headers.get("X-User-Role"),
        )


tools_router = APIRouter(
    prefix="/tools",
    tags=["ERP Tool Gateway"],
    dependencies=[Depends(_enforce_tools_security)],
)


@tools_router.get(
    "",
    response_model=list[ToolMetadata],
    summary="List registered ERP gateway tools",
    description="Returns metadata, permissions, and JSON schemas for all auto-discovered tools.",
)
async def list_registered_tools(
    tool_manager: ToolManager = Depends(get_tool_manager),
) -> list[ToolMetadata]:
    return tool_manager.list_metadata()


@tools_router.get(
    "/health",
    response_model=ToolGatewayHealthResponse,
    summary="Check ERP Tool Gateway & NestJS connectivity health",
    description=(
        "Verifies NestJS internal reachability, auth status, latency, and registered tools."
    ),
)
async def check_tools_health(
    tool_manager: ToolManager = Depends(get_tool_manager),
) -> ToolGatewayHealthResponse:
    return await tool_manager.health_check()


@tools_router.post(
    "/{tool_name}/execute",
    response_model=ToolResponse,
    summary="Execute a registered ERP gateway tool",
    description=(
        "Validates caller permissions, input schema, and executes a tool through the Tool Manager."
    ),
)
async def execute_registered_tool(
    tool_name: str,
    body: ToolExecuteRequest,
    request: Request,
    x_company_id: str | None = Header(default=None, alias="X-Company-ID"),
    x_user_id: str | None = Header(default=None, alias="X-User-ID"),
    x_user_role: str | None = Header(default=None, alias="X-User-Role"),
    x_user_permissions: str | None = Header(default=None, alias="X-User-Permissions"),
    x_correlation_id: str | None = Header(default=None, alias="X-Correlation-ID"),
    authorization: str | None = Header(default=None, alias="Authorization"),
    tool_manager: ToolManager = Depends(get_tool_manager),
) -> ToolResponse:
    correlation_id = x_correlation_id or getattr(request.state, "request_id", None)
    company_id = int(x_company_id) if x_company_id and x_company_id.isdigit() else None
    user_id = int(x_user_id) if x_user_id and x_user_id.isdigit() else None
    granted = {
        p.strip() for p in (x_user_permissions or "").split(",") if p.strip()
    }
    levels = resolve_permission_levels_for_role(x_user_role)
    is_super_admin = bool(
        x_user_role and x_user_role.strip().lower().replace(" ", "_") == "super_admin"
    )

    context = ToolExecutionContext(
        correlation_id=correlation_id,
        company_id=company_id,
        user_id=user_id,
        role_name=x_user_role,
        is_super_admin=is_super_admin,
        permission_levels=levels,
        granted_permissions=granted,
        bearer_token=authorization,
    )
    return await tool_manager.execute_tool(tool_name, body.arguments, context=context)
