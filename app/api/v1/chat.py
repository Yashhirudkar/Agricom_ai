"""Gemini chat and SSE streaming endpoints."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, Header, Request
from fastapi.responses import StreamingResponse

from app.api.dependencies import get_chat_service
from app.chat.service import ChatService
from app.config.settings import AppEnvironment, Settings, get_settings
from app.core.security import require_api_key, require_internal_service
from app.models.schemas.chat import (
    ChatApprovalRequest,
    ChatRequest,
    ChatResponse,
    CountTokensRequest,
    CountTokensResponse,
)
from app.models.schemas.common import DependencyCheckResult
from app.tools.permissions import ToolExecutionContext, resolve_permission_levels_for_role


async def _enforce_chat_security(
    request: Request,
    settings: Settings = Depends(get_settings),
    _api_key: str = Depends(require_api_key),
) -> None:
    """Enforce API Key on all chat endpoints, plus internal service auth when required."""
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


chat_router = APIRouter(
    prefix="/chat",
    tags=["Gemini Chat"],
    dependencies=[Depends(_enforce_chat_security)],
)


def _build_chat_tool_context(
    request: Request,
    x_company_id: str | None,
    x_user_id: str | None,
    x_user_role: str | None,
    x_user_permissions: str | None,
    authorization: str | None,
) -> ToolExecutionContext:
    active_settings = getattr(request.app.state, "settings", None) or get_settings()
    has_caller_jwt = bool(authorization and authorization.strip())
    has_internal_ai_key = bool(
        active_settings.internal_ai_service_key
        and active_settings.internal_ai_service_key.get_secret_value().strip()
    )

    # Trusted internal AI mode gets Super Admin privileges only when no caller JWT is set.
    if not has_caller_jwt and has_internal_ai_key and not x_user_role:
        return ToolExecutionContext(
            correlation_id=getattr(request.state, "request_id", None),
            company_id=int(x_company_id) if x_company_id and x_company_id.isdigit() else None,
            user_id=None,
            role_name="super_admin",
            is_super_admin=True,
            permission_levels=resolve_permission_levels_for_role("super_admin"),
            granted_permissions={"*"},
            bearer_token=None,
        )

    granted = {p.strip() for p in (x_user_permissions or "").split(",") if p.strip()}
    levels = resolve_permission_levels_for_role(x_user_role)
    is_super_admin = bool(
        x_user_role and x_user_role.strip().lower().replace(" ", "_") == "super_admin"
    )
    return ToolExecutionContext(
        correlation_id=getattr(request.state, "request_id", None),
        company_id=int(x_company_id) if x_company_id and x_company_id.isdigit() else None,
        user_id=int(x_user_id) if x_user_id and x_user_id.isdigit() else None,
        role_name=x_user_role,
        is_super_admin=is_super_admin,
        permission_levels=levels,
        granted_permissions=granted,
        bearer_token=authorization,
    )


@chat_router.post(
    "",
    response_model=ChatResponse,
    summary="Send message to ERP-First Agent / Multi-LLM Router",
    description=(
        "Routes ERP operational queries through live NestJS tools first (zero hallucinations), "
        "or general queries through the Multi-LLM Router."
    ),
)
async def send_chat_message(
    body: ChatRequest,
    request: Request,
    x_company_id: str | None = Header(default=None, alias="X-Company-ID"),
    x_user_id: str | None = Header(default=None, alias="X-User-ID"),
    x_user_role: str | None = Header(default=None, alias="X-User-Role"),
    x_user_permissions: str | None = Header(default=None, alias="X-User-Permissions"),
    authorization: str | None = Header(default=None, alias="Authorization"),
    chat_service: ChatService = Depends(get_chat_service),
) -> ChatResponse:
    ctx = _build_chat_tool_context(
        request, x_company_id, x_user_id, x_user_role, x_user_permissions, authorization
    )
    return await chat_service.send_message(
        message=body.message,
        conversation_id=body.conversation_id,
        provider=body.provider,
        model=body.model,
        task=body.task,
        context=ctx,
    )


@chat_router.post(
    "/stream",
    summary="Stream ERP-First Agent / Multi-LLM response via SSE",
    description="Server-Sent Events stream emitting start, delta, done, and error events.",
)
async def stream_chat_message(
    body: ChatRequest,
    request: Request,
    x_company_id: str | None = Header(default=None, alias="X-Company-ID"),
    x_user_id: str | None = Header(default=None, alias="X-User-ID"),
    x_user_role: str | None = Header(default=None, alias="X-User-Role"),
    x_user_permissions: str | None = Header(default=None, alias="X-User-Permissions"),
    authorization: str | None = Header(default=None, alias="Authorization"),
    chat_service: ChatService = Depends(get_chat_service),
) -> StreamingResponse:
    # Validate message constraints upfront so invalid length returns HTTP 422 before SSE starts
    chat_service._validate_message_length(body.message)
    ctx = _build_chat_tool_context(
        request, x_company_id, x_user_id, x_user_role, x_user_permissions, authorization
    )

    async def _sse_generator() -> AsyncIterator[str]:
        async for item in chat_service.stream_message(
            message=body.message,
            conversation_id=body.conversation_id,
            provider=body.provider,
            model=body.model,
            task=body.task,
            context=ctx,
        ):
            payload = json.dumps(item.data, ensure_ascii=False)
            yield f"event: {item.event}\ndata: {payload}\n\n"

    return StreamingResponse(
        _sse_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@chat_router.post(
    "/count-tokens",
    response_model=CountTokensResponse,
    summary="Count prompt tokens via Multi-LLM Router",
)
async def count_chat_tokens(
    body: CountTokensRequest,
    chat_service: ChatService = Depends(get_chat_service),
) -> CountTokensResponse:
    return await chat_service.count_tokens(
        message=body.message,
        conversation_id=body.conversation_id,
        provider=body.provider,
    )


@chat_router.get(
    "/health",
    response_model=DependencyCheckResult,
    summary="Check Gemini API connectivity",
)
async def chat_health_check(
    chat_service: ChatService = Depends(get_chat_service),
) -> DependencyCheckResult:
    return await chat_service.health_check()


@chat_router.post(
    "/approval",
    response_model=ChatResponse,
    summary="Approve or reject a paused LangGraph human-approval gate and resume execution",
)
async def approve_chat_action(
    body: ChatApprovalRequest,
    chat_service: ChatService = Depends(get_chat_service),
) -> ChatResponse:
    return await chat_service.approve_thread(
        conversation_id=body.conversation_id,
        approved=body.approved,
        reviewer=body.reviewer,
    )


@chat_router.get(
    "/threads/{conversation_id}",
    summary="Inspect resumable LangGraph checkpoint history for a conversation thread",
)
async def inspect_thread_checkpoints(
    conversation_id: str,
    chat_service: ChatService = Depends(get_chat_service),
) -> dict[str, object]:
    cps = await chat_service.get_thread_checkpoints(conversation_id)
    return {"conversation_id": conversation_id, "checkpoints": cps, "count": len(cps)}
