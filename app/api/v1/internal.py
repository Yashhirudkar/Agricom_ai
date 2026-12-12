"""Authenticated internal foundation route validating NestJS <-> AI Service trust."""

from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter, Depends, Request

from app.core.security import require_api_key, require_internal_service
from app.models.schemas.common import (
    AuthCheckRequest,
    AuthCheckResponse,
    InternalServiceCaller,
)

internal_router = APIRouter(
    prefix="/internal",
    tags=["Internal Service Trust"],
    dependencies=[Depends(require_api_key)],
)


@internal_router.post(
    "/verify",
    response_model=AuthCheckResponse,
    summary="Verify internal API key, service trust, and Pydantic validation",
    description=(
        "Phase 2A foundation diagnostic endpoint verifying X-API-Key, internal service "
        "authentication (HMAC or shared secret), and request validation."
    ),
)
async def verify_internal_connection(
    body: AuthCheckRequest,
    request: Request,
    caller: InternalServiceCaller = Depends(require_internal_service),
) -> AuthCheckResponse:
    return AuthCheckResponse(
        authenticated=True,
        caller=caller,
        echo=body.ping,
        request_id=getattr(request.state, "request_id", None),
        timestamp=datetime.now(UTC),
    )
