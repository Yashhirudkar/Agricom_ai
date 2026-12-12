"""Health, version, and dependency readiness endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, status
from fastapi.responses import JSONResponse

from app.api.dependencies import get_health_service
from app.models.schemas.common import HealthResponse, ReadyResponse, VersionResponse
from app.services.health_service import HealthService

health_router = APIRouter(tags=["Health & System"])


@health_router.get(
    "/health",
    response_model=HealthResponse,
    summary="Liveness check",
    description="Lightweight process liveness probe; optionally verifies Gemini connectivity.",
)
async def health(
    check_gemini: bool = Query(
        default=False,
        description="Also verify Gemini API connectivity.",
    ),
    health_service: HealthService = Depends(get_health_service),
) -> HealthResponse:
    return await health_service.get_health(check_gemini=check_gemini)


@health_router.get(
    "/version",
    response_model=VersionResponse,
    summary="Service version and safe config metadata",
    description=(
        "Returns service version, Python/FastAPI build metadata, and redacted config summary."
    ),
)
async def version(
    health_service: HealthService = Depends(get_health_service),
) -> VersionResponse:
    return health_service.get_version()


@health_router.get(
    "/ready",
    response_model=ReadyResponse,
    responses={
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "model": ReadyResponse,
            "description": "Critical dependency (PostgreSQL) is unreachable.",
        }
    },
    summary="Dependency readiness check",
    description=(
        "Verifies PostgreSQL async pool (+ pgvector check if enabled; optional ERP ping)."
    ),
)
async def ready(
    check_erp: bool = Query(
        default=False,
        description="Also probe NestJS ERP base URL reachability.",
    ),
    health_service: HealthService = Depends(get_health_service),
) -> ReadyResponse | JSONResponse:
    result = await health_service.get_ready(check_erp=check_erp)
    if result.status == "not_ready":
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=result.model_dump(mode="json"),
        )
    return result
