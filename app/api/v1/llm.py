"""Multi-LLM Router Admin & Diagnostics APIs (/api/v1/llm/*)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, Request

from app.api.dependencies import get_llm_router
from app.config.settings import AppEnvironment, Settings, get_settings
from app.core.security import require_api_key, require_internal_service
from app.llm.models import (
    LLMHealthOverviewResponse,
    LLMStatisticsResponse,
    ModelCatalogEntry,
    ProvidersListResponse,
    SetProviderRequest,
    SetProviderResponse,
)
from app.llm.router import LLMRouter


async def _enforce_llm_security(
    request: Request,
    settings: Settings = Depends(get_settings),
    _api_key: str = Depends(require_api_key),
) -> None:
    """Enforce API Key on LLM admin endpoints plus internal service auth when enabled."""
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


llm_router_api = APIRouter(
    prefix="/llm",
    tags=["Multi-LLM Router"],
    dependencies=[Depends(_enforce_llm_security)],
)


@llm_router_api.get(
    "/providers",
    response_model=ProvidersListResponse,
    summary="List registered LLM providers, capabilities, and active selection",
)
async def list_llm_providers(
    llm_router: LLMRouter = Depends(get_llm_router),
) -> ProvidersListResponse:
    return llm_router.list_providers()


@llm_router_api.get(
    "/health",
    response_model=LLMHealthOverviewResponse,
    summary="Get real-time LLM provider availability, latency, and failure metrics",
)
async def get_llm_health(
    refresh: bool = Query(default=False, description="Trigger live probes before returning."),
    llm_router: LLMRouter = Depends(get_llm_router),
) -> LLMHealthOverviewResponse:
    return await llm_router.get_health(refresh=refresh)


@llm_router_api.get(
    "/models",
    response_model=list[ModelCatalogEntry],
    summary="List supported models, capabilities, tasks, and pricing across providers",
)
async def list_llm_models(
    llm_router: LLMRouter = Depends(get_llm_router),
) -> list[ModelCatalogEntry]:
    return llm_router.list_models()


@llm_router_api.get(
    "/statistics",
    response_model=LLMStatisticsResponse,
    summary="Get per-provider tokens, latency, retries, fallbacks, and estimated cost",
)
async def get_llm_statistics(
    llm_router: LLMRouter = Depends(get_llm_router),
) -> LLMStatisticsResponse:
    return llm_router.get_statistics()


@llm_router_api.post(
    "/provider",
    response_model=SetProviderResponse,
    summary="Change the active default LLM provider and optional model override",
)
async def set_active_llm_provider(
    payload: SetProviderRequest,
    llm_router: LLMRouter = Depends(get_llm_router),
) -> SetProviderResponse:
    provider_name, resolved_model = llm_router.set_active_provider(
        payload.provider,
        model=payload.model,
    )
    info = llm_router.list_providers()
    return SetProviderResponse(
        active_provider=provider_name,
        model=resolved_model,
        fallback_enabled=info.fallback_enabled,
        auto_provider_selection=info.auto_provider_selection,
        message=f"Active provider switched to '{provider_name}' ({resolved_model}).",
    )
