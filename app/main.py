"""FastAPI application factory for the Agricom Python AI Service."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1.health import health_router
from app.api.v1.router import api_v1_router
from app.config.settings import Settings, get_settings
from app.core.exceptions import register_exception_handlers
from app.core.lifespan import app_lifespan
from app.middleware.rate_limit import InMemoryRateLimiter, RateLimitMiddleware
from app.middleware.request_logging import RequestLoggingMiddleware


def create_app(
    settings_override: Settings | None = None,
    *,
    rate_limiter: InMemoryRateLimiter | None = None,
) -> FastAPI:
    """Create and configure a FastAPI instance with middleware, CORS, Swagger, and routers."""
    settings = settings_override or get_settings()

    docs_url = "/docs" if settings.enable_docs else None
    redoc_url = "/redoc" if settings.enable_docs else None
    openapi_url = "/openapi.json" if settings.enable_docs else None

    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Dedicated Python AI Brain foundation for Agricom ERP. "
            "Communicates with the NestJS ERP monolith via authenticated internal REST APIs."
        ),
        docs_url=docs_url,
        redoc_url=redoc_url,
        openapi_url=openapi_url,
        lifespan=app_lifespan,
    )
    application.state.settings = settings
    if settings_override is not None:
        application.dependency_overrides[get_settings] = lambda: settings

    # Registered innermost-to-outermost (Starlette executes last-registered middleware first):
    # RequestLoggingMiddleware -> CORSMiddleware -> RateLimitMiddleware -> FastAPI routes
    application.add_middleware(
        RateLimitMiddleware,
        settings=settings,
        limiter=rate_limiter,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_allow_origins,
        allow_credentials=True,
        allow_methods=settings.cors_allow_methods,
        allow_headers=settings.cors_allow_headers,
        expose_headers=[
            "X-Request-ID",
            "X-Process-Time-Ms",
            "X-RateLimit-Limit",
            "X-RateLimit-Remaining",
            "X-RateLimit-Reset",
            "Retry-After",
        ],
    )
    application.add_middleware(RequestLoggingMiddleware, settings=settings)

    register_exception_handlers(application, settings)

    # Root operational probes + Versioned API gateway
    application.include_router(health_router)
    application.include_router(api_v1_router, prefix=settings.api_v1_prefix)

    return application


app = create_app()
