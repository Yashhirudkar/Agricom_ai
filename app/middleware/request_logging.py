"""Request/Response/Latency/Exception/AI structured logging middleware."""

from __future__ import annotations

import time
import uuid

import structlog
from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.types import ASGIApp

from app.config.settings import Settings
from app.core.logging import get_logger, log_ai_event

logger = get_logger("agricom.ai.http")


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Logs inbound requests, outbound responses, latency, and AI namespace events."""

    def __init__(self, app: ASGIApp, *, settings: Settings) -> None:
        super().__init__(app)
        self._settings = settings

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = request_id

        client_ip = request.client.host if request.client else "unknown"
        company_id = request.headers.get("X-Company-ID")
        service_id = request.headers.get("X-Internal-Service-ID")
        skip_verbose_log = (
            not self._settings.log_health_checks
            and request.url.path in self._settings.rate_limit_exempt_paths
        )

        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(
            request_id=request_id,
            method=request.method,
            path=request.url.path,
            client_ip=client_ip,
            company_id=company_id,
            caller_service=service_id,
        )

        started = time.perf_counter()
        if not skip_verbose_log:
            logger.info("request_received", query=str(request.url.query) or None)

        try:
            response = await call_next(request)
        except Exception as exc:
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            logger.exception(
                "request_failed",
                duration_ms=duration_ms,
                exception_type=type(exc).__name__,
            )
            structlog.contextvars.clear_contextvars()
            raise

        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time-Ms"] = f"{duration_ms:.2f}"

        if not skip_verbose_log:
            logger.info(
                "request_completed",
                status_code=response.status_code,
                duration_ms=duration_ms,
            )
            if request.url.path.startswith(self._settings.api_v1_prefix):
                log_ai_event(
                    event_name="ai_api_dispatch",
                    category="http_gateway",
                    status="ok" if response.status_code < 400 else "rejected",
                    duration_ms=duration_ms,
                    metadata={
                        "path": request.url.path,
                        "status_code": response.status_code,
                    },
                )

        structlog.contextvars.clear_contextvars()
        return response
