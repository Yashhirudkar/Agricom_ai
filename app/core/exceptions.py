"""Typed domain/application exceptions and unified FastAPI exception handlers."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.config.settings import AppEnvironment, Settings
from app.core.logging import get_logger
from app.models.schemas.common import ErrorDetail, ErrorResponse

logger = get_logger("agricom.ai.exceptions")


class AppError(Exception):
    """Base structured exception raised by the Agricom AI Service."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR,
        error_code: str = "INTERNAL_ERROR",
        details: list[ErrorDetail] | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code
        self.details = details or []
        self.headers = headers or {}


class AuthenticationError(AppError):
    def __init__(self, message: str = "Authentication failed.", **kwargs: Any) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_401_UNAUTHORIZED,
            error_code=kwargs.pop("error_code", "AUTHENTICATION_FAILED"),
            **kwargs,
        )


class AuthorizationError(AppError):
    def __init__(self, message: str = "Permission denied.", **kwargs: Any) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_403_FORBIDDEN,
            error_code=kwargs.pop("error_code", "FORBIDDEN"),
            **kwargs,
        )


class NotFoundError(AppError):
    def __init__(self, message: str = "Resource not found.", **kwargs: Any) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_404_NOT_FOUND,
            error_code=kwargs.pop("error_code", "NOT_FOUND"),
            **kwargs,
        )


class ValidationAppError(AppError):
    def __init__(self, message: str = "Request validation failed.", **kwargs: Any) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            error_code=kwargs.pop("error_code", "VALIDATION_ERROR"),
            **kwargs,
        )


class RateLimitExceededError(AppError):
    def __init__(
        self,
        message: str = "Rate limit exceeded.",
        *,
        retry_after_seconds: int = 60,
        **kwargs: Any,
    ) -> None:
        headers = kwargs.pop("headers", {})
        headers["Retry-After"] = str(retry_after_seconds)
        super().__init__(
            message,
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            error_code=kwargs.pop("error_code", "RATE_LIMIT_EXCEEDED"),
            headers=headers,
            **kwargs,
        )


class ExternalServiceError(AppError):
    def __init__(self, message: str = "Upstream service unavailable.", **kwargs: Any) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_502_BAD_GATEWAY,
            error_code=kwargs.pop("error_code", "UPSTREAM_ERROR"),
            **kwargs,
        )


class DatabaseUnavailableError(AppError):
    def __init__(self, message: str = "Database connection unavailable.", **kwargs: Any) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            error_code=kwargs.pop("error_code", "DATABASE_UNAVAILABLE"),
            **kwargs,
        )


class ConfigurationError(AppError):
    def __init__(self, message: str = "Service misconfiguration.", **kwargs: Any) -> None:
        super().__init__(
            message,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code=kwargs.pop("error_code", "CONFIGURATION_ERROR"),
            **kwargs,
        )


def _get_request_id(request: Request) -> str | None:
    return getattr(request.state, "request_id", None) or request.headers.get("X-Request-ID")


def register_exception_handlers(app: FastAPI, settings: Settings) -> None:
    """Attach unified structured exception handlers to the FastAPI application."""

    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        request_id = _get_request_id(request)
        logger.warning(
            "application_error",
            error_code=exc.error_code,
            status_code=exc.status_code,
            message=exc.message,
            path=request.url.path,
            method=request.method,
            request_id=request_id,
        )
        payload = ErrorResponse(
            error_code=exc.error_code,
            message=exc.message,
            request_id=request_id,
            timestamp=datetime.now(UTC),
            details=exc.details,
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=payload.model_dump(mode="json"),
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        request_id = _get_request_id(request)
        details = [
            ErrorDetail(
                field=".".join(str(part) for part in err.get("loc", ())),
                message=str(err.get("msg", "Invalid value")),
                code=str(err.get("type", "validation_error")),
            )
            for err in exc.errors()
        ]
        logger.info(
            "request_validation_failed",
            path=request.url.path,
            method=request.method,
            error_count=len(details),
            request_id=request_id,
        )
        payload = ErrorResponse(
            error_code="VALIDATION_ERROR",
            message="Input validation failed.",
            request_id=request_id,
            timestamp=datetime.now(UTC),
            details=details,
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=payload.model_dump(mode="json"),
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        request_id = _get_request_id(request)
        logger.warning(
            "http_exception",
            status_code=exc.status_code,
            detail=str(exc.detail),
            path=request.url.path,
            method=request.method,
            request_id=request_id,
        )
        payload = ErrorResponse(
            error_code=f"HTTP_{exc.status_code}",
            message=str(exc.detail),
            request_id=request_id,
            timestamp=datetime.now(UTC),
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=payload.model_dump(mode="json"),
            headers=getattr(exc, "headers", None) or {},
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        request_id = _get_request_id(request)
        logger.exception(
            "unhandled_exception",
            exc_info=exc,
            path=request.url.path,
            method=request.method,
            request_id=request_id,
        )
        message = (
            "An unexpected internal error occurred."
            if settings.app_env == AppEnvironment.PRODUCTION
            else f"Unhandled {type(exc).__name__}: {exc}"
        )
        payload = ErrorResponse(
            error_code="INTERNAL_SERVER_ERROR",
            message=message,
            request_id=request_id,
            timestamp=datetime.now(UTC),
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=payload.model_dump(mode="json"),
        )
