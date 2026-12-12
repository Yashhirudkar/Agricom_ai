"""Secure async REST bridge from Python AI Service to the NestJS ERP backend."""

from __future__ import annotations

import time
import uuid
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import httpx
import structlog

from app.config.settings import Settings
from app.core.exceptions import (
    AuthenticationError,
    AuthorizationError,
    ExternalServiceError,
    NotFoundError,
    RateLimitExceededError,
    ValidationAppError,
)
from app.core.logging import get_logger
from app.core.security import build_internal_service_headers
from app.models.schemas.common import DependencyCheckResult
from app.utils.retry import retry_async

if TYPE_CHECKING:
    from app.services.dev_erp_auth import DevErpAuthManager

logger = get_logger("agricom.ai.nestjs_client")


class NestJsClient:
    """Async httpx wrapper forwarding frontend JWTs or cached dev-mode ERP JWTs."""

    def __init__(
        self,
        settings: Settings,
        *,
        dev_auth: DevErpAuthManager | None = None,
    ) -> None:
        self._settings = settings
        self._dev_auth = dev_auth
        self._client: httpx.AsyncClient | None = None

    def _ensure_client(self) -> httpx.AsyncClient:
        if self._client is None:
            timeout = httpx.Timeout(
                timeout=self._settings.http_timeout_seconds,
                connect=self._settings.http_connect_timeout_seconds,
            )
            self._client = httpx.AsyncClient(
                base_url=self._settings.nestjs_base_url.rstrip("/"),
                timeout=timeout,
                headers={"Accept": "application/json", "Content-Type": "application/json"},
            )
        return self._client

    def _resolve_correlation_id(
        self, request_id: str | None, correlation_id: str | None
    ) -> tuple[str, str]:
        ctx_vars = structlog.contextvars.get_contextvars()
        ctx_req = ctx_vars.get("request_id")
        eff_req = request_id or (str(ctx_req) if ctx_req else str(uuid.uuid4()))
        eff_corr = correlation_id or eff_req
        return eff_req, eff_corr

    def _map_http_error(self, response: httpx.Response, path: str) -> Exception:
        detail = response.text[:300] if response.text else response.reason_phrase
        code = response.status_code
        if code == 401:
            return AuthenticationError(
                f"NestJS rejected service/user authentication on {path} (HTTP 401: {detail}).",
                error_code="NESTJS_UNAUTHORIZED",
            )
        if code == 403:
            return AuthorizationError(
                f"NestJS denied access on {path} (HTTP 403: {detail}).",
                error_code="NESTJS_FORBIDDEN",
            )
        if code == 404:
            return NotFoundError(
                f"NestJS resource not found at {path}.",
                error_code="NESTJS_NOT_FOUND",
            )
        if code in (400, 422):
            return ValidationAppError(
                f"NestJS rejected payload on {path}: {detail}",
                error_code="NESTJS_VALIDATION_ERROR",
            )
        if code == 429:
            return RateLimitExceededError(
                f"NestJS rate limit reached on {path}.",
                error_code="NESTJS_RATE_LIMITED",
            )
        return ExternalServiceError(
            f"NestJS ERP returned HTTP {code} on {path}.",
            error_code="NESTJS_CLIENT_ERROR",
        )

    async def request(
        self,
        method: str,
        path: str,
        *,
        json: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        request_id: str | None = None,
        correlation_id: str | None = None,
        company_id: int | None = None,
        user_id: int | None = None,
        user_role: str | None = None,
        bearer_token: str | None = None,
        ai_tool: str | None = None,
        timeout_seconds: float | None = None,
    ) -> Any:
        """Execute an authenticated, retry-protected request to NestJS."""
        client = self._ensure_client()
        started_at = time.perf_counter()
        normalized_path = path if path.startswith("/") else f"/{path}"
        eff_request_id, eff_correlation_id = self._resolve_correlation_id(
            request_id, correlation_id
        )

        # Priority order:
        # 1. Production user JWT forwarded from frontend (RBAC enforced per user).
        # 2. Trusted INTERNAL_AI_SERVICE_KEY (virtual Super Admin, no email/password login).
        # 3. Legacy dev_erp_auth fallback only if neither JWT nor internal AI key is present.
        effective_token = bearer_token.strip() if bearer_token and bearer_token.strip() else None
        effective_company_id = company_id
        effective_user_id = user_id
        effective_user_role = user_role
        used_dev_auth = False
        internal_ai_key_val = (
            self._settings.internal_ai_service_key.get_secret_value().strip()
            if self._settings.internal_ai_service_key is not None
            else ""
        )
        has_internal_ai_key = bool(effective_token is None and internal_ai_key_val)

        if (
            effective_token is None
            and not has_internal_ai_key
            and self._dev_auth is not None
            and self._dev_auth.is_enabled
        ):
            dev_session = await self._dev_auth.get_valid_session()
            if dev_session is not None:
                used_dev_auth = True
                effective_token = dev_session.access_token
                if effective_company_id is None:
                    effective_company_id = dev_session.company_id
                if effective_user_id is None:
                    effective_user_id = dev_session.user_id
                if not effective_user_role:
                    effective_user_role = dev_session.user_role

        auth_source = (
            "caller_jwt"
            if effective_token and not used_dev_auth
            else (
                "internal_ai_key"
                if has_internal_ai_key
                else ("dev_auto" if used_dev_auth else "none")
            )
        )
        effective_tool = ai_tool or f"{method.upper()}:{normalized_path}"

        req_timeout = (
            httpx.Timeout(
                timeout=timeout_seconds,
                connect=min(timeout_seconds, self._settings.http_connect_timeout_seconds),
            )
            if timeout_seconds is not None
            else None
        )

        attempt_counter = 0

        async def _send_with_session(
            tok: str | None,
            cid: int | None,
            uid: int | None,
            role: str | None,
        ) -> httpx.Response:
            nonlocal attempt_counter
            attempt_counter += 1
            headers = build_internal_service_headers(
                self._settings,
                method=method,
                path=normalized_path,
                request_id=eff_request_id,
                correlation_id=eff_correlation_id,
                company_id=cid,
                user_id=uid,
                user_role=role,
                bearer_token=tok,
                ai_tool=effective_tool,
            )
            auth_hdr = headers.get("Authorization", "")
            full_url = f"{self._settings.nestjs_base_url.rstrip('/')}{normalized_path}"
            eff_timeout = (
                timeout_seconds
                if timeout_seconds is not None
                else self._settings.http_timeout_seconds
            )
            logger.info(
                "nestjs_outbound_request",
                url=full_url,
                method=method.upper(),
                has_authorization=bool(auth_hdr.startswith("Bearer ")),
                has_internal_ai_key="X-Internal-AI-Key" in headers,
                auth_source=auth_source,
                tool=effective_tool,
                x_company_id=headers.get("X-Company-ID"),
                x_user_id=headers.get("X-User-ID"),
                x_user_role=headers.get("X-User-Role"),
                x_internal_service_id=headers.get("X-Internal-Service-ID"),
                has_signature="X-Internal-Signature" in headers,
                x_timestamp=headers.get("X-Internal-Timestamp"),
                x_correlation_id=headers.get("X-Correlation-ID"),
                timeout_seconds=eff_timeout,
                retry_count=attempt_counter - 1,
            )
            kwargs: dict[str, Any] = {
                "method": method.upper(),
                "url": normalized_path,
                "json": json,
                "params": params,
                "headers": headers,
            }
            if req_timeout is not None:
                kwargs["timeout"] = req_timeout

            response = await client.request(**kwargs)
            logger.debug(
                "nestjs_outbound_response",
                method=method.upper(),
                path=normalized_path,
                status_code=response.status_code,
            )
            if response.status_code >= 500:
                raise ExternalServiceError(
                    f"NestJS upstream returned HTTP {response.status_code}.",
                    error_code="NESTJS_UPSTREAM_5XX",
                )
            return response

        try:
            response = await retry_async(
                lambda: _send_with_session(
                    effective_token,
                    effective_company_id,
                    effective_user_id,
                    effective_user_role,
                ),
                max_attempts=self._settings.retry_max_attempts,
                initial_backoff_seconds=self._settings.retry_initial_backoff_seconds,
                max_backoff_seconds=self._settings.retry_max_backoff_seconds,
                jitter_seconds=self._settings.retry_jitter_seconds,
                retry_on=(httpx.TransportError, ExternalServiceError),
                operation_name=f"nestjs:{method.upper()}:{normalized_path}",
            )
            if response.status_code == 401 and used_dev_auth and self._dev_auth is not None:
                refreshed = await self._dev_auth.refresh_after_unauthorized()
                if refreshed is not None:
                    response = await _send_with_session(
                        refreshed.access_token,
                        company_id if company_id is not None else refreshed.company_id,
                        user_id if user_id is not None else refreshed.user_id,
                        user_role or refreshed.user_role,
                    )
        except httpx.TimeoutException as exc:
            logger.error(
                "nestjs_request_timeout",
                path=normalized_path,
                correlation_id=eff_correlation_id,
                error=str(exc),
            )
            raise ExternalServiceError(
                f"NestJS request timed out on {normalized_path}: {exc}",
                error_code="NESTJS_TIMEOUT",
            ) from exc
        except httpx.HTTPError as exc:
            logger.error(
                "nestjs_request_failed",
                path=normalized_path,
                correlation_id=eff_correlation_id,
                error=str(exc),
            )
            raise ExternalServiceError(
                f"Failed to communicate with NestJS ERP: {exc}",
                error_code="NESTJS_UNREACHABLE",
            ) from exc

        if response.status_code >= 400:
            elapsed_ms = round((time.perf_counter() - started_at) * 1000, 2)
            logger.warning(
                "nestjs_ai_audit",
                timestamp=datetime.now(UTC).isoformat(),
                endpoint=f"{method.upper()} {normalized_path}",
                tool=effective_tool,
                execution_time_ms=elapsed_ms,
                records_returned=0,
                status_code=response.status_code,
                auth_source=auth_source,
                AI=True,
            )
            logger.warning(
                "nestjs_http_rejected",
                method=method.upper(),
                path=normalized_path,
                status_code=response.status_code,
                has_authorization=bool(effective_token),
                has_internal_ai_key=has_internal_ai_key,
                x_company_id=effective_company_id,
                x_user_id=effective_user_id,
                detail=response.text[:200] if response.text else None,
            )
            raise self._map_http_error(response, normalized_path)
        payload = response.json() if response.content else None
        elapsed_ms = round((time.perf_counter() - started_at) * 1000, 2)
        records_returned = self._count_records(payload)
        logger.info(
            "nestjs_ai_audit",
            timestamp=datetime.now(UTC).isoformat(),
            endpoint=f"{method.upper()} {normalized_path}",
            tool=effective_tool,
            execution_time_ms=elapsed_ms,
            records_returned=records_returned,
            status_code=response.status_code,
            auth_source=auth_source,
            AI=True,
        )
        return payload

    @staticmethod
    def _count_records(payload: Any) -> int:
        if isinstance(payload, list):
            return len(payload)
        if isinstance(payload, dict):
            for key in ("data", "items", "rows", "records", "shipments", "contracts"):
                val = payload.get(key)
                if isinstance(val, list):
                    return len(val)
            return 1
        return 0 if payload is None else 1

    async def get(self, path: str, *, params: dict[str, Any] | None = None, **kwargs: Any) -> Any:
        return await self.request("GET", path, params=params, **kwargs)

    async def post(
        self, path: str, *, json: dict[str, Any] | None = None, **kwargs: Any
    ) -> Any:
        return await self.request("POST", path, json=json, **kwargs)

    async def put(
        self, path: str, *, json: dict[str, Any] | None = None, **kwargs: Any
    ) -> Any:
        return await self.request("PUT", path, json=json, **kwargs)

    async def patch(
        self, path: str, *, json: dict[str, Any] | None = None, **kwargs: Any
    ) -> Any:
        return await self.request("PATCH", path, json=json, **kwargs)

    async def delete(
        self, path: str, *, params: dict[str, Any] | None = None, **kwargs: Any
    ) -> Any:
        return await self.request("DELETE", path, params=params, **kwargs)

    async def ping(self) -> DependencyCheckResult:
        """Check NestJS connectivity, internal service header acceptance, and latency."""
        started = time.perf_counter()
        target_path = self._settings.nestjs_health_path or "/"
        normalized_path = target_path if target_path.startswith("/") else f"/{target_path}"
        eff_req, eff_corr = self._resolve_correlation_id(None, None)

        try:
            client = self._ensure_client()
            headers = build_internal_service_headers(
                self._settings,
                method="GET",
                path=normalized_path,
                request_id=eff_req,
                correlation_id=eff_corr,
            )
            resp = await client.get(
                normalized_path,
                headers=headers,
                timeout=self._settings.http_connect_timeout_seconds,
            )
            latency = round((time.perf_counter() - started) * 1000, 2)
            auth_ok = resp.status_code not in (401, 403)
            status = "up" if (resp.status_code < 500 and auth_ok) else "degraded"
            return DependencyCheckResult(
                status=status,
                latency_ms=latency,
                detail=(
                    f"NestJS responded with HTTP {resp.status_code}."
                    if auth_ok
                    else f"NestJS rejected internal auth with HTTP {resp.status_code}."
                ),
                metadata={
                    "base_url": self._settings.nestjs_base_url,
                    "health_path": normalized_path,
                    "http_status": resp.status_code,
                    "auth_ok": auth_ok,
                    "correlation_id": eff_corr,
                },
            )
        except Exception as exc:
            latency = round((time.perf_counter() - started) * 1000, 2)
            return DependencyCheckResult(
                status="down",
                latency_ms=latency,
                detail=f"{type(exc).__name__}: {exc}",
                metadata={"base_url": self._settings.nestjs_base_url},
            )

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
