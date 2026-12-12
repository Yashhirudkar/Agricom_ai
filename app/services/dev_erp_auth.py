"""Development-only automatic NestJS ERP JWT authenticator, cache, and proactive refresher.

Strictly active ONLY when `DEV_MODE=true` and `APP_ENV != production`.
In production, incoming caller/frontend JWT headers are always required and forwarded directly.
"""

from __future__ import annotations

import asyncio
import base64
import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import httpx

from app.config.settings import AppEnvironment, Settings
from app.core.logging import get_logger
from app.utils.retry import retry_async

logger = get_logger("agricom.ai.dev_erp_auth")


def decode_jwt_exp(token: str) -> float | None:
    """Extract numeric `exp` claim from a JWT without verifying signature locally."""
    parts = token.strip().split(".")
    if len(parts) < 2:
        return None
    payload_b64 = parts[1]
    padded = payload_b64 + "=" * (-len(payload_b64) % 4)
    try:
        raw = base64.urlsafe_b64decode(padded.encode("ascii"))
        claims = json.loads(raw.decode("utf-8"))
        exp = claims.get("exp")
        if isinstance(exp, (int, float)):
            return float(exp)
    except Exception:
        return None
    return None


@dataclass(slots=True)
class DevErpSession:
    """Cached development ERP user session metadata & JWT."""

    access_token: str
    expires_at_epoch: float
    refresh_token: str | None = None
    company_id: int | None = None
    user_id: int | None = None
    user_role: str | None = None


class _TransientAuthError(Exception):
    """Retryable transport, timeout, or 5xx failure during ERP dev authentication."""


class DevErpAuthManager:
    """Manages cached development ERP JWTs, proactive pre-expiry refresh, and retry backoff."""

    def __init__(
        self,
        settings: Settings,
        *,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._settings = settings
        self._external_client = http_client
        self._client: httpx.AsyncClient | None = http_client
        self._session: DevErpSession | None = None
        self._lock = asyncio.Lock()

    @property
    def is_enabled(self) -> bool:
        if self._settings.app_env == AppEnvironment.PRODUCTION:
            return False
        if not self._settings.dev_mode:
            return False
        email = (self._settings.dev_erp_email or "").strip()
        pwd = (
            self._settings.dev_erp_password.get_secret_value().strip()
            if self._settings.dev_erp_password
            else ""
        )
        return bool(email and pwd)

    @property
    def cached_session(self) -> DevErpSession | None:
        return self._session

    def _get_client(self) -> httpx.AsyncClient:
        if self._external_client is not None:
            return self._external_client
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self._settings.nestjs_base_url.rstrip("/"),
                timeout=httpx.Timeout(
                    self._settings.http_timeout_seconds,
                    connect=self._settings.http_connect_timeout_seconds,
                ),
                headers={"Accept": "application/json"},
            )
        return self._client

    def _is_expiring_soon(self, session: DevErpSession) -> bool:
        buffer_s = max(0, self._settings.dev_erp_token_refresh_buffer_seconds)
        return time.time() >= (session.expires_at_epoch - buffer_s)

    def _parse_session_payload(self, payload: dict[str, Any]) -> DevErpSession | None:
        data = payload.get("data") if isinstance(payload.get("data"), dict) else {}
        token = payload.get("accessToken") or data.get("accessToken")
        if not token or not str(token).strip():
            return None
        token_str = str(token).strip()
        refresh_tok = payload.get("refreshToken") or data.get("refreshToken")

        user_obj = payload.get("user") if isinstance(payload.get("user"), dict) else {}
        workspaces = (
            payload.get("workspaces") if isinstance(payload.get("workspaces"), list) else []
        )

        user_id = user_obj.get("id") if isinstance(user_obj.get("id"), int) else None
        company_id = self._settings.dev_erp_company_id
        if company_id is None and isinstance(user_obj.get("lastCompanyId"), int):
            company_id = user_obj["lastCompanyId"]
        if company_id is None and workspaces:
            ws0 = workspaces[0]
            if isinstance(ws0, dict) and isinstance(ws0.get("id"), int):
                company_id = ws0["id"]

        user_role: str | None = None
        for ws in workspaces:
            if isinstance(ws, dict) and (company_id is None or ws.get("id") == company_id):
                role_obj = ws.get("role")
                if isinstance(role_obj, dict) and role_obj.get("name"):
                    user_role = str(role_obj["name"])
                    break
        if not user_role and user_obj.get("type"):
            user_role = str(user_obj["type"])

        exp = decode_jwt_exp(token_str)
        if exp is None:
            exp = time.time() + 14 * 60.0

        return DevErpSession(
            access_token=token_str,
            expires_at_epoch=exp,
            refresh_token=str(refresh_tok).strip() if refresh_tok else None,
            company_id=company_id,
            user_id=user_id,
            user_role=user_role,
        )

    async def _login_with_retry(self) -> DevErpSession | None:
        email = (self._settings.dev_erp_email or "").strip()
        password = (
            self._settings.dev_erp_password.get_secret_value().strip()
            if self._settings.dev_erp_password
            else ""
        )
        if not email or not password:
            return None

        client = self._get_client()

        login_url = f"{self._settings.nestjs_base_url.rstrip('/')}/auth/login"
        logger.info(
            "dev_erp_startup_login_started",
            login_endpoint=login_url,
            email=email,
        )

        async def _attempt() -> DevErpSession | None:
            try:
                resp = await client.post(
                    "/auth/login",
                    json={"email": email, "password": password},
                )
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                raise _TransientAuthError(f"NestJS login network error: {exc}") from exc

            if resp.status_code >= 500 or resp.status_code == 429:
                logger.warning(
                    "dev_erp_login_transient_error",
                    login_endpoint=login_url,
                    status_code=resp.status_code,
                    response_body=resp.text,
                )
                raise _TransientAuthError(
                    f"NestJS login transient HTTP {resp.status_code}"
                )
            if resp.status_code >= 400:
                logger.error(
                    "dev_erp_login_rejected",
                    login_endpoint=login_url,
                    email=email,
                    status_code=resp.status_code,
                    response_body=resp.text,
                )
                return None

            raw_json = resp.json()
            parsed = self._parse_session_payload(raw_json)
            if parsed is None:
                logger.error(
                    "dev_erp_login_missing_token",
                    login_endpoint=login_url,
                    status_code=resp.status_code,
                    response_body=resp.text,
                )
                return None
            logger.info(
                "dev_erp_login_response_ok",
                login_endpoint=login_url,
                status_code=resp.status_code,
                access_token_received=bool(parsed.access_token),
                refresh_token_received=bool(parsed.refresh_token),
                company_id=parsed.company_id,
                user_id=parsed.user_id,
                user_role=parsed.user_role,
                expires_at=datetime.fromtimestamp(
                    parsed.expires_at_epoch, tz=UTC
                ).isoformat(),
            )
            return parsed

        try:
            session = await retry_async(
                _attempt,
                max_attempts=self._settings.retry_max_attempts,
                initial_backoff_seconds=self._settings.retry_initial_backoff_seconds,
                max_backoff_seconds=self._settings.retry_max_backoff_seconds,
                jitter_seconds=self._settings.retry_jitter_seconds,
                retry_on=(_TransientAuthError,),
                operation_name="dev_erp_auth_login",
            )
            self._session = session
            if session is not None:
                logger.info(
                    "dev_erp_authenticated",
                    user_id=session.user_id,
                    company_id=session.company_id,
                    user_role=session.user_role,
                    expires_at_epoch=int(session.expires_at_epoch),
                )
            return session
        except _TransientAuthError as exc:
            logger.error("dev_erp_login_exhausted_retries", error=str(exc))
            return None

    async def _try_refresh_token(self, current: DevErpSession) -> DevErpSession | None:
        if not current.refresh_token:
            return None
        client = self._get_client()
        try:
            resp = await client.post(
                "/auth/refresh",
                json={"refreshToken": current.refresh_token},
            )
            if resp.status_code >= 400:
                logger.warning(
                    "dev_erp_refresh_rejected_falling_back_to_login",
                    status_code=resp.status_code,
                )
                return None
            refreshed = self._parse_session_payload(resp.json())
            if refreshed is not None:
                # Preserve metadata if refresh response omitted workspaces/user fields
                if refreshed.company_id is None:
                    refreshed.company_id = current.company_id
                if refreshed.user_id is None:
                    refreshed.user_id = current.user_id
                if refreshed.user_role is None:
                    refreshed.user_role = current.user_role
                if not refreshed.refresh_token:
                    refreshed.refresh_token = current.refresh_token
                self._session = refreshed
                logger.info(
                    "dev_erp_token_refreshed",
                    user_id=refreshed.user_id,
                    company_id=refreshed.company_id,
                    expires_at_epoch=int(refreshed.expires_at_epoch),
                )
                return refreshed
        except Exception as exc:
            logger.warning("dev_erp_refresh_error", error=str(exc))
        return None

    async def authenticate_on_startup(self) -> DevErpSession | None:
        """Attempt initial dev ERP authentication at service startup (non-fatal if offline)."""
        if not self._settings.dev_mode or self._settings.app_env == AppEnvironment.PRODUCTION:
            logger.info(
                "dev_erp_startup_disabled",
                dev_mode=self._settings.dev_mode,
                app_env=self._settings.app_env.value,
            )
            return None
        if not self.is_enabled:
            logger.warning(
                "dev_erp_startup_skipped_missing_credentials",
                dev_mode=self._settings.dev_mode,
                has_dev_erp_email=bool((self._settings.dev_erp_email or "").strip()),
                has_dev_erp_password=bool(
                    self._settings.dev_erp_password
                    and self._settings.dev_erp_password.get_secret_value().strip()
                ),
            )
            return None
        async with self._lock:
            return await self._login_with_retry()

    async def get_valid_session(self) -> DevErpSession | None:
        """Return cached JWT or proactively refresh/re-login before expiration."""
        if not self.is_enabled:
            return None
        async with self._lock:
            if self._session is None:
                return await self._login_with_retry()
            if self._is_expiring_soon(self._session):
                refreshed = await self._try_refresh_token(self._session)
                if refreshed is not None:
                    return refreshed
                return await self._login_with_retry()
            return self._session

    async def refresh_after_unauthorized(self) -> DevErpSession | None:
        """Invalidate expired/revoked cached dev JWT and re-authenticate cleanly."""
        if not self.is_enabled:
            return None
        async with self._lock:
            prev = self._session
            self._session = None
            if prev is not None and prev.refresh_token:
                refreshed = await self._try_refresh_token(prev)
                if refreshed is not None:
                    return refreshed
            return await self._login_with_retry()

    async def aclose(self) -> None:
        if (
            self._external_client is None
            and self._client is not None
            and not self._client.is_closed
        ):
            await self._client.aclose()
            self._client = None
