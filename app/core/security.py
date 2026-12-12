"""API Key verification, Internal Service trust (NestJS <-> Python), and CORS utilities."""

from __future__ import annotations

import hashlib
import hmac
import time

from fastapi import Depends, Header, Request, Security
from fastapi.security import APIKeyHeader

from app.config.settings import Settings, get_settings
from app.core.exceptions import AuthenticationError, AuthorizationError
from app.models.schemas.common import InternalServiceCaller

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def compute_internal_signature(
    *,
    secret: str,
    timestamp: str,
    method: str,
    path: str,
    service_id: str,
) -> str:
    """Compute canonical HMAC-SHA256 signature for service-to-service calls."""
    payload = f"{timestamp}.{method.upper()}.{path}.{service_id}".encode()
    return hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()


def build_internal_service_headers(
    settings: Settings,
    *,
    method: str,
    path: str,
    request_id: str | None = None,
    correlation_id: str | None = None,
    company_id: int | None = None,
    user_id: int | None = None,
    user_role: str | None = None,
    bearer_token: str | None = None,
    ai_tool: str | None = None,
) -> dict[str, str]:
    """Construct authenticated headers for outbound AI Service -> NestJS requests."""
    timestamp = str(int(time.time()))
    secret = settings.internal_service_secret.get_secret_value()
    signature = compute_internal_signature(
        secret=secret,
        timestamp=timestamp,
        method=method,
        path=path,
        service_id="agricom-ai-service",
    )
    headers: dict[str, str] = {
        "X-Internal-Service-ID": "agricom-ai-service",
        "X-Internal-Timestamp": timestamp,
        "X-Internal-Signature": signature,
    }
    if not settings.internal_auth_require_hmac:
        headers["X-Internal-Service-Secret"] = secret
    effective_correlation = correlation_id or request_id
    if request_id:
        headers["X-Request-ID"] = request_id
    if effective_correlation:
        headers["X-Correlation-ID"] = effective_correlation
    if company_id is not None:
        headers["X-Company-ID"] = str(company_id)
    if user_id is not None:
        headers["X-User-ID"] = str(user_id)
    if user_role:
        headers["X-User-Role"] = user_role
    if ai_tool:
        headers["X-AI-Tool"] = ai_tool

    # Production users still authenticate with their caller JWT exclusively.
    # Only attach INTERNAL_AI_SERVICE_KEY when no caller JWT is overriding identity.
    raw_tok = bearer_token.strip() if bearer_token and bearer_token.strip() else ""
    if raw_tok.lower().startswith("bearer "):
        raw_tok = raw_tok[7:].strip()

    if raw_tok:
        headers["Authorization"] = f"Bearer {raw_tok}"
    else:
        ai_key = (
            settings.internal_ai_service_key.get_secret_value().strip()
            if settings.internal_ai_service_key is not None
            else ""
        )
        if ai_key:
            headers["X-Internal-AI-Key"] = ai_key
    return headers


def _resolve_request_settings(request: Request, default_settings: Settings) -> Settings:
    return getattr(request.app.state, "settings", None) or default_settings


async def require_api_key(
    request: Request,
    api_key: str | None = Security(_api_key_header),
    settings: Settings = Depends(get_settings),
) -> str:
    """Verify caller X-API-Key against configured constant-time key allowlist."""
    active_settings = _resolve_request_settings(request, settings)
    if not api_key:
        raise AuthenticationError(
            "Missing X-API-Key header.",
            error_code="MISSING_API_KEY",
        )
    for valid_key in active_settings.api_keys:
        if hmac.compare_digest(api_key, valid_key):
            return api_key
    raise AuthorizationError(
        "Invalid API key.",
        error_code="INVALID_API_KEY",
    )


async def require_internal_service(
    request: Request,
    settings: Settings = Depends(get_settings),
    x_internal_service_id: str | None = Header(default=None, alias="X-Internal-Service-ID"),
    x_internal_service_secret: str | None = Header(
        default=None, alias="X-Internal-Service-Secret"
    ),
    x_internal_signature: str | None = Header(default=None, alias="X-Internal-Signature"),
    x_internal_timestamp: str | None = Header(default=None, alias="X-Internal-Timestamp"),
    x_company_id: str | None = Header(default=None, alias="X-Company-ID"),
    x_user_id: str | None = Header(default=None, alias="X-User-ID"),
    x_user_role: str | None = Header(default=None, alias="X-User-Role"),
) -> InternalServiceCaller:
    """Authenticate internal NestJS -> Python requests using service ID + HMAC or shared secret."""
    active_settings = _resolve_request_settings(request, settings)
    if not x_internal_service_id:
        raise AuthenticationError(
            "Missing X-Internal-Service-ID header.",
            error_code="MISSING_INTERNAL_SERVICE_ID",
        )
    if not hmac.compare_digest(x_internal_service_id, active_settings.internal_service_id):
        raise AuthorizationError(
            "Unrecognized internal service caller.",
            error_code="INVALID_INTERNAL_SERVICE_ID",
        )

    expected_secret = active_settings.internal_service_secret.get_secret_value()
    auth_mode: str

    if x_internal_signature is not None or active_settings.internal_auth_require_hmac:
        if not x_internal_signature or not x_internal_timestamp:
            raise AuthenticationError(
                "Missing internal HMAC signature or timestamp headers.",
                error_code="MISSING_INTERNAL_HMAC",
            )
        try:
            ts_int = int(x_internal_timestamp)
        except ValueError as exc:
            raise AuthenticationError(
                "Invalid X-Internal-Timestamp format.",
                error_code="INVALID_INTERNAL_TIMESTAMP",
            ) from exc

        if abs(int(time.time()) - ts_int) > active_settings.internal_hmac_tolerance_seconds:
            raise AuthenticationError(
                "Expired internal request timestamp.",
                error_code="EXPIRED_INTERNAL_TIMESTAMP",
            )

        expected_sig = compute_internal_signature(
            secret=expected_secret,
            timestamp=x_internal_timestamp,
            method=request.method,
            path=request.url.path,
            service_id=x_internal_service_id,
        )
        if not hmac.compare_digest(x_internal_signature, expected_sig):
            raise AuthorizationError(
                "Invalid internal HMAC signature.",
                error_code="INVALID_INTERNAL_SIGNATURE",
            )
        auth_mode = "hmac-sha256"
    elif x_internal_service_secret:
        if not hmac.compare_digest(x_internal_service_secret, expected_secret):
            raise AuthorizationError(
                "Invalid internal service secret.",
                error_code="INVALID_INTERNAL_SECRET",
            )
        auth_mode = "shared-secret"
    else:
        raise AuthenticationError(
            "Missing internal service authentication credentials.",
            error_code="MISSING_INTERNAL_CREDENTIALS",
        )

    parsed_company = int(x_company_id) if x_company_id and x_company_id.isdigit() else None
    parsed_user = int(x_user_id) if x_user_id and x_user_id.isdigit() else None

    return InternalServiceCaller(
        service_id=x_internal_service_id,
        auth_mode=auth_mode,
        company_id=parsed_company,
        user_id=parsed_user,
        user_role=x_user_role,
    )
