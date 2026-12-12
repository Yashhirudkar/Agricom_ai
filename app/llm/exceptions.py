"""Normalized LLM provider exception taxonomy (sanitized for router fallback & retry)."""

from __future__ import annotations

from typing import Any


class LLMProviderError(Exception):
    """Base internal exception raised by individual LLM provider implementations."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        error_code: str = "PROVIDER_ERROR",
        status_code: int | None = None,
        retryable: bool = False,
        fallback_eligible: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.provider = provider
        self.error_code = error_code
        self.status_code = status_code
        self.retryable = retryable
        self.fallback_eligible = fallback_eligible
        self.metadata = metadata or {}


class ProviderRateLimitError(LLMProviderError):
    """HTTP 429 rate-limit response from an upstream LLM provider."""

    def __init__(self, message: str, *, provider: str, status_code: int = 429) -> None:
        super().__init__(
            message,
            provider=provider,
            error_code="PROVIDER_RATE_LIMITED",
            status_code=status_code,
            retryable=True,
            fallback_eligible=True,
        )


class ProviderQuotaError(LLMProviderError):
    """Billing, credit exhaustion, or hard quota block (HTTP 402 or quota 429)."""

    def __init__(self, message: str, *, provider: str, status_code: int = 402) -> None:
        super().__init__(
            message,
            provider=provider,
            error_code="PROVIDER_QUOTA_EXCEEDED",
            status_code=status_code,
            retryable=False,
            fallback_eligible=True,
        )


class ProviderServerError(LLMProviderError):
    """Upstream 5xx outage (HTTP 500, 502, 503, 504)."""

    def __init__(self, message: str, *, provider: str, status_code: int = 503) -> None:
        super().__init__(
            message,
            provider=provider,
            error_code="PROVIDER_SERVER_ERROR",
            status_code=status_code,
            retryable=True,
            fallback_eligible=True,
        )


class ProviderTimeoutError(LLMProviderError):
    """Upstream request or stream timed out."""

    def __init__(self, message: str, *, provider: str) -> None:
        super().__init__(
            message,
            provider=provider,
            error_code="PROVIDER_TIMEOUT",
            status_code=504,
            retryable=True,
            fallback_eligible=True,
        )


class ProviderNetworkError(LLMProviderError):
    """DNS, TCP connect, TLS, or socket transport failure."""

    def __init__(self, message: str, *, provider: str) -> None:
        super().__init__(
            message,
            provider=provider,
            error_code="PROVIDER_NETWORK_ERROR",
            status_code=502,
            retryable=True,
            fallback_eligible=True,
        )


class ProviderAuthError(LLMProviderError):
    """Missing, invalid, or unauthorized provider API key (HTTP 401/403)."""

    def __init__(self, message: str, *, provider: str, status_code: int = 401) -> None:
        super().__init__(
            message,
            provider=provider,
            error_code="PROVIDER_AUTH_FAILED",
            status_code=status_code,
            retryable=False,
            fallback_eligible=True,
        )


class ProviderBadRequestError(LLMProviderError):
    """Malformed prompt or unsupported parameter rejected with HTTP 400/422."""

    def __init__(self, message: str, *, provider: str, status_code: int = 400) -> None:
        super().__init__(
            message,
            provider=provider,
            error_code="PROVIDER_BAD_REQUEST",
            status_code=status_code,
            retryable=False,
            fallback_eligible=True,
        )


def map_http_status_error(
    *,
    provider: str,
    status_code: int,
    detail: str,
) -> LLMProviderError:
    """Translate HTTP status codes and quota phrases into normalized LLMProviderError."""
    lower = detail.lower()
    if status_code in (401, 403):
        return ProviderAuthError(detail, provider=provider, status_code=status_code)
    if (
        status_code == 402
        or "insufficient_quota" in lower
        or ("quota" in lower and status_code == 429)
    ):
        return ProviderQuotaError(detail, provider=provider, status_code=status_code)
    if status_code == 429:
        return ProviderRateLimitError(detail, provider=provider, status_code=status_code)
    if status_code in (500, 502, 503, 504):
        return ProviderServerError(detail, provider=provider, status_code=status_code)
    if status_code in (400, 404, 422):
        return ProviderBadRequestError(detail, provider=provider, status_code=status_code)
    return LLMProviderError(
        detail,
        provider=provider,
        status_code=status_code,
        retryable=status_code >= 500,
        fallback_eligible=True,
    )
