"""Configurable sliding-window rate limiting middleware."""

from __future__ import annotations

import asyncio
import math
import time
from collections import defaultdict, deque
from datetime import UTC, datetime

from fastapi import Request, Response, status
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.types import ASGIApp

from app.config.settings import Settings
from app.core.logging import get_logger
from app.models.schemas.common import ErrorResponse

logger = get_logger("agricom.ai.ratelimit")


class InMemoryRateLimiter:
    """Thread/async-safe per-key sliding-window counter (swap for Redis in multi-node scale)."""

    def __init__(self, *, max_requests: int, window_seconds: int) -> None:
        self._max_requests = max_requests
        self._window_seconds = window_seconds
        self._buckets: dict[str, deque[float]] = defaultdict(deque)
        self._lock = asyncio.Lock()

    async def check(self, key: str) -> tuple[bool, int, int]:
        """Return (allowed, remaining, reset_seconds)."""
        now = time.monotonic()
        cutoff = now - self._window_seconds

        async with self._lock:
            bucket = self._buckets[key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self._max_requests:
                oldest = bucket[0]
                reset_in = max(1, math.ceil(self._window_seconds - (now - oldest)))
                return False, 0, reset_in

            bucket.append(now)
            remaining = max(0, self._max_requests - len(bucket))
            return True, remaining, self._window_seconds

    async def reset(self) -> None:
        async with self._lock:
            self._buckets.clear()


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Applies sliding-window rate limits per API key or client IP."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        settings: Settings,
        limiter: InMemoryRateLimiter | None = None,
    ) -> None:
        super().__init__(app)
        self._settings = settings
        self._limiter = limiter or InMemoryRateLimiter(
            max_requests=settings.rate_limit_requests,
            window_seconds=settings.rate_limit_window_seconds,
        )

    def _resolve_key(self, request: Request) -> str:
        api_key = request.headers.get("X-API-Key")
        if api_key:
            return f"apikey:{api_key[:12]}"
        client_host = request.client.host if request.client else "unknown"
        return f"ip:{client_host}"

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        if (
            not self._settings.rate_limit_enabled
            or request.url.path in self._settings.rate_limit_exempt_paths
        ):
            return await call_next(request)

        key = self._resolve_key(request)
        allowed, remaining, reset_seconds = await self._limiter.check(key)

        if not allowed:
            request_id = getattr(request.state, "request_id", None) or request.headers.get(
                "X-Request-ID"
            )
            logger.warning(
                "rate_limit_exceeded",
                key=key,
                path=request.url.path,
                retry_after_seconds=reset_seconds,
                request_id=request_id,
            )
            payload = ErrorResponse(
                error_code="RATE_LIMIT_EXCEEDED",
                message="Rate limit exceeded. Please retry later.",
                request_id=request_id,
                timestamp=datetime.now(UTC),
            )
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                content=payload.model_dump(mode="json"),
                headers={
                    "Retry-After": str(reset_seconds),
                    "X-RateLimit-Limit": str(self._settings.rate_limit_requests),
                    "X-RateLimit-Remaining": "0",
                    "X-RateLimit-Reset": str(reset_seconds),
                },
            )

        response = await call_next(request)
        response.headers["X-RateLimit-Limit"] = str(self._settings.rate_limit_requests)
        response.headers["X-RateLimit-Remaining"] = str(remaining)
        response.headers["X-RateLimit-Reset"] = str(reset_seconds)
        return response
