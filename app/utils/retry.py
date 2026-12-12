"""Configurable async retry and exponential backoff utility."""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable

from app.core.logging import get_logger

logger = get_logger("agricom.ai.retry")


async def retry_async[T](
    operation: Callable[[], Awaitable[T]],
    *,
    max_attempts: int = 3,
    initial_backoff_seconds: float = 0.5,
    max_backoff_seconds: float = 8.0,
    jitter_seconds: float = 0.25,
    retry_on: tuple[type[BaseException], ...] = (Exception,),
    operation_name: str = "external_call",
) -> T:
    """Execute an async callable with exponential backoff and random jitter."""
    attempt = 0
    while True:
        attempt += 1
        try:
            return await operation()
        except retry_on as exc:
            if attempt >= max_attempts:
                logger.error(
                    "retry_exhausted",
                    operation=operation_name,
                    attempts=attempt,
                    error=str(exc),
                )
                raise
            delay = min(
                initial_backoff_seconds * (2 ** (attempt - 1)),
                max_backoff_seconds,
            )
            jitter = random.uniform(0.0, jitter_seconds) if jitter_seconds > 0 else 0.0
            sleep_for = delay + jitter
            logger.warning(
                "retry_scheduled",
                operation=operation_name,
                attempt=attempt,
                max_attempts=max_attempts,
                sleep_seconds=round(sleep_for, 3),
                error=str(exc),
            )
            await asyncio.sleep(sleep_for)
