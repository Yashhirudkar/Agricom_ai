"""Structured logging configuration using structlog + stdlib integration."""

from __future__ import annotations

import logging
import sys
from typing import Any

import structlog

from app.config.settings import AppEnvironment, Settings


def configure_logging(settings: Settings) -> None:
    """Configure structlog and bridge stdlib/Uvicorn/SQLAlchemy loggers."""
    log_level = getattr(logging, settings.log_level.upper(), logging.INFO)
    use_json = settings.log_format == "json" or (
        settings.app_env == AppEnvironment.PRODUCTION and settings.log_format != "console"
    )

    shared_processors: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.UnicodeDecoder(),
    ]

    if use_json:
        shared_processors.append(structlog.processors.format_exc_info)
        renderer: structlog.types.Processor = structlog.processors.JSONRenderer()
    else:
        renderer = structlog.dev.ConsoleRenderer(colors=sys.stdout.isatty())

    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared_processors,
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            renderer,
        ],
    )

    root_handler = logging.StreamHandler(sys.stdout)
    root_handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(root_handler)
    root_logger.setLevel(log_level)

    # Silence duplicate Uvicorn access logs when RequestLoggingMiddleware emits structured logs.
    uvicorn_access = logging.getLogger("uvicorn.access")
    uvicorn_access.handlers.clear()
    uvicorn_access.propagate = False
    uvicorn_access.setLevel(logging.WARNING)

    for logger_name in ("uvicorn", "uvicorn.error", "httpx", "sqlalchemy.engine"):
        target = logging.getLogger(logger_name)
        target.handlers.clear()
        target.propagate = True


def get_logger(name: str = "agricom.ai") -> structlog.stdlib.BoundLogger:
    """Retrieve a bound structlog logger."""
    return structlog.get_logger(name)


def log_ai_event(
    *,
    event_name: str,
    category: str,
    status: str = "recorded",
    duration_ms: float | None = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Emit structured AI telemetry events ready for Phase 2+ Gemini & tool auditing."""
    logger = get_logger("agricom.ai.telemetry")
    payload: dict[str, Any] = {
        "ai_category": category,
        "ai_status": status,
    }
    if duration_ms is not None:
        payload["duration_ms"] = round(duration_ms, 2)
    if metadata:
        payload["metadata"] = metadata
    logger.info(event_name, **payload)
