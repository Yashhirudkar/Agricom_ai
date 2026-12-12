"""Application startup and graceful shutdown lifecycle manager."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.config.settings import AppEnvironment, get_settings
from app.core.container import ServiceContainer
from app.core.logging import configure_logging, get_logger


@asynccontextmanager
async def app_lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize container, logging, and pools on startup; dispose cleanly on exit."""
    settings = getattr(app.state, "settings", None) or get_settings()
    configure_logging(settings)
    logger = get_logger("agricom.ai.lifespan")

    container = ServiceContainer.build(settings)
    app.state.container = container
    if (
        settings.internal_ai_service_key
        and settings.internal_ai_service_key.get_secret_value().strip()
    ):
        logger.info("internal_ai_auth_ready", auth_mode="internal_ai_service_key", AI=True)
    else:
        await container.dev_erp_auth.authenticate_on_startup()
    await container.provider_health_monitor.start()
    if settings.app_env != AppEnvironment.TEST:
        db_diag = await container.database.startup_validate_and_bootstrap()
        try:
            await asyncio.wait_for(container.metadata_registry.ensure_loaded(), timeout=3.0)
        except Exception as exc:
            logger.warning("startup_metadata_load_deferred", error=str(exc))
        if db_diag.get("ai_tables_count", 0) > 0 or db_diag.get("pgvector_installed"):
            await container.index_queue_worker.start_background_worker()
        else:
            logger.info(
                "knowledge_background_worker_deferred",
                reason="ai_schema_or_pgvector_not_ready",
            )

    logger.info("service_starting", **settings.safe_summary())
    try:
        yield
    finally:
        logger.info("service_stopping", service=settings.app_name)
        await container.shutdown()
        logger.info("service_stopped", service=settings.app_name)
