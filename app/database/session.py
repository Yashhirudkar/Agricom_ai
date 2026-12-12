"""Async PostgreSQL connection lifecycle (SQLAlchemy 2 + asyncpg + pgvector probe)."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.config.settings import Settings
from app.core.logging import get_logger
from app.models.schemas.common import DependencyCheckResult

logger = get_logger("agricom.ai.database")


class DatabaseManager:
    """Manages async PostgreSQL connection pooling without mutating existing schemas."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._engine: AsyncEngine | None = None
        self._session_factory: async_sessionmaker[AsyncSession] | None = None

    @property
    def engine(self) -> AsyncEngine:
        if self._engine is None:
            self._engine = create_async_engine(
                self._settings.database_url,
                pool_size=self._settings.database_pool_size,
                max_overflow=self._settings.database_max_overflow,
                pool_timeout=self._settings.database_pool_timeout_seconds,
                pool_pre_ping=True,
                echo=self._settings.database_echo,
                connect_args={
                    "timeout": self._settings.database_connect_timeout_seconds,
                    "server_settings": {
                        "application_name": f"{self._settings.app_name}",
                    },
                },
            )
            self._session_factory = async_sessionmaker(
                bind=self._engine,
                expire_on_commit=False,
                autoflush=False,
                class_=AsyncSession,
            )
        return self._engine

    @property
    def session_factory(self) -> async_sessionmaker[AsyncSession]:
        if self._session_factory is None:
            _ = self.engine
        assert self._session_factory is not None
        return self._session_factory

    async def get_session(self) -> AsyncIterator[AsyncSession]:
        """Yield an AsyncSession for request-scoped DI."""
        async with self.session_factory() as session:
            yield session

    async def check_readiness(self) -> DependencyCheckResult:
        """Execute a read-only PostgreSQL connectivity check (+ optional pgvector probe)."""
        started = time.perf_counter()
        try:
            async with self.engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
                metadata: dict[str, Any] = {
                    "target_schema": self._settings.database_schema,
                    "vector_enabled": self._settings.vector_enabled,
                }
                if self._settings.vector_enabled:
                    ext_result = await conn.execute(
                        text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
                    )
                    ext_version = ext_result.scalar_one_or_none()
                    metadata["pgvector_version"] = ext_version
                    if not ext_version:
                        latency = round((time.perf_counter() - started) * 1000, 2)
                        return DependencyCheckResult(
                            status="degraded",
                            latency_ms=latency,
                            detail="PostgreSQL connected, but pgvector extension is not enabled.",
                            metadata=metadata,
                        )
            latency = round((time.perf_counter() - started) * 1000, 2)
            return DependencyCheckResult(
                status="up",
                latency_ms=latency,
                detail="PostgreSQL connection pool healthy.",
                metadata=metadata,
            )
        except Exception as exc:
            latency = round((time.perf_counter() - started) * 1000, 2)
            logger.warning("database_readiness_failed", error=str(exc), latency_ms=latency)
            return DependencyCheckResult(
                status="down",
                latency_ms=latency,
                detail=f"{type(exc).__name__}: {exc}",
            )

    async def startup_validate_and_bootstrap(self) -> dict[str, Any]:
        """Validate PostgreSQL connection, probe pgvector availability, and report diagnostics."""
        diag: dict[str, Any] = {
            "connected": False,
            "pg_version": None,
            "pgvector_available": False,
            "pgvector_installed": False,
            "pgvector_version": None,
            "pg_trgm_installed": False,
            "ai_schema_exists": False,
            "ai_tables_count": 0,
            "migrations_applied": [],
            "diagnostic": None,
        }
        try:
            async with self.engine.connect() as conn:
                diag["connected"] = True
                diag["pg_version"] = await conn.scalar(text("SELECT version()"))
                avail = await conn.scalar(
                    text(
                        "SELECT default_version FROM pg_available_extensions "
                        "WHERE name = 'vector'"
                    )
                )
                diag["pgvector_available"] = avail is not None
                ext_ver = await conn.scalar(
                    text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
                )
                diag["pgvector_installed"] = ext_ver is not None
                diag["pgvector_version"] = ext_ver
                trgm_ver = await conn.scalar(
                    text("SELECT extversion FROM pg_extension WHERE extname = 'pg_trgm'")
                )
                diag["pg_trgm_installed"] = trgm_ver is not None
                schema_exists = await conn.scalar(
                    text(
                        "SELECT 1 FROM information_schema.schemata WHERE schema_name = :s"
                    ),
                    {"s": self._settings.database_schema},
                )
                diag["ai_schema_exists"] = bool(schema_exists)
                if schema_exists:
                    tbl_cnt = await conn.scalar(
                        text(
                            "SELECT COUNT(*) FROM information_schema.tables "
                            "WHERE table_schema = :s"
                        ),
                        {"s": self._settings.database_schema},
                    )
                    diag["ai_tables_count"] = int(tbl_cnt or 0)

            if diag["pgvector_available"] and self._settings.vector_enabled:
                from app.database.migrations import AiMigrationRunner

                runner = AiMigrationRunner(self.engine, self._settings)
                res = await runner.upgrade()
                diag["pgvector_installed"] = True
                diag["ai_schema_exists"] = True
                diag["migrations_applied"] = res.applied_versions
                diag["diagnostic"] = "PostgreSQL + pgvector healthy and migrations verified."
                logger.info("database_bootstrap_ok", **diag)
            elif not diag["pgvector_available"]:
                diag["diagnostic"] = (
                    "PostgreSQL is reachable, but the pgvector extension binaries "
                    "(vector.dll / vector.control) are not installed on the PostgreSQL server. "
                    "Install pgvector for your PostgreSQL major version to enable vector storage."
                )
                logger.warning("pgvector_extension_unavailable", diagnostic=diag["diagnostic"])
        except Exception as exc:
            diag["diagnostic"] = f"PostgreSQL connection error: {type(exc).__name__}: {exc}"
            logger.warning("database_bootstrap_failed", error=str(exc))
        return diag

    async def dispose(self) -> None:
        """Cleanly close the async engine pool during graceful shutdown."""
        if self._engine is not None:
            await self._engine.dispose()
            self._engine = None
            self._session_factory = None
