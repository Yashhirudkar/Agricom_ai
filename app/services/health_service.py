"""Health, version, and dependency readiness checks."""

from __future__ import annotations

import sys
import time
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import fastapi

from app.config.settings import Settings
from app.database.session import DatabaseManager
from app.models.schemas.common import (
    DependencyCheckResult,
    HealthResponse,
    ReadyResponse,
    VersionResponse,
)
from app.services.gemini_client import GeminiClient
from app.services.nestjs_client import NestJsClient

if TYPE_CHECKING:
    from app.tools.manager import ToolManager


class HealthService:
    """Provides liveness (/health), metadata (/version), and readiness (/ready) checks."""

    def __init__(
        self,
        *,
        settings: Settings,
        database: DatabaseManager,
        nestjs_client: NestJsClient,
        gemini_client: GeminiClient,
        started_at_monotonic: float,
        tool_manager: ToolManager | None = None,
    ) -> None:
        self._settings = settings
        self._database = database
        self._nestjs_client = nestjs_client
        self._gemini_client = gemini_client
        self._tool_manager = tool_manager
        self._started_at = started_at_monotonic

    async def get_health(self, *, check_gemini: bool = False) -> HealthResponse:
        gemini_status = (
            await self._gemini_client.health_check() if check_gemini else None
        )
        return HealthResponse(
            status="ok",
            service=self._settings.app_name,
            environment=self._settings.app_env.value,
            timestamp=datetime.now(UTC),
            uptime_seconds=round(time.monotonic() - self._started_at, 3),
            gemini=gemini_status,
        )

    def get_version(self) -> VersionResponse:
        return VersionResponse(
            service=self._settings.app_name,
            version=self._settings.app_version,
            environment=self._settings.app_env.value,
            python_version=sys.version.split()[0],
            fastapi_version=fastapi.__version__,
            config=self._settings.safe_summary(),
        )

    async def get_ready(self, *, check_erp: bool = False) -> ReadyResponse:
        db_check = await self._database.check_readiness()
        gemini_check = await self._gemini_client.health_check()
        checks: dict[str, DependencyCheckResult] = {
            "postgresql": db_check,
            "gemini": gemini_check,
        }
        if check_erp:
            checks["nestjs_erp"] = await self._nestjs_client.ping()
            if self._tool_manager is not None:
                reg_health = self._tool_manager.registry.health_status()
                checks["erp_tools"] = DependencyCheckResult(
                    status="up" if reg_health["total_tools"] > 0 else "degraded",
                    detail=f"{reg_health['total_tools']} tools registered.",
                    metadata=reg_health,
                )

        is_ready = db_check.status in {"up", "degraded"} and gemini_check.status != "down"
        return ReadyResponse(
            status="ready" if is_ready else "not_ready",
            service=self._settings.app_name,
            environment=self._settings.app_env.value,
            timestamp=datetime.now(UTC),
            checks=checks,
        )
