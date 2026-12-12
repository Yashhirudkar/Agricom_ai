"""Shared Pydantic v2 API response, security, and health schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class ErrorDetail(BaseModel):
    field: str | None = None
    message: str
    code: str | None = None


class ErrorResponse(BaseModel):
    success: bool = False
    error_code: str
    message: str
    request_id: str | None = None
    timestamp: datetime
    details: list[ErrorDetail] = Field(default_factory=list)


class InternalServiceCaller(BaseModel):
    service_id: str
    auth_mode: Literal["hmac-sha256", "shared-secret"]
    company_id: int | None = None
    user_id: int | None = None
    user_role: str | None = None


class HealthResponse(BaseModel):
    status: Literal["ok"]
    service: str
    environment: str
    timestamp: datetime
    uptime_seconds: float
    gemini: DependencyCheckResult | None = None


class VersionResponse(BaseModel):
    service: str
    version: str
    environment: str
    python_version: str
    fastapi_version: str
    ai_phase: str = "Phase 9A - ERP First Agent"
    config: dict[str, Any]


class DependencyCheckResult(BaseModel):
    status: Literal["up", "down", "degraded", "disabled"]
    latency_ms: float | None = None
    detail: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ReadyResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    service: str
    environment: str
    timestamp: datetime
    checks: dict[str, DependencyCheckResult]


class AuthCheckRequest(BaseModel):
    ping: str = Field(min_length=1, max_length=64, description="Diagnostic payload string")


class AuthCheckResponse(BaseModel):
    authenticated: bool = True
    caller: InternalServiceCaller
    echo: str
    request_id: str | None = None
    timestamp: datetime
