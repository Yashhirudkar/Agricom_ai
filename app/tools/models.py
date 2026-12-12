"""Standardized Pydantic v2 Tool Response, Metadata, and Gateway Health models."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from app.models.schemas.common import DependencyCheckResult
from app.tools.permissions import PermissionLevel


class ToolResultStatus(StrEnum):
    SUCCESS = "success"
    FAILURE = "failure"
    VALIDATION_ERROR = "validation_error"
    AUTHORIZATION_ERROR = "authorization_error"
    TIMEOUT = "timeout"


class ToolError(BaseModel):
    code: str
    message: str
    details: list[dict[str, Any]] = Field(default_factory=list)


class ToolResponse(BaseModel):
    """Canonical response envelope returned by every ERP tool execution."""

    success: bool
    status: ToolResultStatus
    tool_name: str
    correlation_id: str | None = None
    duration_ms: float = Field(default=0.0, ge=0.0)
    data: Any | None = None
    error: ToolError | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def ok(
        cls,
        *,
        tool_name: str,
        data: Any,
        correlation_id: str | None = None,
        duration_ms: float = 0.0,
        metadata: dict[str, Any] | None = None,
    ) -> ToolResponse:
        return cls(
            success=True,
            status=ToolResultStatus.SUCCESS,
            tool_name=tool_name,
            correlation_id=correlation_id,
            duration_ms=duration_ms,
            data=data,
            metadata=metadata or {},
        )

    @classmethod
    def fail(
        cls,
        *,
        tool_name: str,
        code: str,
        message: str,
        status: ToolResultStatus = ToolResultStatus.FAILURE,
        details: list[dict[str, Any]] | None = None,
        correlation_id: str | None = None,
        duration_ms: float = 0.0,
    ) -> ToolResponse:
        return cls(
            success=False,
            status=status,
            tool_name=tool_name,
            correlation_id=correlation_id,
            duration_ms=duration_ms,
            error=ToolError(code=code, message=message, details=details or []),
        )

    @classmethod
    def validation_error(
        cls,
        *,
        tool_name: str,
        message: str,
        details: list[dict[str, Any]] | None = None,
        correlation_id: str | None = None,
        duration_ms: float = 0.0,
    ) -> ToolResponse:
        return cls.fail(
            tool_name=tool_name,
            code="TOOL_VALIDATION_ERROR",
            message=message,
            status=ToolResultStatus.VALIDATION_ERROR,
            details=details,
            correlation_id=correlation_id,
            duration_ms=duration_ms,
        )

    @classmethod
    def authorization_error(
        cls,
        *,
        tool_name: str,
        code: str,
        message: str,
        correlation_id: str | None = None,
        duration_ms: float = 0.0,
    ) -> ToolResponse:
        return cls.fail(
            tool_name=tool_name,
            code=code,
            message=message,
            status=ToolResultStatus.AUTHORIZATION_ERROR,
            correlation_id=correlation_id,
            duration_ms=duration_ms,
        )

    @classmethod
    def timeout_error(
        cls,
        *,
        tool_name: str,
        message: str,
        correlation_id: str | None = None,
        duration_ms: float = 0.0,
    ) -> ToolResponse:
        return cls.fail(
            tool_name=tool_name,
            code="TOOL_TIMEOUT",
            message=message,
            status=ToolResultStatus.TIMEOUT,
            correlation_id=correlation_id,
            duration_ms=duration_ms,
        )


class ToolMetadata(BaseModel):
    name: str
    description: str
    category: str
    permission_level: PermissionLevel
    required_permissions: list[str] = Field(default_factory=list)
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]
    is_mock: bool = True
    requires_approval: bool = False
    source: str = "gateway_tool"
    http_method: str | None = None
    api_path: str | None = None


class ToolExecuteRequest(BaseModel):
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolGatewayHealthResponse(BaseModel):
    status: str
    total_tools: int
    available_tools: list[str]
    nestjs: DependencyCheckResult
