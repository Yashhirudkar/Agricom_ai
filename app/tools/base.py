"""Abstract BaseTool contract shared by all ERP gateway tools."""

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, ValidationError

from app.core.exceptions import (
    AppError,
    AuthenticationError,
    AuthorizationError,
    ValidationAppError,
)
from app.core.logging import get_logger, log_ai_event
from app.tools.models import ToolMetadata, ToolResponse
from app.tools.permissions import (
    PermissionLevel,
    ToolExecutionContext,
    authorize_tool_caller,
)

logger = get_logger("agricom.ai.tools")


class BaseTool[InputT: BaseModel, OutputT: BaseModel](ABC):
    """Common base class enforcing schemas, RBAC permissions, timeouts, and envelopes."""

    name: str
    description: str
    category: str = "general"
    input_schema: type[InputT]
    output_schema: type[OutputT]
    permission_level: PermissionLevel = PermissionLevel.READ
    required_permissions: tuple[str, ...] = ()
    is_mock: bool = True
    requires_approval: bool = False

    def __init__(self, *, timeout_seconds: float = 15.0) -> None:
        self.timeout_seconds = timeout_seconds

    def validate_input(self, raw_args: dict[str, Any] | BaseModel) -> InputT:
        if isinstance(raw_args, self.input_schema):
            return raw_args
        payload = raw_args.model_dump() if isinstance(raw_args, BaseModel) else raw_args
        return self.input_schema.model_validate(payload)

    def validate_output(self, raw_output: OutputT | dict[str, Any]) -> OutputT:
        if isinstance(raw_output, self.output_schema):
            return raw_output
        return self.output_schema.model_validate(raw_output)

    def get_metadata(self) -> ToolMetadata:
        return ToolMetadata(
            name=self.name,
            description=self.description,
            category=self.category,
            permission_level=self.permission_level,
            required_permissions=list(self.required_permissions),
            input_schema=self.input_schema.model_json_schema(),
            output_schema=self.output_schema.model_json_schema(),
            is_mock=self.is_mock,
            requires_approval=self.requires_approval,
        )

    @abstractmethod
    async def execute(
        self, input_data: InputT, context: ToolExecutionContext
    ) -> OutputT:
        """Implement domain/gateway call and return typed OutputT."""

    async def run(
        self,
        raw_args: dict[str, Any] | BaseModel | None,
        context: ToolExecutionContext,
    ) -> ToolResponse:
        """Execute full tool pipeline: RBAC -> input validation -> execute -> output validation."""
        started = time.perf_counter()
        correlation_id = context.correlation_id

        try:
            authorize_tool_caller(
                tool_name=self.name,
                required_level=self.permission_level,
                required_permissions=self.required_permissions,
                context=context,
            )
        except (AuthorizationError, AuthenticationError) as exc:
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            logger.warning(
                "tool_authorization_denied",
                tool_name=self.name,
                error_code=exc.error_code,
                correlation_id=correlation_id,
                user_id=context.user_id,
                company_id=context.company_id,
            )
            return ToolResponse.authorization_error(
                tool_name=self.name,
                code=exc.error_code,
                message=exc.message,
                correlation_id=correlation_id,
                duration_ms=duration_ms,
            )

        try:
            validated_input = self.validate_input(raw_args or {})
        except ValidationError as exc:
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            details = [
                {
                    "field": ".".join(str(p) for p in err.get("loc", ())),
                    "message": str(err.get("msg", "Invalid field")),
                    "code": str(err.get("type", "validation_error")),
                }
                for err in exc.errors()
            ]
            return ToolResponse.validation_error(
                tool_name=self.name,
                message=f"Invalid input arguments for tool '{self.name}'.",
                details=details,
                correlation_id=correlation_id,
                duration_ms=duration_ms,
            )

        try:
            raw_result = await asyncio.wait_for(
                self.execute(validated_input, context),
                timeout=self.timeout_seconds,
            )
            validated_output = self.validate_output(raw_result)
        except TimeoutError:
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            logger.error(
                "tool_execution_timeout",
                tool_name=self.name,
                timeout_seconds=self.timeout_seconds,
                correlation_id=correlation_id,
            )
            log_ai_event(
                event_name="erp_tool_executed",
                category="tool_gateway",
                status="timeout",
                duration_ms=duration_ms,
                metadata={"tool_name": self.name, "correlation_id": correlation_id},
            )
            return ToolResponse.timeout_error(
                tool_name=self.name,
                message=f"Tool '{self.name}' timed out after {self.timeout_seconds}s.",
                correlation_id=correlation_id,
                duration_ms=duration_ms,
            )
        except ValidationError as exc:
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            return ToolResponse.fail(
                tool_name=self.name,
                code="TOOL_OUTPUT_SCHEMA_ERROR",
                message=f"Tool '{self.name}' returned invalid output schema: {exc}",
                correlation_id=correlation_id,
                duration_ms=duration_ms,
            )
        except ValidationAppError as exc:
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            return ToolResponse.validation_error(
                tool_name=self.name,
                message=exc.message,
                correlation_id=correlation_id,
                duration_ms=duration_ms,
            )
        except (AuthorizationError, AuthenticationError) as exc:
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            return ToolResponse.authorization_error(
                tool_name=self.name,
                code=exc.error_code,
                message=exc.message,
                correlation_id=correlation_id,
                duration_ms=duration_ms,
            )
        except AppError as exc:
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            status = (
                ToolResponse.timeout_error(
                    tool_name=self.name,
                    message=exc.message,
                    correlation_id=correlation_id,
                    duration_ms=duration_ms,
                )
                if exc.error_code == "NESTJS_TIMEOUT"
                else ToolResponse.fail(
                    tool_name=self.name,
                    code=exc.error_code,
                    message=exc.message,
                    correlation_id=correlation_id,
                    duration_ms=duration_ms,
                )
            )
            return status
        except Exception as exc:
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            logger.exception(
                "tool_execution_unexpected_error",
                tool_name=self.name,
                correlation_id=correlation_id,
            )
            return ToolResponse.fail(
                tool_name=self.name,
                code="TOOL_EXECUTION_FAILED",
                message=f"Tool '{self.name}' execution failed: {exc}",
                correlation_id=correlation_id,
                duration_ms=duration_ms,
            )

        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        logger.info(
            "tool_executed",
            tool_name=self.name,
            category=self.category,
            duration_ms=duration_ms,
            correlation_id=correlation_id,
            company_id=context.company_id,
            user_id=context.user_id,
        )
        log_ai_event(
            event_name="erp_tool_executed",
            category="tool_gateway",
            status="ok",
            duration_ms=duration_ms,
            metadata={
                "tool_name": self.name,
                "permission_level": self.permission_level.value,
                "is_mock": self.is_mock,
                "correlation_id": correlation_id,
            },
        )
        return ToolResponse.ok(
            tool_name=self.name,
            data=validated_output.model_dump(mode="json"),
            correlation_id=correlation_id,
            duration_ms=duration_ms,
            metadata={
                "category": self.category,
                "permission_level": self.permission_level.value,
                "is_mock": self.is_mock,
            },
        )
