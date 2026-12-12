"""ERP Tool Gateway abstractions, registry, manager, permissions, and response models."""

from app.tools.base import BaseTool
from app.tools.intelligent_selector import (
    IntelligentToolSelector,
    PlannedToolCall,
    ToolCandidateScore,
    ToolExecutionRecord,
)
from app.tools.manager import ToolManager
from app.tools.models import (
    ToolError,
    ToolExecuteRequest,
    ToolGatewayHealthResponse,
    ToolMetadata,
    ToolResponse,
    ToolResultStatus,
)
from app.tools.permissions import (
    PermissionLevel,
    ToolExecutionContext,
    authorize_tool_caller,
    resolve_permission_levels_for_role,
)
from app.tools.registry import ToolRegistry

__all__ = [
    "BaseTool",
    "IntelligentToolSelector",
    "PermissionLevel",
    "PlannedToolCall",
    "ToolCandidateScore",
    "ToolError",
    "ToolExecuteRequest",
    "ToolExecutionContext",
    "ToolExecutionRecord",
    "ToolGatewayHealthResponse",
    "ToolManager",
    "ToolMetadata",
    "ToolRegistry",
    "ToolResponse",
    "ToolResultStatus",
    "authorize_tool_caller",
    "resolve_permission_levels_for_role",
]
