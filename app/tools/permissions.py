"""Tool permission levels, role mappings, and execution context authorization."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field

from app.core.exceptions import AuthorizationError


class PermissionLevel(StrEnum):
    """Standardized permission tiers enforced by the ERP Tool Gateway."""

    READ = "read"
    WRITE = "write"
    MANAGER = "manager"
    ADMIN = "admin"


PERMISSION_LEVEL_RANK: dict[PermissionLevel, int] = {
    PermissionLevel.READ: 1,
    PermissionLevel.WRITE: 2,
    PermissionLevel.MANAGER: 3,
    PermissionLevel.ADMIN: 4,
}

# Future role mapping extensible for Phase 6+ live NestJS RBAC synchronization
ROLE_TO_PERMISSION_LEVELS: dict[str, set[PermissionLevel]] = {
    "super_admin": {
        PermissionLevel.READ,
        PermissionLevel.WRITE,
        PermissionLevel.MANAGER,
        PermissionLevel.ADMIN,
    },
    "client_admin": {
        PermissionLevel.READ,
        PermissionLevel.WRITE,
        PermissionLevel.MANAGER,
        PermissionLevel.ADMIN,
    },
    "admin": {
        PermissionLevel.READ,
        PermissionLevel.WRITE,
        PermissionLevel.MANAGER,
        PermissionLevel.ADMIN,
    },
    "manager": {
        PermissionLevel.READ,
        PermissionLevel.WRITE,
        PermissionLevel.MANAGER,
    },
    "hr": {
        PermissionLevel.READ,
        PermissionLevel.WRITE,
        PermissionLevel.MANAGER,
    },
    "sales": {
        PermissionLevel.READ,
        PermissionLevel.WRITE,
    },
    "operations": {
        PermissionLevel.READ,
        PermissionLevel.WRITE,
    },
    "logistics": {
        PermissionLevel.READ,
        PermissionLevel.WRITE,
    },
    "viewer": {
        PermissionLevel.READ,
    },
}


class ToolExecutionContext(BaseModel):
    """Caller identity, workspace scope, and RBAC context for tool invocation."""

    correlation_id: str | None = None
    company_id: int | None = None
    user_id: int | None = None
    role_name: str | None = None
    is_super_admin: bool = False
    permission_levels: set[PermissionLevel] = Field(
        default_factory=lambda: {PermissionLevel.READ}
    )
    granted_permissions: set[str] = Field(default_factory=set)
    bearer_token: str | None = None


def resolve_permission_levels_for_role(role_name: str | None) -> set[PermissionLevel]:
    """Map an ERP role name to default Tool Gateway permission levels."""
    if not role_name:
        return {PermissionLevel.READ}
    normalized = role_name.strip().lower().replace(" ", "_")
    if normalized in ROLE_TO_PERMISSION_LEVELS:
        return set(ROLE_TO_PERMISSION_LEVELS[normalized])
    if "admin" in normalized:
        return set(ROLE_TO_PERMISSION_LEVELS["admin"])
    if "manager" in normalized:
        return set(ROLE_TO_PERMISSION_LEVELS["manager"])
    return {PermissionLevel.READ}


def authorize_tool_caller(
    *,
    tool_name: str,
    required_level: PermissionLevel,
    required_permissions: tuple[str, ...],
    context: ToolExecutionContext,
) -> None:
    """Validate that caller context satisfies the tool's level and RBAC grants."""
    if context.is_super_admin:
        return

    required_rank = PERMISSION_LEVEL_RANK[required_level]
    caller_max_rank = max(
        (PERMISSION_LEVEL_RANK[lvl] for lvl in context.permission_levels),
        default=0,
    )
    if caller_max_rank < required_rank and required_level not in context.permission_levels:
        raise AuthorizationError(
            f"Caller lacks '{required_level.value}' permission required for tool '{tool_name}'.",
            error_code="TOOL_PERMISSION_DENIED",
        )

    # When NestJS forwards explicit granular permission strings (e.g. 'sales-contract:read'),
    # verify all tool-declared RBAC keys are present.
    if required_permissions and context.granted_permissions:
        missing = [perm for perm in required_permissions if perm not in context.granted_permissions]
        if missing:
            raise AuthorizationError(
                f"Caller missing ERP RBAC permissions for '{tool_name}': {', '.join(missing)}",
                error_code="TOOL_RBAC_DENIED",
            )
