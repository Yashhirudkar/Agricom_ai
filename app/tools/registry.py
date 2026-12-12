"""Tool Registry with automatic module discovery, lookup, metadata, and health."""

from __future__ import annotations

import importlib
import inspect
import pkgutil
from typing import Any

from app.core.exceptions import ConfigurationError, NotFoundError
from app.core.logging import get_logger
from app.tools.base import BaseTool
from app.tools.models import ToolMetadata

logger = get_logger("agricom.ai.tools.registry")


class ToolRegistry:
    """Discovers, stores, and inspects ERP gateway tools."""

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool[Any, Any]] = {}

    def register(self, tool: BaseTool[Any, Any], *, replace: bool = False) -> None:
        """Register a concrete BaseTool instance by unique name."""
        if not getattr(tool, "name", None):
            raise ConfigurationError(
                f"Tool class {type(tool).__name__} must define a non-empty 'name'."
            )
        if tool.name in self._tools and not replace:
            raise ConfigurationError(
                f"Duplicate tool registration detected for '{tool.name}'."
            )
        self._tools[tool.name] = tool

    def get(self, name: str) -> BaseTool[Any, Any]:
        tool = self._tools.get(name)
        if tool is None:
            raise NotFoundError(
                f"Tool '{name}' is not registered.",
                error_code="TOOL_NOT_FOUND",
            )
        return tool

    def has(self, name: str) -> bool:
        return name in self._tools

    def list_tools(self) -> list[BaseTool[Any, Any]]:
        return sorted(self._tools.values(), key=lambda t: (t.category, t.name))

    def list_names(self) -> list[str]:
        return [t.name for t in self.list_tools()]

    def get_metadata(self, name: str | None = None) -> list[ToolMetadata]:
        if name is not None:
            return [self.get(name).get_metadata()]
        return [tool.get_metadata() for tool in self.list_tools()]

    def health_status(self) -> dict[str, Any]:
        tools = self.list_tools()
        return {
            "total_tools": len(tools),
            "available_tools": [t.name for t in tools],
            "categories": sorted({t.category for t in tools}),
        }

    def discover_tools(
        self,
        *,
        package_name: str = "app.tools.erp",
        dependencies: dict[str, Any] | None = None,
    ) -> int:
        """Automatically discover and instantiate BaseTool subclasses inside a package."""
        deps = dependencies or {}
        package = importlib.import_module(package_name)
        if not hasattr(package, "__path__"):
            return 0

        discovered = 0
        for module_info in pkgutil.walk_packages(
            package.__path__, prefix=f"{package.__name__}."
        ):
            module = importlib.import_module(module_info.name)
            for _, obj in inspect.getmembers(module, inspect.isclass):
                if (
                    issubclass(obj, BaseTool)
                    and obj is not BaseTool
                    and not inspect.isabstract(obj)
                    and obj.__module__ == module.__name__
                ):
                    sig = inspect.signature(obj.__init__)
                    kwargs: dict[str, Any] = {}
                    for param_name in sig.parameters:
                        if param_name == "self":
                            continue
                        if param_name in deps:
                            kwargs[param_name] = deps[param_name]
                    instance = obj(**kwargs)
                    self.register(instance, replace=True)
                    discovered += 1

        logger.info(
            "tools_discovered",
            package=package_name,
            count=discovered,
            tools=self.list_names(),
        )
        return discovered
