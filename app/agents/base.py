"""Base classes and task/result contracts for Phase 7 Specialized Agents."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from app.graph.state import AgentWorkflowState


@dataclass(slots=True)
class AgentTask:
    """Discrete decomposed sub-task assigned by SupervisorAgent to a worker agent."""

    agent_name: str
    instruction: str
    arguments: dict[str, Any] = field(default_factory=dict)
    parallel_group: str | None = None


@dataclass(slots=True)
class AgentOutput:
    """Standardized output written by each Specialized Agent into shared workflow state."""

    agent_name: str
    ok: bool = True
    handled: bool = False
    records: list[dict[str, Any]] = field(default_factory=list)
    total: int = 0
    response_fragment: str = ""
    tools_used: list[str] = field(default_factory=list)
    entities_used: list[str] = field(default_factory=list)
    rag_hits: int = 0
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseSpecializedAgent(ABC):
    """Contract shared by ERP, Knowledge, Search, Planning, Reasoning, and Reporting agents."""

    name: str
    role: str
    capabilities: tuple[str, ...]

    @abstractmethod
    async def execute(
        self,
        state: AgentWorkflowState,
        task: AgentTask | None = None,
    ) -> AgentOutput:
        """Execute specialized responsibility using shared state, memory, and context."""
