"""Shared strongly-typed workflow state across Planner, Memory, RAG, Tooling & Multi-Agents."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from app.agent.models import AgentTurnMemory, DetectedIntent, ExecutionPlan
from app.erp_engine.models import ExplainabilityTrace
from app.llm.models import TaskType
from app.tools.intelligent_selector import PlannedToolCall, ToolCandidateScore
from app.tools.permissions import ToolExecutionContext


@dataclass(slots=True)
class AgentWorkflowState:
    """Single shared state object passed through every LangGraph node and Specialized Agent."""

    conversation_id: str
    message: str
    context: ToolExecutionContext
    preferred_provider: str | None = None
    model: str | None = None
    task: TaskType = "chat"

    # Knowledge vs ERP routing mode
    knowledge_mode: Literal["erp", "rag", "hybrid", "general"] = "erp"

    # Memory & Planning
    memory: AgentTurnMemory | None = None
    detected_intent: DetectedIntent | None = None
    execution_plan: ExecutionPlan | None = None
    supervisor_agents: list[str] = field(default_factory=list)
    supervisor_subtasks: list[dict[str, Any]] = field(default_factory=list)

    # Tool Ranking & RAG Retrieval
    ranked_tools: list[ToolCandidateScore] = field(default_factory=list)
    planned_tool_calls: list[PlannedToolCall] = field(default_factory=list)
    rag_context: str = ""
    rag_citations: list[dict[str, Any]] = field(default_factory=list)
    rag_hits: int = 0
    memory_hits: int = 0

    # Execution & Worker Aggregation
    agent_outputs: dict[str, Any] = field(default_factory=dict)
    records: list[dict[str, Any]] = field(default_factory=list)
    total: int = 0
    tools_executed: list[str] = field(default_factory=list)
    entities_used: list[str] = field(default_factory=list)
    relationships_traversed: list[str] = field(default_factory=list)
    filters_applied: dict[str, Any] = field(default_factory=dict)
    used_memory: bool = False
    retry_count: int = 0
    pagination_pages: int = 1
    calculation_method: str = "direct_live_retrieval"

    # Reflection & Loop Control
    attempt: int = 0
    max_attempts: int = 2
    reflection_needed: bool = False
    reflection_notes: list[str] = field(default_factory=list)

    # Validation & Final Formatted Output
    handled_as_erp: bool = False
    response_text: str = ""
    provider: str = "erp-agent"
    model_used: str = "langgraph-supervisor"
    fallback_used: bool = False
    fallback_from: str | None = None
    attempts: int = 1
    prompt_tokens: int = 0
    response_tokens: int = 0
    total_tokens: int = 0
    bypassed_llm: bool = False
    error: str | None = None
    validation_passed: bool = True
    validation_warnings: list[str] = field(default_factory=list)

    # Observability & Graph Telemetry
    node_history: list[str] = field(default_factory=list)
    execution_graph: list[dict[str, Any]] = field(default_factory=list)
    explainability_trace: ExplainabilityTrace | None = None

    # Checkpointing, Human Approval, Confidence & Self-Reflection
    thread_id: str | None = None
    checkpoint_id: str | None = None
    requires_approval: bool = False
    approval_status: Literal["none", "pending", "approved", "rejected"] = "none"
    pending_action: dict[str, Any] | None = None
    resume_next_node: str | None = None
    tool_execution_records: list[dict[str, Any]] = field(default_factory=list)
    tool_confidence: dict[str, Any] | None = None
    tool_cache_hits: int = 0
    context_bundle: dict[str, Any] = field(default_factory=dict)
    self_reflection: dict[str, Any] = field(default_factory=dict)

    # Goal-Driven Deep Research & Completeness Verification
    requested_sections: list[str] = field(default_factory=list)
    completed_sections: list[str] = field(default_factory=list)
    remaining_tasks: list[str] = field(default_factory=list)
    entity_resolution: list[dict[str, Any]] = field(default_factory=list)
    dependency_plan: list[dict[str, Any]] = field(default_factory=list)
    expanded_data: dict[str, Any] = field(default_factory=dict)
    dossier_analytics: dict[str, Any] = field(default_factory=dict)
    deep_research_report: str = ""
