"""Phase 7 Supervisor Agent: Knowledge-vs-ERP routing, task decomposition & aggregation."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

from app.agents.base import AgentOutput, AgentTask
from app.agents.workers import (
    ERPAgent,
    KnowledgeAgent,
    PlanningAgent,
    ReasoningAgent,
    ReportingAgent,
    SearchAgent,
)
from app.core.logging import get_logger, log_ai_event
from app.graph.state import AgentWorkflowState

logger = get_logger("agricom.ai.agents.supervisor")

_RAG_SIGNAL_RE = re.compile(
    r"\b(?:policy|policies|sop|manual|guideline|guidelines|clause|clauses|terms\s+and\s+conditions|"
    r"document|documents|pdf|indexed|knowledge\s+base|according\s+to|contract\s+terms|"
    r"procedure|compliance\s+rule)\b",
    re.IGNORECASE,
)

_EXPLAIN_HYBRID_RE = re.compile(
    r"\b(?:explain|summarize|summary|compare|context|related\s+contracts?|"
    r"related\s+documents?|background|why)\b",
    re.IGNORECASE,
)


@dataclass(slots=True)
class SupervisorPlan:
    mode: Literal["erp", "rag", "hybrid", "general"]
    tasks: list[AgentTask] = field(default_factory=list)
    parallel_workers: list[str] = field(default_factory=list)


class SupervisorAgent:
    """Master coordinator delegating work across specialized agents over shared state."""

    def __init__(
        self,
        *,
        planning_agent: PlanningAgent,
        erp_agent: ERPAgent,
        knowledge_agent: KnowledgeAgent,
        search_agent: SearchAgent,
        reasoning_agent: ReasoningAgent,
        reporting_agent: ReportingAgent,
    ) -> None:
        self.planning = planning_agent
        self.erp = erp_agent
        self.knowledge = knowledge_agent
        self.search = search_agent
        self.reasoning = reasoning_agent
        self.reporting = reporting_agent

    def decide_execution_mode(
        self,
        state: AgentWorkflowState,
    ) -> Literal["erp", "rag", "hybrid", "general"]:
        """Step 9: Decide automatically whether RAG, Live ERP, Both (Hybrid), or General answers."""
        msg = state.message
        lower = msg.lower()
        has_rag_cue = bool(_RAG_SIGNAL_RE.search(lower))
        has_explain_cue = bool(_EXPLAIN_HYBRID_RE.search(lower))
        detected = state.detected_intent
        if detected and detected.intent == "investigate_entity":
            return "hybrid"
        is_erp = bool(detected and detected.is_erp_query)

        if (has_rag_cue or has_explain_cue) and is_erp:
            return "hybrid"
        if has_rag_cue and not is_erp:
            return "rag"
        if is_erp:
            return "erp"
        return "general"

    def decompose(self, state: AgentWorkflowState) -> SupervisorPlan:
        """Decompose query into parallel/sequential specialized worker agent assignments."""
        mode = self.decide_execution_mode(state)
        state.knowledge_mode = mode
        tasks: list[AgentTask] = []
        parallel: list[str] = []

        detected = state.detected_intent
        if detected and detected.intent == "analytics_query":
            tasks.append(
                AgentTask(agent_name="ReportingAgent", instruction="Compute live analytics & chart")
            )
            parallel = ["ReportingAgent"]
        elif mode == "rag":
            tasks.append(
                AgentTask(
                    agent_name="KnowledgeAgent",
                    instruction="Retrieve indexed pgvector knowledge chunks",
                )
            )
            parallel = ["KnowledgeAgent"]
        elif mode == "hybrid":
            tasks.append(
                AgentTask(
                    agent_name="KnowledgeAgent",
                    instruction="Retrieve relevant policy/document RAG context",
                    parallel_group="hybrid_fetch",
                )
            )
            tasks.append(
                AgentTask(
                    agent_name="ERPAgent",
                    instruction="Retrieve live ERP operational records",
                    parallel_group="hybrid_fetch",
                )
            )
            parallel = ["KnowledgeAgent", "ERPAgent"]
        else:
            tasks.append(
                AgentTask(
                    agent_name="ERPAgent",
                    instruction="Execute ERP tool/metadata plan",
                )
            )
            parallel = ["ERPAgent"]

        state.supervisor_subtasks = [
            {"agent": t.agent_name, "instruction": t.instruction, "group": t.parallel_group}
            for t in tasks
        ]
        for w in parallel:
            if w not in state.supervisor_agents:
                state.supervisor_agents.append(w)

        log_ai_event(
            event_name="supervisor.task.decomposed",
            category="supervisor",
            status="ok",
            metadata={"mode": mode, "workers": parallel, "query": state.message[:120]},
        )
        return SupervisorPlan(mode=mode, tasks=tasks, parallel_workers=parallel)

    @staticmethod
    def aggregate_outputs(
        state: AgentWorkflowState,
        outputs: dict[str, AgentOutput],
    ) -> dict[str, Any]:
        """Merge outputs across parallel/sequential agents into unified state."""
        fragments: list[str] = []
        for agent_name, out in outputs.items():
            if not out.handled:
                continue
            if out.response_fragment:
                fragments.append(out.response_fragment)
            if out.records and not state.records:
                state.records = list(out.records)
                state.total = out.total or len(out.records)
            if agent_name not in state.supervisor_agents:
                state.supervisor_agents.append(agent_name)
        return {"fragments": fragments, "agents_count": len(state.supervisor_agents)}
