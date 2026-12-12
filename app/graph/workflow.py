"""Compiled Phase 6 + Phase 7 LangGraph Multi-Agent Workflow."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable
from typing import Any

from app.agents.supervisor import SupervisorAgent
from app.core.logging import get_logger, log_ai_event
from app.erp_engine.validator import ErpResponseValidator
from app.graph.engine import END, CompiledStateGraph, StateGraph
from app.graph.state import AgentWorkflowState

logger = get_logger("agricom.ai.graph.workflow")

_DESTRUCTIVE_INTENT_RE = re.compile(
    r"^\s*(?:delete|remove|drop|purge|cancel|approve|reject|update|modify|create)\b"
    r".*?\b(?:contract|sales\s+contract|purchase\s+contract|shipment|invoice|leave|customer|"
    r"supplier|record|SC-\d+|PC-\d+|INV-\d+|REF-\d+)\b",
    re.IGNORECASE,
)


def build_erp_multi_agent_workflow(
    *,
    supervisor: SupervisorAgent,
    validator: ErpResponseValidator,
    memory_loader: Callable[[str], Awaitable[Any]],
    memory_saver: Callable[[AgentWorkflowState], Awaitable[None]],
    memory_followup_fn: Callable[
        [AgentWorkflowState], Awaitable[tuple[str, list[dict[str, Any]]] | None]
    ],
    response_formatter_fn: Callable[[AgentWorkflowState], Awaitable[None]],
) -> CompiledStateGraph[AgentWorkflowState]:
    """Assemble the unified LangGraph workflow:
    Memory -> Planner -> Knowledge Retrieval -> Tool Selection -> Parallel Executor ->
    Reflection -> Validation -> Formatter.
    """

    async def memory_node(state: AgentWorkflowState) -> None:
        state.memory = await memory_loader(state.conversation_id)
        if state.memory and state.memory.last_results:
            state.memory_hits += 1

    async def planner_node(state: AgentWorkflowState) -> None:
        if "PlanningAgent" not in state.supervisor_agents:
            state.supervisor_agents.append("PlanningAgent")
        await supervisor.planning.execute(state)
        supervisor.decompose(state)

    async def approval_gate_node(state: AgentWorkflowState) -> None:
        """Pause graph cleanly if action requires human confirmation before ERP writes."""
        if state.approval_status in {"approved", "rejected"}:
            return
        approval_calls = [c for c in state.planned_tool_calls if c.requires_approval]
        looks_write = bool(_DESTRUCTIVE_INTENT_RE.search(state.message))
        if not approval_calls and not looks_write:
            return

        target_tool = approval_calls[0].tool_name if approval_calls else "erp_write_operation"
        target_args = approval_calls[0].arguments if approval_calls else {}
        state.requires_approval = True
        state.approval_status = "pending"
        state.pending_action = {
            "action_type": "write_confirmation",
            "tool_name": target_tool,
            "arguments": target_args,
            "query": state.message,
            "reason": (
                "Write/delete operations on live ERP records require explicit human approval."
            ),
        }
        state.resume_next_node = (
            "knowledge_retrieval"
            if state.knowledge_mode in {"rag", "hybrid"}
            else "tool_selection"
        )
        state.handled_as_erp = True
        state.provider = "erp-governance"
        state.model_used = "human-approval-gate"
        state.bypassed_llm = True
        state.response_text = (
            f"Approval required before executing write operation (`{target_tool}`). "
            "Approve via `/api/v1/chat/approval` with this `conversation_id` to continue, "
            "or reject to cancel."
        )
        log_ai_event(
            event_name="langgraph.approval.required",
            category="governance",
            status="pending",
            metadata={"conversation_id": state.conversation_id, "tool_name": target_tool},
        )

    async def entity_resolver_node(state: AgentWorkflowState) -> None:
        """Resolve named entities / refs upfront if needed by planner or deep research."""
        detected = state.detected_intent
        if not detected:
            return
        ent = detected.entities
        if (
            not state.entity_resolution
            and (ent.customer_name or ent.supplier_name or ent.employee_name)
            and detected.intent != "investigate_entity"
        ):
            subj = ent.customer_name or ent.supplier_name or ent.employee_name or ""
            if subj and "SearchAgent" not in state.supervisor_agents:
                state.supervisor_agents.append("SearchAgent")
            state.entity_resolution = [{"subject": subj, "status": "queued_for_tool"}]

    async def dependency_builder_node(state: AgentWorkflowState) -> None:
        """Construct dependency waves & verify requested_sections tracking."""
        if state.requested_sections and not state.dependency_plan:
            state.dependency_plan = [
                {"wave": 1, "sections": state.requested_sections[:1]},
                {"wave": 2, "sections": state.requested_sections[1:12]},
                {"wave": 3, "sections": state.requested_sections[12:]},
            ]

    async def knowledge_retrieval_node(state: AgentWorkflowState) -> None:
        if state.knowledge_mode not in {"rag", "hybrid"} and not state.reflection_needed:
            return
        if "KnowledgeAgent" not in state.supervisor_agents:
            state.supervisor_agents.append("KnowledgeAgent")
        out = await supervisor.knowledge.execute(state)
        state.agent_outputs["KnowledgeAgent"] = out

    async def tool_selection_node(state: AgentWorkflowState) -> None:
        # Refresh tool rankings/params prior to parallel execution
        if state.ranked_tools:
            return
        state.ranked_tools = supervisor.planning._selector.rank_tools(state.message, limit=5)

    async def parallel_executor_node(state: AgentWorkflowState) -> None:
        plan = state.execution_plan
        # Analytics fast branch handled by ReportingAgent
        if plan and plan.intent == "analytics_query":
            if "ReportingAgent" not in state.supervisor_agents:
                state.supervisor_agents.append("ReportingAgent")
            out = await supervisor.reporting.execute(state)
            state.agent_outputs["ReportingAgent"] = out
            if out.handled and out.response_fragment:
                state.handled_as_erp = True
                state.response_text = out.response_fragment
                state.provider = "erp-analytics"
                state.model_used = "live-erp-analytics"
                state.bypassed_llm = True
            await memory_saver(state)
            return

        # Hybrid / ERP + Knowledge parallel fan-out via asyncio.gather
        if state.knowledge_mode == "hybrid" and not state.rag_context:
            if "KnowledgeAgent" not in state.supervisor_agents:
                state.supervisor_agents.append("KnowledgeAgent")
            if "ERPAgent" not in state.supervisor_agents:
                state.supervisor_agents.append("ERPAgent")
            k_out, erp_out = await asyncio.gather(
                supervisor.knowledge.execute(state),
                supervisor.erp.execute(state),
            )
            state.agent_outputs["KnowledgeAgent"] = k_out
            state.agent_outputs["ERPAgent"] = erp_out
        elif state.knowledge_mode == "rag":
            # Already retrieved in knowledge_retrieval_node; only probe ERP if needed
            if not state.rag_context:
                erp_out = await supervisor.erp.execute(state)
                state.agent_outputs["ERPAgent"] = erp_out
        else:
            if "ERPAgent" not in state.supervisor_agents:
                state.supervisor_agents.append("ERPAgent")
            erp_out = await supervisor.erp.execute(state)
            state.agent_outputs["ERPAgent"] = erp_out

        # Propagate dynamic/self-learning or deep-research handler fragment if set
        erp_res = state.agent_outputs.get("ERPAgent")
        if erp_res is not None and erp_res.handled and erp_res.response_fragment:
            state.response_text = erp_res.response_fragment
            state.provider = (
                "erp-deep-research"
                if state.deep_research_report
                else "erp-intelligence"
            )
            state.model_used = (
                "deep-research-dag"
                if state.deep_research_report
                else "self-learning-metadata-engine"
            )
            state.bypassed_llm = True

        await memory_saver(state)

    async def relationship_expander_node(state: AgentWorkflowState) -> None:
        """Record completed requested sections and verify cross-module expansion."""
        if state.requested_sections:
            if not state.completed_sections and state.expanded_data:
                state.completed_sections = list(state.requested_sections)
            state.remaining_tasks = [
                s for s in state.requested_sections if s not in state.completed_sections
            ]

    async def reflection_node(state: AgentWorkflowState) -> None:
        state.attempt += 1
        if state.requested_sections:
            state.remaining_tasks = [
                s for s in state.requested_sections if s not in state.completed_sections
            ]
        # Verify completeness: loop back if requested sections remain or results are empty
        if state.attempt < state.max_attempts and (
            state.remaining_tasks or (not state.records and not state.rag_context)
        ):
            if "ReasoningAgent" not in state.supervisor_agents:
                state.supervisor_agents.append("ReasoningAgent")
            await supervisor.reasoning.execute(state)
        else:
            state.reflection_needed = False

    async def validation_node(state: AgentWorkflowState) -> None:
        plan = state.execution_plan
        if state.error:
            state.handled_as_erp = True
            state.response_text = f"Unable to retrieve live ERP data: {state.error}"
            state.provider = "erp-agent"
            state.model_used = "deterministic-error"
            state.bypassed_llm = True
            return

        # Check pure memory followups first when requested
        if plan and plan.use_memory_only and plan.intent != "followup_filter_list":
            direct = await memory_followup_fn(state)
            if direct is not None:
                ans, used_recs = direct
                state.handled_as_erp = True
                state.response_text = ans
                state.records = used_recs
                state.total = len(used_recs)
                state.used_memory = True
                state.provider = "erp-memory"
                state.model_used = "deterministic-memory"
                state.bypassed_llm = True
                if not state.tools_executed:
                    state.tools_executed.append("memory")
                return

        if state.rag_hits > 0 or state.records or (
            state.detected_intent and state.detected_intent.is_erp_query
        ) or ("ERPAgent" in state.agent_outputs and state.agent_outputs["ERPAgent"].handled):
            state.handled_as_erp = True

        supervisor.aggregate_outputs(state, state.agent_outputs)

    async def reasoning_node(state: AgentWorkflowState) -> None:
        if "ReasoningAgent" not in state.supervisor_agents:
            state.supervisor_agents.append("ReasoningAgent")
        supervisor.reasoning.synthesize_and_reflect(state)

    async def formatter_node(state: AgentWorkflowState) -> None:
        if state.approval_status == "rejected":
            state.handled_as_erp = True
            state.response_text = "Action cancelled by reviewer."
            state.provider = "erp-governance"
            state.model_used = "human-approval-gate"
            state.bypassed_llm = True
            return
        if not state.handled_as_erp:
            return
        if not state.response_text:
            await response_formatter_fn(state)

        # Strict Response Validation against retrieved raw records / totals
        if (
            state.records
            and state.response_text
            and not state.validation_warnings
            and state.provider
            not in {
                "erp-analytics",
                "erp-memory",
                "erp-intelligence",
                "erp-deep-research",
                "erp-validated",
            }
        ):
            report = validator.validate(
                response_text=state.response_text,
                raw_records=state.records,
                reported_total=state.total,
                trace=state.explainability_trace
                if state.explainability_trace
                else _fallback_trace(state),
                deterministic_fallback_text=None,
                allow_summary_count=bool(
                    state.execution_plan and state.execution_plan.intent == "dashboard_summary"
                ),
            )
            state.validation_passed = report.passed
            state.validation_warnings = list(report.warnings)
            if report.remediated or not report.passed:
                state.response_text = report.final_text

        log_ai_event(
            event_name="langgraph.workflow.completed",
            category="workflow",
            status="ok" if state.validation_passed else "warning",
            metadata={
                "conversation_id": state.conversation_id,
                "mode": state.knowledge_mode,
                "nodes": state.node_history,
                "agents": state.supervisor_agents,
                "rag_hits": state.rag_hits,
                "memory_hits": state.memory_hits,
                "reflection_loops": max(0, state.attempt - 1),
                "retry_count": state.retry_count,
                "tool_cache_hits": state.tool_cache_hits,
                "self_reflection": state.self_reflection,
                "records": state.total or len(state.records),
            },
        )

    def _route_after_planner(state: AgentWorkflowState) -> str:
        plan = state.execution_plan
        if plan and plan.use_memory_only and plan.intent != "followup_filter_list":
            return "memory_direct"
        return "approval_check"

    def _route_after_approval(state: AgentWorkflowState) -> str:
        if state.approval_status == "pending":
            return "pause"
        if state.approval_status == "rejected":
            return "rejected"
        return "resolve"

    def _route_after_dependency(state: AgentWorkflowState) -> str:
        if state.knowledge_mode in {"rag", "hybrid"}:
            return "rag_first"
        return "tool_select"

    def _route_after_reflection(state: AgentWorkflowState) -> str:
        if state.reflection_needed and state.attempt < state.max_attempts:
            return "retry_rag"
        return "validate"

    graph: StateGraph[AgentWorkflowState] = StateGraph()
    graph.add_node("memory", memory_node)
    graph.add_node("planner", planner_node)
    graph.add_node("approval_gate", approval_gate_node)
    graph.add_node("entity_resolver", entity_resolver_node)
    graph.add_node("dependency_builder", dependency_builder_node)
    graph.add_node("knowledge_retrieval", knowledge_retrieval_node)
    graph.add_node("tool_selection", tool_selection_node)
    graph.add_node("parallel_executor", parallel_executor_node)
    graph.add_node("relationship_expander", relationship_expander_node)
    graph.add_node("reflection", reflection_node)
    graph.add_node("validation", validation_node)
    graph.add_node("reasoning", reasoning_node)
    graph.add_node("formatter", formatter_node)

    graph.set_entry_point("memory")
    graph.add_edge("memory", "planner")
    graph.add_conditional_edges(
        "planner",
        _route_after_planner,
        {
            "memory_direct": "validation",
            "approval_check": "approval_gate",
            "default": "approval_gate",
        },
    )
    graph.add_conditional_edges(
        "approval_gate",
        _route_after_approval,
        {
            "pause": END,
            "rejected": "formatter",
            "resolve": "entity_resolver",
            "default": "entity_resolver",
        },
    )
    graph.add_edge("entity_resolver", "dependency_builder")
    graph.add_conditional_edges(
        "dependency_builder",
        _route_after_dependency,
        {
            "rag_first": "knowledge_retrieval",
            "tool_select": "tool_selection",
            "default": "tool_selection",
        },
    )
    graph.add_edge("knowledge_retrieval", "tool_selection")
    graph.add_edge("tool_selection", "parallel_executor")
    graph.add_edge("parallel_executor", "relationship_expander")
    graph.add_edge("relationship_expander", "reflection")
    graph.add_conditional_edges(
        "reflection",
        _route_after_reflection,
        {
            "retry_rag": "knowledge_retrieval",
            "validate": "validation",
            "default": "validation",
        },
    )
    graph.add_edge("validation", "reasoning")
    graph.add_edge("reasoning", "formatter")
    graph.add_edge("formatter", END)
    return graph.compile(max_steps=32)


def _fallback_trace(state: AgentWorkflowState):
    from app.erp_engine.models import ExplainabilityTrace

    return ExplainabilityTrace(
        conversation_id=state.conversation_id,
        query=state.message,
        intent=state.execution_plan.intent if state.execution_plan else "erp",
        records_returned=state.total or len(state.records),
    )
