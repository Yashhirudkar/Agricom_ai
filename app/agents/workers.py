"""Phase 7 Specialized Worker Agents reusing existing ERP, RAG, Search & Analytics engines."""

from __future__ import annotations

import re
from typing import Any

from app.agent.analytics import ERPAnalyticsEngine
from app.agent.intent_detector import detect_intent_and_entities
from app.agent.planner import build_execution_plan
from app.agents.base import AgentOutput, AgentTask, BaseSpecializedAgent
from app.core.logging import get_logger
from app.erp_engine.deep_research import ErpDeepResearchEngine
from app.erp_engine.dynamic_planner import (
    DynamicErpIntelligenceEngine,
    _extract_person_or_entity_subject,
)
from app.erp_engine.fuzzy_resolver import UniversalEntityResolver
from app.erp_engine.metadata_client import ErpMetadataRegistry
from app.graph.state import AgentWorkflowState
from app.models.schemas.knowledge import KnowledgeSearchRequest
from app.rag.context_builder import ContextBuilder
from app.rag.retriever import KnowledgeRetriever
from app.tools.intelligent_selector import IntelligentToolSelector, PlannedToolCall

logger = get_logger("agricom.ai.agents.workers")


class PlanningAgent(BaseSpecializedAgent):
    """Decomposes user intent, selects ERP/RAG strategy, and ranks candidate tools."""

    name = "PlanningAgent"
    role = "Intent detection, tool ranking, parameter extraction, and dynamic planning"
    capabilities = ("intent_detection", "tool_ranking", "parameter_extraction", "chain_planning")

    def __init__(
        self,
        *,
        tool_selector: IntelligentToolSelector,
        metadata_registry: ErpMetadataRegistry,
    ) -> None:
        self._selector = tool_selector
        self._registry = metadata_registry

    async def execute(
        self,
        state: AgentWorkflowState,
        task: AgentTask | None = None,
    ) -> AgentOutput:
        detected = detect_intent_and_entities(state.message, state.memory)
        plan = build_execution_plan(detected, state.memory)
        state.detected_intent = detected
        state.execution_plan = plan

        ent_dict = {
            k: getattr(detected.entities, k)
            for k in (
                "business_reference",
                "sales_contract_number",
                "purchase_contract_number",
                "invoice_number",
                "customer_name",
                "supplier_name",
                "product_name",
                "status",
                "tab",
                "country",
            )
            if getattr(detected.entities, k, None) is not None
        }
        # Rank available gateway + discovered metadata tools deterministically
        ranked = self._selector.rank_tools(
            state.message,
            extracted_args=ent_dict,
            limit=5,
            intent=plan.intent,
            memory_module=state.memory.last_module if state.memory else None,
        )
        state.ranked_tools = ranked
        if detected.entities.requested_sections:
            state.requested_sections = list(detected.entities.requested_sections)

        planned_calls: list[PlannedToolCall] = []
        for step in plan.steps:
            if step.source == "tool" and step.name != "analytics_engine":
                ok_v, valid_args, _ = self._selector.validate_arguments(step.name, step.arguments)
                planned_calls.append(
                    PlannedToolCall(
                        tool_name=step.name,
                        arguments=valid_args if ok_v else dict(step.arguments),
                        confidence=ranked[0].confidence if ranked else 0.9,
                        fallback_tool=next(
                            (r.fallback_tool for r in ranked if r.tool_name == step.name),
                            None,
                        ),
                        reason=f"Planned from {plan.intent}",
                    )
                )
        state.planned_tool_calls = planned_calls

        return AgentOutput(
            agent_name=self.name,
            ok=True,
            handled=True,
            entities_used=[plan.module] if plan.module else [],
            metadata={
                "intent": plan.intent,
                "ranked_count": len(ranked),
                "knowledge_mode": state.knowledge_mode,
            },
        )


class SearchAgent(BaseSpecializedAgent):
    """Performs fuzzy/phonetic entity resolution across Employees, Partners, Products & Graph."""

    name = "SearchAgent"
    role = "Cross-module fuzzy, partial, and phonetic entity search"
    capabilities = ("fuzzy_search", "phonetic_search", "cross_module_lookup")

    def __init__(
        self,
        *,
        fuzzy_resolver: UniversalEntityResolver,
        metadata_registry: ErpMetadataRegistry,
    ) -> None:
        self._resolver = fuzzy_resolver
        self._registry = metadata_registry

    async def execute(
        self,
        state: AgentWorkflowState,
        task: AgentTask | None = None,
    ) -> AgentOutput:
        subject = (
            (task.arguments.get("query") if task else None)
            or _extract_person_or_entity_subject(state.message)
        )
        if not subject:
            return AgentOutput(agent_name=self.name, ok=True, handled=False)

        apis: list[str] = []
        hits = await self._resolver.resolve(
            str(subject),
            context=state.context,
            apis_called=apis,
        )
        state.tools_executed.extend(apis)
        if not hits:
            return AgentOutput(
                agent_name=self.name, ok=True, handled=False, tools_used=apis
            )

        recs = [h.record for h in hits[:10]]
        ents = sorted({h.entity_name for h in hits})
        state.entities_used.extend(e for e in ents if e not in state.entities_used)
        return AgentOutput(
            agent_name=self.name,
            ok=True,
            handled=True,
            records=recs,
            total=len(hits),
            tools_used=apis,
            entities_used=ents,
            metadata={"top_match": hits[0].display_name, "top_score": hits[0].score},
        )


class KnowledgeAgent(BaseSpecializedAgent):
    """Retrieves semantic & hybrid pgvector RAG chunks with deduplicated citations."""

    name = "KnowledgeAgent"
    role = "Semantic and hybrid RAG document knowledge retrieval"
    capabilities = ("pgvector_search", "hybrid_retrieval", "context_compression", "citations")

    def __init__(
        self,
        *,
        retriever: KnowledgeRetriever | None = None,
        context_builder: ContextBuilder | None = None,
    ) -> None:
        self._retriever = retriever
        self._builder = context_builder

    async def execute(
        self,
        state: AgentWorkflowState,
        task: AgentTask | None = None,
    ) -> AgentOutput:
        if self._retriever is None or self._builder is None:
            return AgentOutput(agent_name=self.name, ok=True, handled=False)

        try:
            search_res = await self._retriever.search(
                KnowledgeSearchRequest(query=state.message, hybrid=True, top_k=6)
            )
            if not search_res.hits:
                return AgentOutput(agent_name=self.name, ok=True, handled=False, rag_hits=0)

            ctx_res = self._builder.build(
                query=state.message,
                hits=search_res.hits,
                retrieval_latency_ms=search_res.retrieval_latency_ms,
            )
            state.rag_context = ctx_res.context_text
            state.rag_hits = len(ctx_res.citations)
            state.rag_citations = [c.model_dump() for c in ctx_res.citations]
            if state.memory is not None:
                state.memory.last_rag_context = ctx_res.context_text[:2000]
            return AgentOutput(
                agent_name=self.name,
                ok=True,
                handled=True,
                response_fragment=ctx_res.context_text,
                rag_hits=len(ctx_res.citations),
                tools_used=["knowledge_retriever:hybrid"],
            )
        except Exception as exc:
            logger.debug("knowledge_agent_skipped", error=type(exc).__name__)
            return AgentOutput(
                agent_name=self.name,
                ok=False,
                handled=False,
                error=str(exc),
            )


class ERPAgent(BaseSpecializedAgent):
    """Executes live NestJS ERP operations, tools, retries, and auto-discovered module calls."""

    name = "ERPAgent"
    role = "Live ERP records retrieval, cross-entity resolution, and dynamic modules"
    capabilities = ("live_erp_tools", "dynamic_module_discovery", "auto_pagination", "retries")

    def __init__(
        self,
        *,
        tool_selector: IntelligentToolSelector,
        dynamic_engine: DynamicErpIntelligenceEngine,
        legacy_executor: Any = None,
        deep_research: ErpDeepResearchEngine | None = None,
    ) -> None:
        self._selector = tool_selector
        self._dynamic = dynamic_engine
        self._legacy_executor = legacy_executor
        self._deep_research = deep_research

    async def execute(
        self,
        state: AgentWorkflowState,
        task: AgentTask | None = None,
    ) -> AgentOutput:
        plan = state.execution_plan
        detected = state.detected_intent

        # 0. Goal-driven Deep Research across all related modules & relationships
        if (
            self._deep_research is not None
            and plan is not None
            and plan.intent == "investigate_entity"
        ):
            subj = str(plan.steps[0].arguments.get("subject") or "") if plan.steps else ""
            if subj:
                dr = await self._deep_research.investigate(
                    subject=subj,
                    context=state.context,
                    conversation_id=state.conversation_id,
                    requested_sections=state.requested_sections or None,
                    rag_context=state.rag_context,
                    rag_citations=state.rag_citations,
                )
                state.tools_executed.extend(
                    t for t in dr.apis_called if t not in state.tools_executed
                )
                state.entities_used.extend(
                    e for e in dr.entities_used if e not in state.entities_used
                )
                state.relationships_traversed.extend(dr.relationships_traversed)
                state.entity_resolution = [
                    {
                        "entity": h.entity_name,
                        "id": h.record_id,
                        "name": h.display_name,
                        "confidence": h.score,
                    }
                    for h in dr.resolved_hits[:8]
                ]
                state.requested_sections = dr.requested_sections
                state.completed_sections = dr.completed_sections
                state.remaining_tasks = dr.remaining_tasks
                state.dependency_plan = dr.dependency_plan
                state.expanded_data = dr.sections
                state.dossier_analytics = dr.analytics
                state.deep_research_report = dr.markdown_report
                state.records = dr.all_records
                state.total = len(dr.all_records)
                state.calculation_method = "goal_driven_deep_research_dag"
                return AgentOutput(
                    agent_name=self.name,
                    ok=True,
                    handled=True,
                    records=dr.all_records,
                    total=len(dr.all_records),
                    response_fragment=dr.markdown_report,
                    tools_used=list(state.tools_executed),
                    entities_used=list(state.entities_used),
                    metadata={
                        "remaining_tasks": dr.remaining_tasks,
                        "analytics": dr.analytics,
                    },
                )

        # 1. Existing tested ERP plans execute through verified single-source-of-truth helpers
        if (
            self._legacy_executor is not None
            and detected is not None
            and detected.is_erp_query
            and plan is not None
            and (not plan.use_memory_only or plan.intent == "followup_filter_list")
            and plan.intent != "analytics_query"
        ):
            ok, recs, total, executed, err = await self._legacy_executor(
                plan, detected, state.memory, state.context
            )
            state.tools_executed.extend(executed)
            if not ok:
                state.error = err
                return AgentOutput(
                    agent_name=self.name,
                    ok=False,
                    handled=True,
                    error=err,
                    tools_used=executed,
                )
            state.records = recs
            state.total = total
            if plan.module and plan.module not in state.entities_used:
                state.entities_used.append(plan.module)
            return AgentOutput(
                agent_name=self.name,
                ok=True,
                handled=True,
                records=recs,
                total=total,
                tools_used=executed,
            )

        # 2. Universal Self-Learning Engine for any new or unmatched ERP module / entity
        outcome = await self._dynamic.try_execute(
            message=state.message,
            conversation_id=state.conversation_id,
            context=state.context,
        )
        if outcome and outcome.handled:
            state.records = outcome.records
            state.total = outcome.total
            if outcome.trace is not None:
                state.tools_executed.extend(outcome.trace.apis_called)
                state.entities_used.extend(
                    e for e in outcome.trace.entities_used if e not in state.entities_used
                )
                state.relationships_traversed.extend(outcome.trace.relationships_traversed)
                state.pagination_pages = max(state.pagination_pages, outcome.trace.pagination_pages)
                state.calculation_method = outcome.trace.calculation_method
            return AgentOutput(
                agent_name=self.name,
                ok=True,
                handled=True,
                records=outcome.records,
                total=outcome.total,
                response_fragment=outcome.response_text,
                tools_used=list(state.tools_executed),
                entities_used=list(state.entities_used),
            )

        # 3. Dynamic tool DAG via IntelligentToolSelector (DAG + retry + fallback + cache)
        calls = state.planned_tool_calls
        if not calls and state.knowledge_mode in {"erp", "hybrid"}:
            calls = self._selector.build_dynamic_dag_plan(state.message)
        if calls:
            exec_records, conf_summary = await self._selector.execute_plan_dag(
                calls, context=state.context
            )
            state.tool_execution_records.extend(er.to_dict() for er in exec_records)
            state.tool_confidence = conf_summary.to_dict()
            state.tool_cache_hits += conf_summary.cache_hits
            merged_rows: list[dict[str, Any]] = []
            max_total = 0
            for er in exec_records:
                state.tools_executed.append(er.tool_name)
                state.retry_count += max(0, er.attempts - 1)
                if er.response.status.value == "success":
                    data = er.response.data
                    if isinstance(data, dict) and isinstance(data.get("items"), list):
                        merged_rows.extend(data["items"])
                        max_total += int(data.get("total") or len(data["items"]))
                    elif isinstance(data, dict) and data:
                        merged_rows.append(data)
                        max_total += 1
            if merged_rows:
                state.records = merged_rows
                state.total = max_total or len(merged_rows)
                return AgentOutput(
                    agent_name=self.name,
                    ok=True,
                    handled=True,
                    records=merged_rows,
                    total=state.total,
                    tools_used=list(state.tools_executed),
                    metadata={"confidence": conf_summary.to_dict()},
                )

        return AgentOutput(agent_name=self.name, ok=True, handled=False)


class ReportingAgent(BaseSpecializedAgent):
    """Generates live KPI tables, percentages, aggregations, and renderable Chart JSON."""

    name = "ReportingAgent"
    role = "Live analytics, KPI calculation, and Chart JSON visualization"
    capabilities = ("kpis", "pie_chart", "bar_chart", "line_chart", "distributions")

    def __init__(
        self,
        *,
        analytics_engine: ERPAnalyticsEngine,
        dynamic_engine: DynamicErpIntelligenceEngine,
        metadata_registry: ErpMetadataRegistry,
    ) -> None:
        self._analytics = analytics_engine
        self._dynamic = dynamic_engine
        self._registry = metadata_registry

    async def execute(
        self,
        state: AgentWorkflowState,
        task: AgentTask | None = None,
    ) -> AgentOutput:
        detected = state.detected_intent
        if detected is None or detected.intent != "analytics_query":
            return AgentOutput(agent_name=self.name, ok=True, handled=False)

        ent = detected.entities
        metric = ent.analytics_metric or "dashboard"
        if metric == "dashboard":
            await self._registry.ensure_loaded(state.context)
            matched = self._registry.match_entities_from_text(state.message)
            if matched and matched[0].name not in {"SalesContract", "Shipment"}:
                dyn = await self._dynamic.try_execute(
                    message=state.message,
                    conversation_id=state.conversation_id,
                    context=state.context,
                )
                if dyn and dyn.handled:
                    state.records = dyn.records
                    state.total = dyn.total
                    if dyn.trace:
                        state.tools_executed.extend(dyn.trace.apis_called)
                        state.entities_used.extend(dyn.trace.entities_used)
                    return AgentOutput(
                        agent_name=self.name,
                        ok=True,
                        handled=True,
                        records=dyn.records,
                        total=dyn.total,
                        response_fragment=dyn.response_text,
                        tools_used=list(state.tools_executed),
                    )

        a_res = await self._analytics.run(
            metric=metric,
            chart_type=ent.chart_type,
            context=state.context,
            product_name=ent.product_name,
            destination=ent.destination,
        )
        if state.memory is not None:
            state.memory.last_analytics_metric = metric
            if ent.product_name:
                state.memory.last_product_filter = ent.product_name
        state.records = a_res.raw_records
        state.total = a_res.records_returned
        state.tools_executed.extend(a_res.tools_executed)
        state.entities_used.append("reports")
        state.calculation_method = "live_erp_analytics"
        return AgentOutput(
            agent_name=self.name,
            ok=True,
            handled=True,
            records=a_res.raw_records,
            total=a_res.records_returned,
            response_fragment=a_res.markdown,
            tools_used=a_res.tools_executed,
        )


class ReasoningAgent(BaseSpecializedAgent):
    """Performs reflection over retrieved data, memory QA, and alternative retry strategies."""

    name = "ReasoningAgent"
    role = "Completeness reflection, memory Q&A, and multi-source synthesis"
    capabilities = ("reflection", "memory_qa", "hybrid_synthesis", "retry_strategy")

    def __init__(self, *, search_agent: SearchAgent) -> None:
        self._search = search_agent

    async def execute(
        self,
        state: AgentWorkflowState,
        task: AgentTask | None = None,
    ) -> AgentOutput:
        # Inspect completeness on first pass and propose refined recovery on reflection
        already_searched = any(
            "fuzzy:" in t or "search_customer" in t or "/employees" in t
            for t in state.tools_executed
        )
        explicit_not_found = bool(
            state.execution_plan and "No customer named" in state.execution_plan.empty_message
        )
        if (
            not state.records
            and not state.rag_context
            and state.attempt == 0
            and not explicit_not_found
        ):
            if re.search(
                r"\b(?:explain|policy|document|clause|guideline|sop|how)\b",
                state.message,
                re.I,
            ):
                state.knowledge_mode = "hybrid"
                state.reflection_needed = True
                state.reflection_notes.append(
                    "No ERP records returned; broadening to KnowledgeAgent RAG retrieval."
                )
                return AgentOutput(agent_name=self.name, ok=True, handled=True)

            if not already_searched:
                search_out = await self._search.execute(state)
                if search_out.handled and search_out.records:
                    state.records = search_out.records
                    state.total = search_out.total
                    state.reflection_notes.append(
                        f"Recovered via fuzzy SearchAgent: {search_out.metadata.get('top_match')}"
                    )
                    return search_out

        state.reflection_needed = False
        return AgentOutput(agent_name=self.name, ok=True, handled=True)

    @staticmethod
    def synthesize_and_reflect(state: AgentWorkflowState) -> dict[str, Any]:
        """Build unified grounded context bundle & run post-retrieval self-reflection."""
        bundle = IntelligentToolSelector.build_grounded_context_bundle(
            query=state.message,
            memory=state.memory,
            rag_context=state.rag_context,
            rag_citations=state.rag_citations,
            entities_used=state.entities_used,
            relationships_traversed=state.relationships_traversed,
            live_records=state.records,
        )
        if state.tool_execution_records:
            bundle["tool_executions"] = list(state.tool_execution_records)
        if state.tool_confidence:
            bundle["confidence"] = dict(state.tool_confidence)
        state.context_bundle = bundle

        rec_count = len(state.records)
        rag_hits = state.rag_hits
        tool_conf = state.tool_confidence or {}
        if tool_conf and isinstance(tool_conf.get("overall_confidence"), (int, float)):
            confidence = float(tool_conf["overall_confidence"])
        elif rec_count > 0 or rag_hits > 0:
            confidence = 0.92 if (rec_count > 0 and state.validation_passed) else 0.8
        elif state.used_memory:
            confidence = 0.9
        else:
            confidence = 0.35

        enough_info = bool(
            rec_count > 0
            or rag_hits > 0
            or state.used_memory
            or (state.approval_status == "pending")
            or bool(state.response_text and state.handled_as_erp)
        )
        needed_another_tool = bool(
            state.handled_as_erp
            and rec_count == 0
            and rag_hits == 0
            and not state.used_memory
            and state.approval_status != "pending"
        )
        retrieval_quality = (
            "high"
            if (rag_hits >= 2 or rec_count >= 1)
            else ("medium" if rag_hits == 1 or state.used_memory else "low")
        )

        reflection = {
            "enough_info": enough_info,
            "needed_another_tool": needed_another_tool,
            "retrieval_quality": retrieval_quality,
            "confidence": round(confidence, 3),
            "records_grounded": rec_count,
            "rag_chunks_used": rag_hits,
            "notes": list(state.reflection_notes),
        }
        state.self_reflection = reflection
        return reflection
