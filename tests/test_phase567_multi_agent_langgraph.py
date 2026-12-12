"""Comprehensive Phase 5 + 6 + 7 tests: Intelligent Tool Selector, LangGraph & Multi-Agent."""

from __future__ import annotations

import asyncio
from typing import Any

from app.agent.memory import ConversationAgentMemoryStore
from app.agent.orchestrator import ERPAgentOrchestrator
from app.config.settings import Settings
from app.core.container import ServiceContainer
from app.erp_engine.dynamic_planner import DynamicErpIntelligenceEngine
from app.erp_engine.metadata_client import ErpMetadataRegistry
from app.graph.engine import END, StateGraph
from app.graph.state import AgentWorkflowState
from app.llm.models import LLMGenerationResponse, TokenUsage
from app.main import create_app
from app.models.schemas.knowledge import KnowledgeSearchHit, KnowledgeSearchResponse
from app.rag.context_builder import ContextBuilder
from app.tools.base import BaseTool
from app.tools.intelligent_selector import IntelligentToolSelector, PlannedToolCall
from app.tools.manager import ToolManager
from app.tools.models import ToolResultStatus
from app.tools.permissions import PermissionLevel, ToolExecutionContext
from httpx import ASGITransport, AsyncClient
from pydantic import BaseModel

TEST_HEADERS = {"X-API-Key": "test-api-key-123"}


def _admin_ctx() -> ToolExecutionContext:
    return ToolExecutionContext(
        user_id=None,
        role_name="super_admin",
        is_super_admin=True,
        permission_levels={PermissionLevel.READ, PermissionLevel.ADMIN},
        granted_permissions={"*"},
        correlation_id="test-p567",
    )


class _DummyInput(BaseModel):
    query: str | None = None
    limit: int = 10


class _DummyOutput(BaseModel):
    items: list[dict[str, Any]]
    total: int


class _FlakyPrimaryTool(BaseTool[_DummyInput, _DummyOutput]):
    name = "get_quality_check"
    description = "Get quality control check record"
    category = "quality"
    input_schema = _DummyInput
    output_schema = _DummyOutput
    is_mock = False

    def __init__(self, *, fail_times: int = 1) -> None:
        super().__init__(timeout_seconds=2.0)
        self.calls = 0
        self.fail_times = fail_times

    async def execute(self, input_data: _DummyInput, context: ToolExecutionContext) -> _DummyOutput:
        self.calls += 1
        if self.calls <= self.fail_times:
            raise TimeoutError("Temporary ERP timeout")
        return _DummyOutput(items=[{"id": 1, "grade": "Grade A"}], total=1)


class _AlwaysFailTool(BaseTool[_DummyInput, _DummyOutput]):
    name = "broken_quality_tool"
    description = "Broken quality tool"
    category = "quality"
    input_schema = _DummyInput
    output_schema = _DummyOutput
    is_mock = False

    async def execute(self, input_data: _DummyInput, context: ToolExecutionContext) -> _DummyOutput:
        raise TimeoutError("Downstream offline")


class _FallbackSearchTool(BaseTool[_DummyInput, _DummyOutput]):
    name = "search_quality_checks"
    description = "Search quality control checks"
    category = "quality"
    input_schema = _DummyInput
    output_schema = _DummyOutput
    is_mock = False

    async def execute(self, input_data: _DummyInput, context: ToolExecutionContext) -> _DummyOutput:
        return _DummyOutput(items=[{"id": 77, "status": "PASSED"}], total=1)


class _MockLLMRouter:
    def __init__(self, json_plan: str | None = None, text: str = "Synthesized answer.") -> None:
        self._json_plan = json_plan
        self._text = text
        self.calls = 0

    async def generate(
        self, req: Any, preferred_provider: str | None = None
    ) -> LLMGenerationResponse:
        self.calls += 1
        out = self._json_plan if (req.json_mode and self._json_plan) else self._text
        return LLMGenerationResponse(
            text=out,
            provider="gemini",
            model="gemini-2.5-flash",
            usage=TokenUsage(prompt_tokens=15, response_tokens=10, total_tokens=25),
        )


class _MockNestJsClient:
    def __init__(self, routes: dict[str, Any] | None = None) -> None:
        self.routes = routes or {}

    async def get(self, path: str, params: dict[str, Any] | None = None, **kwargs: Any) -> Any:
        res = self.routes.get(path, {"data": [], "total": 0})
        return res(params) if callable(res) else res

    async def post(self, path: str, json_body: dict[str, Any] | None = None, **kwargs: Any) -> Any:
        return {}

    async def put(self, path: str, json_body: dict[str, Any] | None = None, **kwargs: Any) -> Any:
        return {}

    async def delete(self, path: str, params: dict[str, Any] | None = None, **kwargs: Any) -> Any:
        return {}

    async def check_connectivity(self) -> tuple[bool, str | None, float]:
        return True, None, 1.0


class _MockKnowledgeRetriever:
    def __init__(self, hits: list[KnowledgeSearchHit] | None = None) -> None:
        self.calls = 0
        self._hits = hits or []

    async def search(self, request: Any) -> KnowledgeSearchResponse:
        self.calls += 1
        return KnowledgeSearchResponse(
            query=request.query,
            total_hits=len(self._hits),
            hybrid_enabled=True,
            retrieval_latency_ms=4.5,
            hits=self._hits,
        )



def test_phase5_tool_ranking_confidence_and_parameter_validation() -> None:
    nestjs = _MockNestJsClient()
    tm = ToolManager(settings=Settings(), nestjs_client=nestjs, auto_discover=True)  # type: ignore[arg-type]
    selector = IntelligentToolSelector(tool_manager=tm)

    ranked = selector.rank_tools("Show pending shipments", extracted_args={"status": "Pending"})
    assert ranked
    assert ranked[0].tool_name == "search_shipments"
    assert ranked[0].confidence >= 0.5
    assert ranked[0].arguments.get("status") == "Pending"

    ok, valid_args, err = selector.validate_arguments(
        "search_shipments", {"status": "Pending", "limit": 25}
    )
    assert ok is True and err is None
    assert valid_args["limit"] == 25

    bad_ok, _, bad_err = selector.validate_arguments("search_shipments", {"limit": 999999})
    assert bad_ok is False and bad_err is not None


async def test_phase5_llm_tool_chaining_retries_fallback_and_parallel() -> None:
    nestjs = _MockNestJsClient()
    tm = ToolManager(settings=Settings(), nestjs_client=nestjs, auto_discover=False)  # type: ignore[arg-type]
    flaky = _FlakyPrimaryTool(fail_times=1)
    always_fail = _AlwaysFailTool()
    fb = _FallbackSearchTool()
    tm.registry.register(flaky)
    tm.registry.register(always_fail)
    tm.registry.register(fb)

    mock_llm = _MockLLMRouter(
        json_plan=(
            '[{"tool_name": "get_quality_check", "arguments": {"query": "Grade A"}, '
            '"confidence": 0.92, "fallback_tool": "search_quality_checks", "reason": "QC lookup"}]'
        )
    )
    selector = IntelligentToolSelector(tool_manager=tm, llm_router=mock_llm)  # type: ignore[arg-type]

    planned, _ = await selector.plan_chain_with_llm("Check quality Grade A", allow_llm=True)
    assert len(planned) == 1
    assert planned[0].tool_name == "get_quality_check"
    assert planned[0].arguments["query"] == "Grade A"

    # Retries flaky tool once and succeeds cleanly
    retry_rec = await selector.execute_with_retry_and_fallback(
        PlannedToolCall(
            tool_name="get_quality_check", arguments={"query": "Grade A"}, max_retries=2
        ),
        context=_admin_ctx(),
    )
    assert retry_rec.status == ToolResultStatus.SUCCESS.value
    assert retry_rec.attempts == 2
    assert retry_rec.used_fallback is False

    # Always-failing primary triggers fallback tool cleanly
    fb_rec = await selector.execute_with_retry_and_fallback(
        PlannedToolCall(
            tool_name="broken_quality_tool",
            fallback_tool="search_quality_checks",
            max_retries=1,
        ),
        context=_admin_ctx(),
    )
    assert fb_rec.used_fallback is True
    assert fb_rec.fallback_from == "broken_quality_tool"
    assert fb_rec.tool_name == "search_quality_checks"
    assert fb_rec.response.data["items"][0]["status"] == "PASSED"

    # Parallel execution runs concurrent calls cleanly
    par_res = await selector.execute_parallel(
        [
            PlannedToolCall(tool_name="get_quality_check", max_retries=1),
            PlannedToolCall(tool_name="search_quality_checks", max_retries=1),
        ],
        context=_admin_ctx(),
    )
    assert len(par_res) == 2


async def test_phase6_langgraph_state_engine_loops_conditionals_parallel_and_stream() -> None:
    graph: StateGraph[AgentWorkflowState] = StateGraph()

    async def start_node(state: AgentWorkflowState) -> None:
        state.attempt += 1

    async def branch_a(state: AgentWorkflowState) -> None:
        await asyncio.sleep(0.01)
        state.agent_outputs["A"] = 1

    async def branch_b(state: AgentWorkflowState) -> None:
        await asyncio.sleep(0.01)
        state.agent_outputs["B"] = 2

    async def reflect_node(state: AgentWorkflowState) -> None:
        state.attempt += 1

    def route_loop(state: AgentWorkflowState) -> str:
        return "again" if state.attempt < 3 else "done"

    graph.add_node("start", start_node)
    graph.add_node("branch_a", branch_a)
    graph.add_node("branch_b", branch_b)
    graph.add_parallel_nodes("fanout", ["branch_a", "branch_b"], "reflect")
    graph.add_node("reflect", reflect_node)
    graph.set_entry_point("start")
    graph.add_edge("start", "fanout")
    graph.add_conditional_edges("reflect", route_loop, {"again": "fanout", "done": END})

    compiled = graph.compile()
    init_state = AgentWorkflowState(conversation_id="g1", message="test", context=_admin_ctx())
    events = [ev async for ev in compiled.astream(init_state)]
    assert len(events) >= 4
    assert init_state.agent_outputs == {"A": 1, "B": 2}
    assert init_state.attempt == 3
    assert "reflect" in init_state.node_history


async def test_phase7_rag_and_hybrid_supervisor_and_reflection_and_streaming() -> None:
    import uuid

    hit = KnowledgeSearchHit(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        chunk_index=0,
        module="quality",
        entity_type="policy",
        entity_id="POL-01",
        title="Fumigation Policy SOP",
        chunk_text="All export grain shipments require methyl bromide or phosphine fumigation.",
        token_count=12,
        similarity_score=0.91,
        lexical_score=0.80,
        combined_score=0.88,
    )
    retriever = _MockKnowledgeRetriever([hit])
    ctx_builder = ContextBuilder(settings=Settings())

    routes: dict[str, Any] = {
        "/internal/ai/metadata": {
            "version": "v-p7",
            "entities": [
                {
                    "name": "Warehouse",
                    "tableName": "warehouses",
                    "primaryKeys": ["id"],
                    "displayFields": ["name"],
                    "searchFields": ["name"],
                    "statusFields": ["status"],
                    "ownerFields": [],
                    "foreignKeys": [],
                    "enums": {"status": ["ACTIVE"]},
                    "columns": [],
                    "crudCapabilities": ["READ"],
                }
            ],
            "relationships": [],
            "endpoints": [
                {
                    "method": "GET",
                    "path": "/warehouses",
                    "controller": "WarehouseController",
                    "moduleName": "WarehouseModule",
                    "handler": "findAll",
                    "permissions": [],
                    "crudAction": "READ",
                    "isCollectionGet": True,
                    "pathParams": [],
                    "entityName": "Warehouse",
                }
            ],
        },
        "/internal/ai/metadata/version": {"version": "v-p7"},
        "/shipments": {
            "data": [{"id": 5, "businessReference": "REF-000005", "status": "Pending"}],
            "total": 1,
        },
        "/warehouses": {
            "data": [{"id": 88, "name": "Kandla Warehouse", "status": "ACTIVE"}],
            "total": 1,
        },
    }
    nestjs = _MockNestJsClient(routes)
    registry = ErpMetadataRegistry(nestjs)  # type: ignore[arg-type]
    tm = ToolManager(settings=Settings(), nestjs_client=nestjs, auto_discover=True)  # type: ignore[arg-type]
    llm = _MockLLMRouter(text="Combined SOP + Live ERP answer grounded cleanly.")
    mem_store = ConversationAgentMemoryStore()

    orch = ERPAgentOrchestrator(
        tool_manager=tm,
        nestjs_client=nestjs,  # type: ignore[arg-type]
        llm_router=llm,  # type: ignore[arg-type]
        agent_memory=mem_store,
        metadata_registry=registry,
        dynamic_engine=DynamicErpIntelligenceEngine(nestjs_client=nestjs, registry=registry),  # type: ignore[arg-type]
        knowledge_retriever=retriever,  # type: ignore[arg-type]
        context_builder=ctx_builder,  # type: ignore[arg-type]
    )

    # 1. Pure RAG query -> Supervisor routes to KnowledgeAgent
    rag_res = await orch.handle_query(
        message="Explain the fumigation policy according to indexed documents",
        conversation_id="conv-p7",
        context=_admin_ctx(),
    )
    assert rag_res is not None
    assert "Combined SOP" in rag_res.response_text
    rag_trace = orch.get_explainability_trace("conv-p7")
    assert rag_trace is not None
    assert "KnowledgeAgent" in rag_trace.agents_invoked
    assert rag_trace.rag_hits == 1
    assert "knowledge_retrieval" in rag_trace.node_history

    # 2. Hybrid query -> KnowledgeAgent + ERPAgent run in parallel!
    hyb_res = await orch.handle_query(
        message="Compare pending shipments against indexed fumigation policy documents",
        conversation_id="conv-p7-hyb",
        context=_admin_ctx(),
    )
    assert hyb_res is not None
    hyb_trace = orch.get_explainability_trace("conv-p7-hyb")
    assert hyb_trace is not None
    assert "KnowledgeAgent" in hyb_trace.agents_invoked
    assert "ERPAgent" in hyb_trace.agents_invoked
    assert hyb_trace.rag_hits == 1 and hyb_trace.records_returned >= 1

    # 3. Reflection loop: ERP query with empty data + "explain ... how" broadens to RAG
    empty_nestjs = _MockNestJsClient(
        {
            "/internal/ai/metadata": routes["/internal/ai/metadata"],
            "/shipments": {"data": [], "total": 0},
        }
    )
    empty_tm = ToolManager(
        settings=Settings(),
        nestjs_client=empty_nestjs,  # type: ignore[arg-type]
        auto_discover=True,
    )
    refl_orch = ERPAgentOrchestrator(
        tool_manager=empty_tm,
        nestjs_client=empty_nestjs,  # type: ignore[arg-type]
        llm_router=llm,  # type: ignore[arg-type]
        agent_memory=mem_store,
        knowledge_retriever=retriever,  # type: ignore[arg-type]
        context_builder=ctx_builder,  # type: ignore[arg-type]
    )
    refl_res = await refl_orch.handle_query(
        message="Explain how pending shipments work when records are missing",
        conversation_id="conv-refl",
        context=_admin_ctx(),
    )
    assert refl_res is not None
    refl_trace = refl_orch.get_explainability_trace("conv-refl")
    assert refl_trace is not None
    assert "ReasoningAgent" in refl_trace.agents_invoked

    # 4. Extended Memory: warehouse + last_searches + user_preferences + streaming
    chunks = []
    stream_iter = await orch.stream_query(
        message="Show warehouses",
        conversation_id="conv-wh-mem",
        context=_admin_ctx(),
    )
    assert stream_iter is not None
    async for ch in stream_iter:
        chunks.append(ch.text)
    assert "Kandla Warehouse" in "".join(chunks)

    mem_after = await mem_store.get("conv-wh-mem")
    assert mem_after.last_warehouse is not None
    assert mem_after.last_warehouse["name"] == "Kandla Warehouse"
    assert len(mem_after.last_searches) >= 1
    await mem_store.update_preferences("conv-wh-mem", {"preferred_chart": "pie"})
    mem_prefs = await mem_store.get("conv-wh-mem")
    assert mem_prefs.user_preferences["preferred_chart"] == "pie"


async def test_phase7_agents_observability_api_and_single_orchestrator(
    test_settings: Settings,
) -> None:
    app = create_app(test_settings)
    async with app.router.lifespan_context(app):
        container: ServiceContainer = app.state.container
        assert isinstance(container.erp_agent, ERPAgentOrchestrator)
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            resp = await client.get("/api/v1/erp/agents", headers=TEST_HEADERS)
            assert resp.status_code == 200
            body = resp.json()
            assert body["orchestrator"] == "ERPAgentOrchestrator"
            assert body["supervisor"] == "SupervisorAgent"
            agent_names = [a["name"] for a in body["agents"]]
            assert agent_names == [
                "PlanningAgent",
                "ERPAgent",
                "KnowledgeAgent",
                "SearchAgent",
                "ReasoningAgent",
                "ReportingAgent",
            ]
            assert body["workflow_nodes"] == [
                "memory",
                "planner",
                "knowledge_retrieval",
                "tool_selection",
                "parallel_executor",
                "reflection",
                "validation",
                "formatter",
            ]


async def test_phase5_llm_tool_plan_invalid_json_gracefully_falls_back() -> None:
    tm = ToolManager(settings=Settings(), nestjs_client=_MockNestJsClient(), auto_discover=True)  # type: ignore[arg-type]
    selector = IntelligentToolSelector(
        tool_manager=tm,
        llm_router=_MockLLMRouter(json_plan="not-valid-json"),  # type: ignore[arg-type]
    )
    planned, ranked = await selector.plan_chain_with_llm(
        "Show active sales contracts", allow_llm=True
    )
    assert ranked and planned
    assert planned[0].tool_name == "search_sales_contract"


def test_phase5_tool_ranking_ignores_mock_diagnostics_in_erp_selection() -> None:
    tm = ToolManager(settings=Settings(), nestjs_client=_MockNestJsClient(), auto_discover=True)  # type: ignore[arg-type]
    selector = IntelligentToolSelector(tool_manager=tm)
    ranked = selector.rank_tools("ping health system time summary", limit=10)
    assert all("mock" not in c.tool_name for c in ranked)


async def test_phase6_langgraph_max_steps_prevents_infinite_cycle() -> None:
    graph: StateGraph[AgentWorkflowState] = StateGraph()

    async def spin(state: AgentWorkflowState) -> None:
        state.attempt += 1

    graph.add_node("spin", spin)
    graph.set_entry_point("spin")
    graph.add_edge("spin", "spin")
    compiled = graph.compile(max_steps=4)

    st = AgentWorkflowState(conversation_id="loop", message="spin", context=_admin_ctx())
    await compiled.ainvoke(st)
    assert st.attempt == 4
    assert len(st.node_history) == 4


def test_phase7_supervisor_mode_classification_erp_rag_hybrid_general() -> None:
    tm = ToolManager(settings=Settings(), nestjs_client=_MockNestJsClient(), auto_discover=True)  # type: ignore[arg-type]
    nestjs = _MockNestJsClient()
    reg = ErpMetadataRegistry(nestjs)  # type: ignore[arg-type]
    orch = ERPAgentOrchestrator(
        tool_manager=tm,
        nestjs_client=nestjs,  # type: ignore[arg-type]
        llm_router=_MockLLMRouter(),  # type: ignore[arg-type]
        metadata_registry=reg,
    )
    sup = orch.supervisor

    from app.agent.intent_detector import detect_intent_and_entities

    s_rag = AgentWorkflowState(
        conversation_id="c1", message="Explain the fumigation policy SOP", context=_admin_ctx()
    )
    s_rag.detected_intent = detect_intent_and_entities(s_rag.message)
    assert sup.decide_execution_mode(s_rag) == "rag"

    s_hyb = AgentWorkflowState(
        conversation_id="c2",
        message="Check pending shipments against contract terms policy",
        context=_admin_ctx(),
    )
    s_hyb.detected_intent = detect_intent_and_entities(s_hyb.message)
    assert sup.decide_execution_mode(s_hyb) == "hybrid"

    s_erp = AgentWorkflowState(
        conversation_id="c3", message="Show pending shipments", context=_admin_ctx()
    )
    s_erp.detected_intent = detect_intent_and_entities(s_erp.message)
    assert sup.decide_execution_mode(s_erp) == "erp"

    s_gen = AgentWorkflowState(
        conversation_id="c4", message="Hello, how are you?", context=_admin_ctx()
    )
    s_gen.detected_intent = detect_intent_and_entities(s_gen.message)
    assert sup.decide_execution_mode(s_gen) == "general"


async def test_phase7_automatic_future_modules_quality_insurance_production() -> None:
    snapshot = {
        "version": "v-future",
        "entities": [
            {
                "name": "QualityInspection",
                "tableName": "quality_inspections",
                "primaryKeys": ["id"],
                "displayFields": ["batchNo"],
                "searchFields": ["batchNo"],
                "statusFields": ["status"],
                "ownerFields": [],
                "foreignKeys": [],
                "enums": {"status": ["PASSED", "FAILED"]},
                "columns": [],
                "crudCapabilities": ["APPROVE", "READ"],
            },
            {
                "name": "ProductionBatch",
                "tableName": "production_batches",
                "primaryKeys": ["id"],
                "displayFields": ["code"],
                "searchFields": ["code"],
                "statusFields": ["status"],
                "ownerFields": [],
                "foreignKeys": [],
                "enums": {"status": ["RUNNING", "COMPLETED"]},
                "columns": [],
                "crudCapabilities": ["CREATE", "READ"],
            },
        ],
        "relationships": [],
        "endpoints": [
            {
                "method": "GET",
                "path": "/quality-inspections",
                "controller": "QualityController",
                "moduleName": "QualityModule",
                "handler": "findAll",
                "permissions": [],
                "crudAction": "READ",
                "isCollectionGet": True,
                "pathParams": [],
                "entityName": "QualityInspection",
            },
            {
                "method": "GET",
                "path": "/production-batches",
                "controller": "ProductionController",
                "moduleName": "ProductionModule",
                "handler": "findAll",
                "permissions": [],
                "crudAction": "READ",
                "isCollectionGet": True,
                "pathParams": [],
                "entityName": "ProductionBatch",
            },
        ],
    }
    routes = {
        "/internal/ai/metadata": snapshot,
        "/quality-inspections": {
            "data": [{"id": 1, "batchNo": "QC-900", "status": "PASSED"}],
            "total": 1,
        },
        "/production-batches": {
            "data": [{"id": 2, "code": "PROD-10", "status": "RUNNING"}],
            "total": 1,
        },
    }
    nestjs = _MockNestJsClient(routes)
    reg = ErpMetadataRegistry(nestjs)  # type: ignore[arg-type]
    tm = ToolManager(settings=Settings(), nestjs_client=nestjs, auto_discover=True)  # type: ignore[arg-type]
    orch = ERPAgentOrchestrator(
        tool_manager=tm,
        nestjs_client=nestjs,  # type: ignore[arg-type]
        llm_router=_MockLLMRouter(),  # type: ignore[arg-type]
        metadata_registry=reg,
        dynamic_engine=DynamicErpIntelligenceEngine(nestjs_client=nestjs, registry=reg),  # type: ignore[arg-type]
    )

    r_qc = await orch.handle_query(
        message="Show quality inspections", conversation_id="fut-1", context=_admin_ctx()
    )
    assert r_qc is not None and "QC-900" in r_qc.response_text

    r_prod = await orch.handle_query(
        message="Production batch pie chart", conversation_id="fut-2", context=_admin_ctx()
    )
    assert r_prod is not None and '"datasets"' in r_prod.response_text


async def test_phase8_memory_references_and_searches_history_bounded() -> None:
    store = ConversationAgentMemoryStore()
    for i in range(15):
        await store.update_from_records(
            "mem-bounded",
            tool_name=f"tool_{i}",
            module="shipments",
            records=[{"id": i, "businessReference": f"REF-{i:06d}"}],
            total=1,
            filters={"status": "Pending"},
            query=f"query {i}",
        )
    mem = await store.get("mem-bounded")
    assert len(mem.last_searches) == 10
    assert len(mem.last_references) == 15
    assert mem.last_ref == "REF-000014"


async def test_phase5_selector_authorization_error_does_not_retry_blindly() -> None:
    class _RestrictedTool(BaseTool[_DummyInput, _DummyOutput]):
        name = "admin_restricted_tool"
        description = "Admin restricted operation"
        category = "admin"
        input_schema = _DummyInput
        output_schema = _DummyOutput
        permission_level = PermissionLevel.ADMIN
        is_mock = False

        async def execute(
            self, input_data: _DummyInput, context: ToolExecutionContext
        ) -> _DummyOutput:
            return _DummyOutput(items=[], total=0)

    tm = ToolManager(settings=Settings(), nestjs_client=_MockNestJsClient(), auto_discover=False)  # type: ignore[arg-type]
    tm.registry.register(_RestrictedTool())
    selector = IntelligentToolSelector(tool_manager=tm)

    viewer_ctx = ToolExecutionContext(
        user_id=99, role_name="viewer", permission_levels={PermissionLevel.READ}
    )
    rec = await selector.execute_with_retry_and_fallback(
        PlannedToolCall(tool_name="admin_restricted_tool", max_retries=3),
        context=viewer_ctx,
    )
    assert rec.status == ToolResultStatus.AUTHORIZATION_ERROR.value
    assert rec.attempts == 1


async def test_phase6_chat_stream_endpoint_emits_sse_via_workflow(test_settings: Settings) -> None:
    app = create_app(test_settings)
    async with app.router.lifespan_context(app):
        mock_shipments = _MockNestJsClient(
            {
                "/shipments/stats": {
                    "total": 96,
                    "pendingCount": 71,
                    "executedCount": 25,
                }
            }
        )
        app.state.container.erp_agent._nestjs = mock_shipments  # type: ignore[assignment]
        app.state.container.erp_agent._analytics._nestjs = mock_shipments  # type: ignore[assignment]
        app.state.container.erp_agent._dynamic._nestjs = mock_shipments  # type: ignore[assignment]
        app.state.container.erp_agent._registry._nestjs = mock_shipments  # type: ignore[assignment]
        for t in app.state.container.tool_manager.registry.list_tools():
            if hasattr(t, "_nestjs"):
                t._nestjs = mock_shipments  # type: ignore[attr-defined]
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            res = await client.post(
                "/api/v1/chat/stream",
                headers=TEST_HEADERS,
                json={"message": "Shipment count"},
            )
            assert res.status_code == 200
            assert "event: done" in res.text
            assert "96" in res.text
