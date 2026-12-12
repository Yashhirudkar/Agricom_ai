"""Production Tests for Phase 5 (Intelligent Tool Calling) & Phase 6 (LangGraph Agentic AI)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from app.agent.memory import ConversationAgentMemoryStore
from app.agent.orchestrator import ERPAgentOrchestrator
from app.config.settings import Settings
from app.erp_engine.dynamic_planner import DynamicErpIntelligenceEngine
from app.erp_engine.metadata_client import ErpMetadataRegistry
from app.graph.checkpoint import InMemoryGraphCheckpointer
from app.graph.engine import END, StateGraph
from app.graph.state import AgentWorkflowState
from app.llm.models import LLMGenerationResponse
from app.main import create_app
from app.models.schemas.chat import TokenUsage
from app.tools.base import BaseTool
from app.tools.intelligent_selector import IntelligentToolSelector, PlannedToolCall
from app.tools.manager import ToolManager
from app.tools.models import ToolResultStatus
from app.tools.permissions import (
    PermissionLevel,
    ToolExecutionContext,
    resolve_permission_levels_for_role,
)
from httpx import ASGITransport, AsyncClient
from pydantic import BaseModel

TEST_HEADERS = {"X-API-Key": "test-api-key-123"}


def _admin_ctx(company_id: int | None = 1) -> ToolExecutionContext:
    return ToolExecutionContext(
        company_id=company_id,
        user_id=1,
        role_name="super_admin",
        is_super_admin=True,
        permission_levels=resolve_permission_levels_for_role("super_admin"),
        granted_permissions={"*"},
        correlation_id="test-phase56",
    )


class _FakeLLMRouter:
    def __init__(self, reply: str = "Verified grounded ERP summary.") -> None:
        self.reply = reply
        self.active_provider = "gemini"
        self.active_model = "gemini-2.5-flash"

    async def generate(
        self, req: Any, preferred_provider: str | None = None
    ) -> LLMGenerationResponse:
        del req, preferred_provider
        return LLMGenerationResponse(
            text=self.reply,
            provider="gemini",
            model="gemini-2.5-flash",
            usage=TokenUsage(prompt_tokens=15, response_tokens=8, total_tokens=23),
        )


class _RichMockNestJsClient:
    def __init__(self, routes: dict[str, Any]) -> None:
        self._routes = routes
        self.calls: list[tuple[str, str, dict[str, Any] | None]] = []

    async def request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        del json, kwargs
        self.calls.append((method.upper(), path, dict(params or {})))
        val = self._routes.get(path)
        if callable(val):
            return val(params or {})
        return val if val is not None else {"data": [], "total": 0}

    async def get(
        self, path: str, *, params: dict[str, Any] | None = None, **kwargs: Any
    ) -> Any:
        return await self.request("GET", path, params=params, **kwargs)


async def test_dynamic_metadata_tool_discovery_and_execution() -> None:
    routes = {
        "/internal/ai/metadata": {
            "version": "v-dyn-1",
            "entities": [
                {
                    "name": "MarineInsurancePolicy",
                    "tableName": "marine_insurance_policies",
                    "primaryKeys": ["id"],
                    "displayFields": ["policyNumber", "provider"],
                    "searchFields": ["policyNumber", "status"],
                    "statusFields": ["status"],
                    "ownerFields": [],
                    "foreignKeys": [],
                    "enums": {"status": ["ACTIVE", "EXPIRED"]},
                    "columns": [],
                    "crudCapabilities": ["READ", "DELETE"],
                }
            ],
            "relationships": [],
            "endpoints": [
                {
                    "method": "GET",
                    "path": "/insurance-policies",
                    "controller": "InsuranceController",
                    "moduleName": "InsuranceModule",
                    "handler": "findAll",
                    "permissions": [],
                    "crudAction": "READ",
                    "isCollectionGet": True,
                    "pathParams": [],
                    "entityName": "MarineInsurancePolicy",
                },
                {
                    "method": "DELETE",
                    "path": "/insurance-policies/:id",
                    "controller": "InsuranceController",
                    "moduleName": "InsuranceModule",
                    "handler": "remove",
                    "permissions": ["insurance.delete"],
                    "crudAction": "DELETE",
                    "isCollectionGet": False,
                    "pathParams": ["id"],
                    "entityName": "MarineInsurancePolicy",
                },
            ],
        },
        "/insurance-policies": {
            "data": [{"id": 91, "policyNumber": "POL-91", "status": "ACTIVE"}],
            "total": 1,
        },
    }
    nestjs = _RichMockNestJsClient(routes)
    registry = ErpMetadataRegistry(nestjs)  # type: ignore[arg-type]
    tm = ToolManager(settings=Settings(), nestjs_client=nestjs, auto_discover=False)  # type: ignore[arg-type]
    registry.register_refresh_hook(tm.sync_metadata_tools)

    await registry.refresh(context=_admin_ctx(), force_backend=True)
    assert tm.registry.has("erp_get_insurance_policies")
    assert tm.registry.has("erp_delete_insurance_policies_by_id")

    del_meta = tm.registry.get_metadata("erp_delete_insurance_policies_by_id")[0]
    assert del_meta.requires_approval is True
    assert del_meta.permission_level == PermissionLevel.ADMIN

    res = await tm.execute_tool("erp_get_insurance_policies", {}, context=_admin_ctx())
    assert res.status == ToolResultStatus.SUCCESS
    assert res.data["items"][0]["policyNumber"] == "POL-91"


async def test_phase5_dag_parallel_dependent_conditional_chaining_cache_confidence() -> None:
    class _ShipIn(BaseModel):
        id: int

    class _ContractIn(BaseModel):
        contract_id: int

    class _EmptyIn(BaseModel):
        query: str = ""

    class _Out(BaseModel):
        items: list[dict[str, Any]] = []
        salesContractId: int | None = None
        buyerId: int | None = None

    call_counts = {"ship": 0, "contract": 0, "invoice": 0}

    class _ShipTool(BaseTool[_ShipIn, _Out]):
        name = "test_get_shipment"
        description = "Read shipment"
        category = "shipments"
        permission_level = PermissionLevel.READ
        input_schema = _ShipIn
        output_schema = _Out
        is_mock = False

        async def execute(self, input_data: _ShipIn, context: ToolExecutionContext) -> _Out:
            call_counts["ship"] += 1
            return _Out(salesContractId=501, buyerId=701, items=[{"id": input_data.id}])

    class _ContractTool(BaseTool[_ContractIn, _Out]):
        name = "test_get_contract"
        description = "Read contract"
        category = "contracts"
        permission_level = PermissionLevel.READ
        input_schema = _ContractIn
        output_schema = _Out
        is_mock = False

        async def execute(self, input_data: _ContractIn, context: ToolExecutionContext) -> _Out:
            call_counts["contract"] += 1
            return _Out(items=[{"id": input_data.contract_id, "number": "SC-501"}])

    class _EmptyTool(BaseTool[_EmptyIn, _Out]):
        name = "test_empty_tool"
        description = "Returns empty"
        category = "invoices"
        permission_level = PermissionLevel.READ
        input_schema = _EmptyIn
        output_schema = _Out
        is_mock = False

        async def execute(self, input_data: _EmptyIn, context: ToolExecutionContext) -> _Out:
            call_counts["invoice"] += 1
            return _Out(items=[])

    tm = ToolManager(
        settings=Settings(),
        nestjs_client=_RichMockNestJsClient({}),  # type: ignore[arg-type]
        auto_discover=False,
    )
    tm.registry.register(_ShipTool())
    tm.registry.register(_ContractTool())
    tm.registry.register(_EmptyTool())

    selector = IntelligentToolSelector(tool_manager=tm, cache_ttl_seconds=30.0)
    dag = [
        PlannedToolCall(step_id="s1", tool_name="test_get_shipment", arguments={"id": 25}),
        PlannedToolCall(
            step_id="s2_contract",
            tool_name="test_get_contract",
            depends_on=["s1"],
            arg_mappings={"contract_id": "{{s1.salesContractId}}"},
            condition="if_parent_ok",
        ),
        PlannedToolCall(
            step_id="s2_empty",
            tool_name="test_empty_tool",
            depends_on=["s1"],
            arguments={"query": "REF-25"},
        ),
        PlannedToolCall(
            step_id="s3_conditional_skip",
            tool_name="test_get_contract",
            depends_on=["s2_empty"],
            arguments={"contract_id": 999},
            condition="if_non_empty",
        ),
    ]

    records, summary = await selector.execute_plan_dag(dag, context=_admin_ctx())
    assert len(records) == 4
    by_id = {r.step_id: r for r in records}
    assert by_id["s2_contract"].arguments["contract_id"] == 501
    assert by_id["s2_contract"].status == "success"
    assert by_id["s3_conditional_skip"].status == "failure"
    assert summary.succeeded_calls == 3
    assert summary.has_sufficient_evidence is True

    # Re-running read call hits short-TTL cache (zero extra tool executions)
    records_cached, summary_cached = await selector.execute_plan_dag(
        [PlannedToolCall(step_id="s1_repeat", tool_name="test_get_shipment", arguments={"id": 25})],
        context=_admin_ctx(),
    )
    assert call_counts["ship"] == 1
    assert records_cached[0].cache_hit is True
    assert summary_cached.cache_hits == 1


async def test_phase6_langgraph_checkpointing_crash_recovery_and_resume() -> None:
    graph: StateGraph[AgentWorkflowState] = StateGraph()
    crash_flag = {"fail": True}

    async def node_a(state: AgentWorkflowState) -> None:
        state.tools_executed.append("node_a")

    async def node_b(state: AgentWorkflowState) -> None:
        if crash_flag["fail"]:
            raise RuntimeError("Simulated crash on node_b")
        state.tools_executed.append("node_b")
        state.response_text = "Recovered cleanly"
        state.handled_as_erp = True

    graph.add_node("node_a", node_a)
    graph.add_node("node_b", node_b)
    graph.set_entry_point("node_a")
    graph.add_edge("node_a", "node_b")
    graph.add_edge("node_b", END)
    compiled = graph.compile()

    cp = InMemoryGraphCheckpointer()
    init = AgentWorkflowState(conversation_id="crash-1", message="run", context=_admin_ctx())

    try:
        await compiled.ainvoke(init, checkpointer=cp, thread_id="crash-1")
        raise AssertionError("Expected simulated crash")
    except RuntimeError:
        pass

    latest = await cp.get_latest("crash-1")
    assert latest is not None
    assert latest.status == "failed"
    assert latest.last_node == "node_b"
    assert latest.next_node == "node_b"

    # Heal condition and resume from failed node_b without re-running node_a!
    crash_flag["fail"] = False
    resumed = await compiled.aresume(checkpointer=cp, thread_id="crash-1")
    assert resumed.response_text == "Recovered cleanly"
    assert resumed.tools_executed == ["node_a", "node_b"]


async def test_phase6_human_approval_gate_and_realtime_sse_streaming(
    test_settings: Settings,
) -> None:
    app = create_app(test_settings)
    routes = {
        "/shipments": {
            "data": [{"id": 25, "businessReference": "REF-000025", "status": "Pending"}],
            "total": 1,
        }
    }
    nestjs = _RichMockNestJsClient(routes)
    async with app.router.lifespan_context(app):
        container = app.state.container
        tm = ToolManager(
            settings=test_settings,
            nestjs_client=nestjs,  # type: ignore[arg-type]
            auto_discover=True,
        )
        orch = ERPAgentOrchestrator(
            tool_manager=tm,
            nestjs_client=nestjs,  # type: ignore[arg-type]
            llm_router=_FakeLLMRouter("Grounded live pending shipments summary."),  # type: ignore[arg-type]
            agent_memory=ConversationAgentMemoryStore(),
        )
        container.erp_agent = orch
        container.chat_service._erp_agent = orch

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            # 1. Destructive command triggers human approval gate & saves checkpoint
            paused = await client.post(
                "/api/v1/chat",
                headers=TEST_HEADERS,
                json={"message": "Delete contract SC-00045"},
            )
            assert paused.status_code == 200
            p_body = paused.json()
            conv_id = p_body["conversation_id"]
            assert p_body["approval_status"] == "pending"
            assert p_body["checkpoint_id"] is not None
            assert p_body["pending_action"]["action_type"] == "write_confirmation"

            # Inspect checkpoint thread history API
            hist_resp = await client.get(f"/api/v1/chat/threads/{conv_id}", headers=TEST_HEADERS)
            assert hist_resp.status_code == 200
            assert hist_resp.json()["count"] >= 2

            # Reject decision cancels cleanly
            rej = await client.post(
                "/api/v1/chat/approval",
                headers=TEST_HEADERS,
                json={"conversation_id": conv_id, "approved": False, "reviewer": "admin"},
            )
            assert rej.status_code == 200
            assert "cancelled" in rej.json()["response"].lower()

            # 2. Granular SSE streaming emits step, retrieved_data, thinking, delta, done
            sse = await client.post(
                "/api/v1/chat/stream",
                headers=TEST_HEADERS,
                json={"message": "Show pending shipments"},
            )
            assert sse.status_code == 200
            events: list[tuple[str, dict[str, Any]]] = []
            for blk in sse.text.strip().split("\n\n"):
                if not blk.strip():
                    continue
                lines = blk.splitlines()
                ev_t = lines[0].replace("event: ", "", 1)
                ev_d = json.loads(lines[1].replace("data: ", "", 1))
                events.append((ev_t, ev_d))
            ev_names = [e for e, _ in events]
            assert "start" in ev_names
            assert "step" in ev_names
            assert "retrieved_data" in ev_names
            assert "thinking" in ev_names
            assert "delta" in ev_names
            assert ev_names[-1] == "done"
            done_payload = events[-1][1]
            assert done_payload["checkpoint_id"] is not None
            assert done_payload["self_reflection"]["enough_info"] is True


@dataclass
class _MockRouterForWorkflow:
    async def generate(
        self, req: Any, preferred_provider: str | None = None
    ) -> LLMGenerationResponse:
        del preferred_provider
        txt = req.messages[-1].content
        marker = "LIVE_ERP_DATA (format accurately, do not add any external data):\n"
        summary = txt.split(marker, 1)[1][:300] if marker in txt else txt[:200]
        return LLMGenerationResponse(
            text=f"Grounded: {summary}",
            provider="gemini",
            model="gemini-2.5-flash",
            usage=TokenUsage(prompt_tokens=10, response_tokens=5, total_tokens=15),
        )


async def test_all_4_success_criteria_multi_turn_conversations() -> None:
    routes: dict[str, Any] = {
        "/shipments": lambda p: (
            {
                "data": [
                    {
                        "id": 101,
                        "businessReference": "REF-000021",
                        "status": "Pending",
                        "timelineStatus": "Overdue",
                        "etd": "2026-11-01",
                        "eta": "2026-11-20",
                        "delayReason": "Port congestion at Mundra",
                        "destination": "Dubai",
                        "quantity": 500,
                        "buyer": {"entityName": "Veles Agro"},
                        "salesContractId": 201,
                    },
                    {
                        "id": 102,
                        "businessReference": "REF-000022",
                        "status": "Pending",
                        "destination": "Dubai",
                        "quantity": 250,
                        "buyer": {"entityName": "First Global"},
                        "salesContractId": 202,
                    },
                ],
                "total": 2,
            }
        ),
        "/shipments/101": {
            "id": 101,
            "businessReference": "REF-000021",
            "status": "Pending",
            "timelineStatus": "Overdue",
            "etd": "2026-11-01",
            "eta": "2026-11-20",
            "delayReason": "Port congestion at Mundra",
            "destination": "Dubai",
            "quantity": 500,
            "buyer": {"entityName": "Veles Agro"},
            "salesContractId": 201,
            "noOfContainers": 20,
        },
        "/shipments/101/stuffing-execution": [
            {"id": 1, "containerNumber": "MSKU9988776", "netWeight": 25.0}
        ],
        "/purchase-contracts": lambda p: {
            "data": [
                {
                    "id": 301,
                    "businessReference": "REF-000021",
                    "contractNumber": "PC-00301",
                    "seller": {"entityName": "Prairie Farms"},
                }
            ],
            "total": 1,
        },
        "/purchase-contracts/301": {
            "id": 301,
            "businessReference": "REF-000021",
            "contractNumber": "PC-00301",
            "seller": {"entityName": "Prairie Farms"},
        },
        "/export-invoices": {
            "data": [
                {
                    "id": 401,
                    "invoiceNumber": "INV-00401",
                    "businessReference": "REF-000021",
                }
            ],
            "total": 1,
        },
        "/packing-lists": {
            "data": [
                {
                    "id": 501,
                    "packingListNo": "PL-00501",
                    "businessReference": "REF-000021",
                }
            ],
            "total": 1,
        },
        "/logistics/quotes": {
            "data": [
                {
                    "id": 601,
                    "quoteNumber": "FQ-601",
                    "businessReference": "REF-000021",
                    "rateUsd": 1450,
                }
            ],
            "total": 1,
        },
        "/sales-contracts": lambda p: {
            "data": [
                sc
                for sc in [
                    {
                        "id": 201,
                        "contractNumber": "SC-00201",
                        "businessReference": "REF-000021",
                        "contractDate": "2026-02-10",
                        "quantity": 500,
                        "totalValue": 250000,
                        "destination": "Dubai",
                        "buyerId": 10,
                        "buyer": {"id": 10, "entityName": "Veles Agro"},
                        "items": [
                            {
                                "product": {"name": "Sunflower Seed"},
                                "quantity": 500,
                                "price": 500,
                            }
                        ],
                    },
                    {
                        "id": 202,
                        "contractNumber": "SC-00202",
                        "businessReference": "REF-000022",
                        "contractDate": "2026-05-15",
                        "quantity": 250,
                        "totalValue": 125000,
                        "destination": "Dubai",
                        "buyerId": 10,
                        "buyer": {"id": 10, "entityName": "Veles Agro"},
                        "items": [
                            {
                                "product": {"name": "Sunflower Seed"},
                                "quantity": 250,
                                "price": 500,
                            }
                        ],
                    },
                    {
                        "id": 203,
                        "contractNumber": "SC-00203",
                        "businessReference": "REF-000023",
                        "contractDate": "2026-08-20",
                        "quantity": 800,
                        "totalValue": 400000,
                        "destination": "Dubai",
                        "buyerId": 20,
                        "buyer": {"id": 20, "entityName": "First Global"},
                        "items": [{"product": {"name": "Wheat"}, "quantity": 800, "price": 500}],
                    },
                ]
                if (
                    (p.get("buyerId") or p.get("partnerId") or p.get("customerId")) is None
                    or int(sc["buyerId"])
                    == int(p.get("buyerId") or p.get("partnerId") or p.get("customerId"))
                )
            ],
            "total": (
                2
                if (p.get("buyerId") or p.get("partnerId") or p.get("customerId")) is not None
                else 3
            ),
        },
        "/sales-contracts/201": {
            "id": 201,
            "contractNumber": "SC-00201",
            "businessReference": "REF-000021",
            "quantity": 500,
            "buyer": {"id": 10, "entityName": "Veles Agro"},
        },
        "/masters/partner-roles/options": {
            "data": [{"id": 2, "name": "Customer"}],
            "total": 1,
        },
        "/masters/partners": lambda p: {
            "data": [{"id": 10, "entityName": "Veles Agro"}],
            "total": 1,
        },
    }
    nestjs = _RichMockNestJsClient(routes)
    registry = ErpMetadataRegistry(nestjs)  # type: ignore[arg-type]
    orch = ERPAgentOrchestrator(
        tool_manager=ToolManager(settings=Settings(), nestjs_client=nestjs, auto_discover=True),  # type: ignore[arg-type]
        nestjs_client=nestjs,  # type: ignore[arg-type]
        llm_router=_MockRouterForWorkflow(),  # type: ignore[arg-type]
        agent_memory=ConversationAgentMemoryStore(),
        metadata_registry=registry,
        dynamic_engine=DynamicErpIntelligenceEngine(nestjs_client=nestjs, registry=registry),  # type: ignore[arg-type]
    )

    # Workflow 1: Shipments -> REFs -> Open -> Customer/Supplier/Inv/PL/Freight/Container/Timeline
    c1 = "wf1"
    for msg, expected in [
        ("Show pending shipments", "REF-000021"),
        ("Only REF numbers", "REF-000021\nREF-000022"),
        ("Open first one", "REF-000021"),
        ("Customer?", "Veles Agro"),
        ("Supplier?", "Prairie Farms"),
        ("Invoice?", "INV-00401"),
        ("Packing List?", "PL-00501"),
        ("Freight?", "FQ-601"),
        ("Container?", "MSKU9988776"),
        ("Timeline?", "2026-11-01"),
        ("Explain delays.", "Port congestion at Mundra"),
    ]:
        res = await orch.handle_query(message=msg, conversation_id=c1, context=_admin_ctx())
        assert res is not None, f"Failed turn: {msg}"
        if "REF-000021" in expected and "Summary" in res.response_text:
            trace = orch.get_explainability_trace(c1)
            assert trace is not None and trace.records_returned >= 1
        else:
            assert expected in res.response_text, f"Turn '{msg}' gave: {res.response_text}"

    # Workflow 2: Veles contracts -> Highest qty -> Open it -> Shipment -> Invoice -> Compare
    c2 = "wf2"
    r_veles = await orch.handle_query(
        message="Show all contracts of Veles", conversation_id=c2, context=_admin_ctx()
    )
    assert r_veles is not None
    r_high = await orch.handle_query(
        message="Which one has highest quantity?", conversation_id=c2, context=_admin_ctx()
    )
    assert r_high is not None and "500 MT" in r_high.response_text
    r_open = await orch.handle_query(message="Open it.", conversation_id=c2, context=_admin_ctx())
    assert r_open is not None
    r_ship = await orch.handle_query(
        message="Show shipment.", conversation_id=c2, context=_admin_ctx()
    )
    assert r_ship is not None
    r_inv = await orch.handle_query(
        message="Show invoice.", conversation_id=c2, context=_admin_ctx()
    )
    assert r_inv is not None
    r_cmp = await orch.handle_query(
        message="Compare with last shipment.", conversation_id=c2, context=_admin_ctx()
    )
    assert r_cmp is not None and "Shipment Comparison" in r_cmp.response_text

    # Workflow 3: Most sunflower seed -> Yearly trend -> Make chart -> Predict next quarter
    c3 = "wf3"
    r_prod = await orch.handle_query(
        message="Which customer buys the most sunflower seed?",
        conversation_id=c3,
        context=_admin_ctx(),
    )
    assert r_prod is not None
    assert "Veles Agro" in r_prod.response_text and "750 MT" in r_prod.response_text
    r_trend = await orch.handle_query(
        message="Show yearly trend.", conversation_id=c3, context=_admin_ctx()
    )
    assert r_trend is not None and "2026-Q1" in r_trend.response_text
    r_chart = await orch.handle_query(
        message="Make chart.", conversation_id=c3, context=_admin_ctx()
    )
    assert r_chart is not None and '"type": "line"' in r_chart.response_text
    r_pred = await orch.handle_query(
        message="Predict next quarter.", conversation_id=c3, context=_admin_ctx()
    )
    assert r_pred is not None and "Projected" in r_pred.response_text

    # Workflow 4: Causal diagnostic for Dubai exports decreasing
    c4 = "wf4"
    r_why = await orch.handle_query(
        message="Why are exports to Dubai decreasing?",
        conversation_id=c4,
        context=_admin_ctx(),
    )
    assert r_why is not None
    assert "Export Performance Diagnostic: Dubai" in r_why.response_text
    assert "Delayed/Overdue=1" in r_why.response_text
