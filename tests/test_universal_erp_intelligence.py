"""Tests for Universal Self-Learning ERP Intelligence Engine, Leave, and Zero-Hallucination."""

from __future__ import annotations

from typing import Any

from app.agent.memory import ConversationAgentMemoryStore
from app.agent.orchestrator import ERPAgentOrchestrator
from app.config.settings import Settings
from app.erp_engine.dynamic_planner import DynamicErpIntelligenceEngine
from app.erp_engine.fuzzy_resolver import fuzzy_match_score
from app.erp_engine.metadata_client import ErpMetadataRegistry
from app.erp_engine.models import ExplainabilityTrace
from app.erp_engine.validator import ErpResponseValidator
from app.llm.models import LLMGenerationResponse, TokenUsage
from app.tools.manager import ToolManager
from app.tools.permissions import ToolExecutionContext


class _MockRouter:
    def __init__(self, text_override: str | None = None) -> None:
        self.text_override = text_override

    async def generate(
        self, req: Any, preferred_provider: str | None = None
    ) -> LLMGenerationResponse:
        return LLMGenerationResponse(
            text=self.text_override or "Formatted live ERP data cleanly.",
            provider="gemini",
            model="gemini-2.5-flash",
            usage=TokenUsage(prompt_tokens=10, response_tokens=10, total_tokens=20),
        )


class _MockNestJsClient:
    def __init__(self, routes: dict[tuple[str, str], Any]) -> None:
        self._routes = routes
        self.calls: list[tuple[str, dict[str, Any] | None]] = []

    async def get(self, path: str, params: dict[str, Any] | None = None, **kwargs: Any) -> Any:
        self.calls.append((path, params))
        if path in {"/internal/ai/metadata", "/internal/ai/metadata/version"}:
            res = self._routes.get((path, ""))
            return res(params) if callable(res) else res
        page = str((params or {}).get("page") or "")
        if (path, page) in self._routes:
            res = self._routes[(path, page)]
            return res(params) if callable(res) else res
        if (path, "") in self._routes:
            res = self._routes[(path, "")]
            return res(params) if callable(res) else res
        return {"data": [], "total": 0}

    async def post(self, path: str, json_body: dict[str, Any] | None = None, **kwargs: Any) -> Any:
        return {}

    async def put(self, path: str, json_body: dict[str, Any] | None = None, **kwargs: Any) -> Any:
        return {}

    async def delete(self, path: str, params: dict[str, Any] | None = None, **kwargs: Any) -> Any:
        return {}

    async def check_connectivity(self) -> tuple[bool, str | None, float]:
        return True, None, 1.0


def _sample_metadata_snapshot(version: str = "ver1234567890") -> dict[str, Any]:
    return {
        "version": version,
        "generatedAt": "2026-12-11T05:30:00Z",
        "entityCount": 3,
        "endpointCount": 5,
        "relationshipCount": 2,
        "entities": [
            {
                "name": "Employee",
                "tableName": "employees",
                "primaryKeys": ["id"],
                "uniqueKeys": ["employeeCode"],
                "displayFields": ["firstName", "lastName", "employeeCode", "email"],
                "searchFields": ["firstName", "lastName", "email"],
                "statusFields": ["status"],
                "ownerFields": ["companyId", "userId"],
                "foreignKeys": [],
                "enums": {"status": ["ACTIVE", "INACTIVE"]},
                "columns": [{"name": "id", "field": "id", "type": "INTEGER", "primaryKey": True}],
                "crudCapabilities": ["READ"],
            },
            {
                "name": "Warehouse",
                "tableName": "warehouses",
                "primaryKeys": ["id"],
                "uniqueKeys": ["code"],
                "displayFields": ["name", "code"],
                "searchFields": ["name", "city"],
                "statusFields": ["status"],
                "ownerFields": ["managerId", "companyId"],
                "foreignKeys": [
                    {"column": "managerId", "targetTable": "employees", "targetColumn": "id"}
                ],
                "enums": {"status": ["ACTIVE", "MAINTENANCE", "CLOSED"]},
                "columns": [{"name": "id", "field": "id", "type": "INTEGER", "primaryKey": True}],
                "crudCapabilities": ["APPROVE", "CREATE", "EXPORT", "READ", "UPDATE"],
            },
            {
                "name": "LeaveRequest",
                "tableName": "leave_requests",
                "primaryKeys": ["id"],
                "uniqueKeys": [],
                "displayFields": ["reason"],
                "searchFields": ["reason"],
                "statusFields": ["status"],
                "ownerFields": ["employeeId", "companyId"],
                "foreignKeys": [
                    {"column": "employeeId", "targetTable": "employees", "targetColumn": "id"}
                ],
                "enums": {"status": ["PENDING", "APPROVED", "REJECTED"]},
                "columns": [{"name": "id", "field": "id", "type": "INTEGER", "primaryKey": True}],
                "crudCapabilities": ["APPROVE", "CREATE", "READ", "REJECT"],
            },
        ],
        "relationships": [
            {
                "sourceEntity": "Warehouse",
                "targetEntity": "Employee",
                "associationType": "BelongsTo",
                "foreignKey": "managerId",
                "targetKey": "id",
                "alias": "manager",
            },
            {
                "sourceEntity": "LeaveRequest",
                "targetEntity": "Employee",
                "associationType": "BelongsTo",
                "foreignKey": "employeeId",
                "targetKey": "id",
                "alias": "employee",
            },
        ],
        "endpoints": [
            {
                "method": "GET",
                "path": "/warehouses",
                "controller": "WarehouseController",
                "moduleName": "WarehouseModule",
                "handler": "findAll",
                "permissions": ["warehouses:read"],
                "crudAction": "READ",
                "isCollectionGet": True,
                "pathParams": [],
                "entityName": "Warehouse",
            },
            {
                "method": "POST",
                "path": "/warehouses/:id/approve",
                "controller": "WarehouseController",
                "moduleName": "WarehouseModule",
                "handler": "approve",
                "permissions": ["warehouses:approve"],
                "crudAction": "APPROVE",
                "isCollectionGet": False,
                "pathParams": ["id"],
                "entityName": "Warehouse",
            },
            {
                "method": "GET",
                "path": "/employees",
                "controller": "EmployeesController",
                "moduleName": "HrmsModule",
                "handler": "getEmployees",
                "permissions": ["hrms:employees:read"],
                "crudAction": "READ",
                "isCollectionGet": True,
                "pathParams": [],
                "entityName": "Employee",
            },
            {
                "method": "GET",
                "path": "/leave-requests",
                "controller": "LeaveRequestsController",
                "moduleName": "HrmsModule",
                "handler": "getLeaveRequests",
                "permissions": ["hrms:leave:read"],
                "crudAction": "READ",
                "isCollectionGet": True,
                "pathParams": [],
                "entityName": "LeaveRequest",
            },
        ],
    }


def _ctx() -> ToolExecutionContext:
    return ToolExecutionContext(
        user_id=None,
        role_name="super_admin",
        company_id=None,
        correlation_id="test-univ-001",
    )


def test_fuzzy_and_phonetic_matching() -> None:
    assert fuzzy_match_score("Pallvi", "PALLAVI KHANDAIT BHAKTE") >= 0.72
    assert fuzzy_match_score("Pallavi Bhakte", "PALLAVI KHANDAIT BHAKTE") >= 0.90
    assert fuzzy_match_score("veles", "VELES AGRO TRADING LLC") >= 0.90


async def test_dynamic_engine_handles_brand_new_module_and_relationships() -> None:
    routes: dict[tuple[str, str], Any] = {
        ("/internal/ai/metadata", ""): _sample_metadata_snapshot("v1"),
        ("/internal/ai/metadata/version", ""): {"version": "v1"},
        ("/employees", ""): lambda p: (
            {
                "data": [
                    {
                        "id": 9,
                        "firstName": "PALLAVI",
                        "lastName": "KHANDAIT BHAKTE",
                        "email": "pallavi@agricom.com",
                        "userId": 5,
                        "department": {"name": "Sales & Marketing"},
                        "designation": {"name": "Senior Sales Executive"},
                    }
                ],
                "total": 1,
            }
            if not (p or {}).get("search") or "pallavi" in str((p or {}).get("search")).lower()
            else {"data": [], "total": 0}
        ),
        ("/warehouses", ""): {
            "data": [
                {"id": 1, "name": "Mundra Port Depot", "status": "ACTIVE", "managerId": 9},
                {"id": 2, "name": "Kandla Grain Silo", "status": "MAINTENANCE", "managerId": 12},
            ],
            "total": 2,
        },
        ("/masters/partners", ""): {"data": [], "total": 0},
        ("/companies", ""): {"data": [], "total": 0},
        ("/GetUsers", ""): {"users": []},
        ("/masters/products", ""): {"data": [], "total": 0},
    }
    nestjs = _MockNestJsClient(routes)
    registry = ErpMetadataRegistry(nestjs)
    tm = ToolManager(settings=Settings(), nestjs_client=nestjs, auto_discover=True)  # type: ignore[arg-type]
    orchestrator = ERPAgentOrchestrator(
        tool_manager=tm,
        nestjs_client=nestjs,  # type: ignore[arg-type]
        llm_router=_MockRouter(),  # type: ignore[arg-type]
        agent_memory=ConversationAgentMemoryStore(),
        metadata_registry=registry,
        dynamic_engine=DynamicErpIntelligenceEngine(nestjs_client=nestjs, registry=registry),  # type: ignore[arg-type]
    )

    # 1. Future module "Warehouse" discovered automatically with ZERO hardcoded intents
    res_list = await orchestrator.handle_query(
        message="Show warehouses",
        conversation_id="conv-wh",
        context=_ctx(),
    )
    assert res_list is not None
    assert "Mundra Port Depot" in res_list.response_text
    assert "Kandla Grain Silo" in res_list.response_text

    # 2. Relationship traversal + typo fuzzy match ("Pallvi's warehouses")
    res_rel = await orchestrator.handle_query(
        message="Show Pallvi's warehouses",
        conversation_id="conv-wh",
        context=_ctx(),
    )
    assert res_rel is not None
    assert "Mundra Port Depot" in res_rel.response_text
    assert "Kandla Grain Silo" not in res_rel.response_text

    trace = orchestrator.get_explainability_trace("conv-wh")
    assert trace is not None
    assert "Warehouse" in trace.entities_used
    assert "Employee" in trace.entities_used
    assert any("managerId" in r for r in trace.relationships_traversed)

    # 3. Dynamic analytics chart generation on discovered entity
    res_chart = await orchestrator.handle_query(
        message="Warehouse pie chart",
        conversation_id="conv-wh",
        context=_ctx(),
    )
    assert res_chart is not None
    assert '"datasets":' in res_chart.response_text
    assert '"percentages":' in res_chart.response_text
    assert '"totals":' in res_chart.response_text
    assert '"summary":' in res_chart.response_text

    # 4. CRUD capability inspection from live controller metadata
    res_crud = await orchestrator.handle_query(
        message="What actions can I do on Warehouse?",
        conversation_id="conv-wh",
        context=_ctx(),
    )
    assert res_crud is not None
    assert "APPROVE" in res_crud.response_text
    assert "warehouses:approve" in res_crud.response_text


async def test_leave_management_and_word_order_suffix_counts() -> None:
    routes: dict[tuple[str, str], Any] = {
        ("/internal/ai/metadata", ""): _sample_metadata_snapshot("v1"),
        ("/internal/ai/metadata/version", ""): {"version": "v1"},
        ("/leave-requests/manager-stats", ""): {
            "onLeaveToday": 1,
            "totalRequests": 90,
            "approved": 52,
            "pending": 5,
            "rejected": 33,
            "totalLeaveDays": 81.5,
        },
        ("/leave-requests", ""): lambda p: {
            "data": [
                {
                    "id": 93,
                    "status": (p or {}).get("status") or "PENDING",
                    "fromDate": "2026-12-16",
                    "toDate": "2026-12-16",
                    "totalDays": "1.00",
                    "reason": "Semester exam",
                    "employee": {"firstName": "Asha", "lastName": "Verma"},
                }
            ],
            "meta": {"total": 5 if (p or {}).get("status") == "PENDING" else 52},
        },
        ("/shipments/stats", ""): {
            "total": 96,
            "pendingCount": 71,
            "executedCount": 25,
            "delayed": 4,
            "inTransit": 10,
            "totalContainers": 140,
            "totalQuantity": 2500.0,
        },
        ("/shipments", ""): lambda p: {
            "data": [{"id": 1, "businessReference": "REF-000018"}],
            "total": 25 if (p or {}).get("tab") == "executed" else 96,
        },
        ("/employees", ""): {"data": [{"id": 9, "firstName": "Pallavi"}], "total": 67},
        ("/employees/9", ""): {
            "id": 9,
            "firstName": "Pallavi",
            "lastName": "Bhakte",
            "department": {"name": "Sales & Marketing"},
            "designation": {"name": "Sales Executive"},
            "user": {"id": 5, "userCompanies": []},
        },
        ("/enquiries", ""): lambda p: {
            "data": [{"id": 101, "enquiryNumber": "ENQ-00101", "status": "CONFIRMED"}],
            "total": 29 if (p or {}).get("createdBy") else 94,
        },
        ("/masters/partner-roles/options", ""): {
            "data": [
                {"id": 2, "name": "IMPORTER"},
                {"id": 19, "name": "DOMESTIC SUPPLIER/SELLER"},
            ],
            "total": 2,
        },
        ("/masters/partners", ""): lambda p: {
            "data": [{"id": 1, "entityName": "Sample Partner"}],
            "total": 4221 if (p or {}).get("partnerRoleId") == 2 else 1,
        },
        ("/reports/sales/executives", ""): [
            {
                "rank": 1,
                "name": "Pallavi",
                "confirmedOrders": 12,
                "totalQuantity": 500,
                "totalValue": 100000,
            }
        ],
        ("/reports/sales/products", ""): [
            {"name": "Yellow Millet", "ordersCount": 10, "totalQuantity": 400, "totalValue": 80000}
        ],
        ("/reports/sales/countries", ""): [
            {"country": "UAE", "ordersCount": 8, "totalQuantity": 300, "totalValue": 60000}
        ],
    }
    nestjs = _MockNestJsClient(routes)
    registry = ErpMetadataRegistry(nestjs)
    tm = ToolManager(settings=Settings(), nestjs_client=nestjs, auto_discover=True)  # type: ignore[arg-type]
    orchestrator = ERPAgentOrchestrator(
        tool_manager=tm,
        nestjs_client=nestjs,  # type: ignore[arg-type]
        llm_router=_MockRouter(),  # type: ignore[arg-type]
        agent_memory=ConversationAgentMemoryStore(),
        metadata_registry=registry,
        dynamic_engine=DynamicErpIntelligenceEngine(nestjs_client=nestjs, registry=registry),  # type: ignore[arg-type]
    )

    for prompt, expected_substr in [
        ("Count leaves", "90"),
        ("Shipment count", "96"),
        ("Stuffed shipment count", "25"),
        ("Customer count", "4221"),
        ("Employee count", "67"),
        ("Shipment analytics", '"percentages":'),
        ("Sales conversion chart", '"datasets":'),
        ("Employee performance chart", '"totals":'),
        ("Commodity distribution", "Yellow Millet"),
        ("Country distribution", "UAE"),
    ]:
        res = await orchestrator.handle_query(
            message=prompt, conversation_id="conv-20", context=_ctx()
        )
        assert res is not None, f"Prompt failed to handle: {prompt}"
        assert expected_substr in res.response_text, f"{prompt} -> {res.response_text}"


def test_response_validator_blocks_placeholders_and_zero_contradictions() -> None:
    validator = ErpResponseValidator()
    trace = ExplainabilityTrace(
        conversation_id="c1",
        query="Show executed shipments",
        intent="search_shipments",
        records_returned=25,
    )
    report = validator.validate(
        response_text="Role: [e.g. Sales Executive]. There are 0 executed shipments.",
        raw_records=[{"id": 1, "businessReference": "REF-000018"}],
        reported_total=25,
        trace=trace,
        deterministic_fallback_text="Found **25** live shipments.",
    )
    assert report.remediated is True
    assert "Found **25** live shipments." in report.final_text
    assert len(report.warnings) == 2

    # Without fallback, explicitly fail validation cleanly instead of hallucinating
    report_strict = validator.validate(
        response_text="There are 0 matching shipments found.",
        raw_records=[{"id": 1}],
        reported_total=25,
        trace=trace,
        deterministic_fallback_text=None,
    )
    assert report_strict.passed is False
    assert report_strict.final_text == "I found inconsistent data. Validation failed."


async def test_live_metadata_refresh_picks_up_new_version_automatically() -> None:
    state = {"version": "v1", "extra": False}
    routes: dict[tuple[str, str], Any] = {
        ("/internal/ai/metadata/version", ""): lambda _p: {"version": state["version"]},
        ("/internal/ai/metadata", ""): lambda _p: {
            **_sample_metadata_snapshot(state["version"]),
            **(
                {
                    "entities": [
                        *_sample_metadata_snapshot(state["version"])["entities"],
                        {
                            "name": "InsurancePolicy",
                            "tableName": "insurance_policies",
                            "primaryKeys": ["id"],
                            "displayFields": ["policyNumber"],
                            "searchFields": ["policyNumber"],
                            "statusFields": ["status"],
                            "ownerFields": [],
                            "foreignKeys": [],
                            "enums": {},
                            "columns": [],
                            "crudCapabilities": ["READ"],
                        },
                    ]
                }
                if state["extra"]
                else {}
            ),
        },
    }
    nestjs = _MockNestJsClient(routes)
    registry = ErpMetadataRegistry(nestjs, refresh_ttl_seconds=0.0)  # type: ignore[arg-type]
    await registry.ensure_loaded(_ctx())
    assert registry.get_entity("InsurancePolicy") is None

    # Simulate developer adding InsuranceModule in NestJS
    state["version"] = "v2"
    state["extra"] = True
    refreshed = await registry.refresh_if_stale(_ctx())
    assert refreshed is True
    assert registry.get_entity("InsurancePolicy") is not None
