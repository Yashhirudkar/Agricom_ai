"""Production Validation Tests: Goal-Driven Deep Research, Recursive Resolution & LangGraph."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

from app.agent.memory import ConversationAgentMemoryStore
from app.agent.orchestrator import ERPAgentOrchestrator
from app.config.settings import Settings
from app.erp_engine.dynamic_planner import DynamicErpIntelligenceEngine
from app.erp_engine.fuzzy_resolver import fuzzy_match_score
from app.erp_engine.metadata_client import ErpMetadataRegistry
from app.llm.models import LLMGenerationResponse
from app.models.schemas.chat import TokenUsage
from app.models.schemas.knowledge import KnowledgeSearchHit
from app.rag.context_builder import ContextBuilder
from app.tools.intelligent_selector import IntelligentToolSelector
from app.tools.manager import ToolManager
from app.tools.permissions import ToolExecutionContext, resolve_permission_levels_for_role

from tests.test_phase567_multi_agent_langgraph import _MockKnowledgeRetriever


def _admin_ctx(company_id: int | None = 1) -> ToolExecutionContext:
    return ToolExecutionContext(
        company_id=company_id,
        user_id=1,
        role_name="super_admin",
        is_super_admin=True,
        permission_levels=resolve_permission_levels_for_role("super_admin"),
        granted_permissions={"*"},
        correlation_id="test-deep-research",
    )


@dataclass
class _MockRouterDR:
    async def generate(
        self, req: Any, preferred_provider: str | None = None
    ) -> LLMGenerationResponse:
        del preferred_provider
        txt = req.messages[-1].content
        marker = "LIVE_ERP_DATA (format accurately, do not add any external data):\n"
        snippet = txt.split(marker, 1)[1][:280] if marker in txt else txt[:220]
        return LLMGenerationResponse(
            text=f"Grounded: {snippet}",
            provider="gemini",
            model="gemini-2.5-flash",
            usage=TokenUsage(prompt_tokens=12, response_tokens=8, total_tokens=20),
        )


class _DeepMockNestJsClient:
    def __init__(self, routes: dict[str, Any]) -> None:
        self._routes = routes
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        del method, json, kwargs
        self.calls.append((path, dict(params or {})))
        val = self._routes.get(path)
        if callable(val):
            return val(params or {})
        return val if val is not None else {"data": [], "total": 0}

    async def get(
        self, path: str, *, params: dict[str, Any] | None = None, **kwargs: Any
    ) -> Any:
        return await self.request("GET", path, params=params, **kwargs)


def _full_erp_routes() -> dict[str, Any]:
    return {
        "/internal/ai/metadata": {
            "version": "v-dr-1",
            "entities": [
                {
                    "name": "Partner",
                    "tableName": "partners",
                    "primaryKeys": ["id"],
                    "displayFields": ["entityName", "country"],
                    "searchFields": ["entityName"],
                    "statusFields": [],
                    "ownerFields": [],
                    "foreignKeys": [],
                    "enums": {},
                    "columns": [],
                    "crudCapabilities": ["READ"],
                },
                {
                    "name": "MarineInsurance",
                    "tableName": "marine_insurances",
                    "primaryKeys": ["id"],
                    "displayFields": ["policyNo", "status"],
                    "searchFields": ["policyNo", "status"],
                    "statusFields": ["status"],
                    "ownerFields": [],
                    "foreignKeys": [],
                    "enums": {"status": ["ACTIVE"]},
                    "columns": [],
                    "crudCapabilities": ["READ"],
                },
            ],
            "relationships": [],
            "endpoints": [
                {
                    "method": "GET",
                    "path": "/marine-insurances",
                    "controller": "MarineInsuranceController",
                    "moduleName": "InsuranceModule",
                    "handler": "findAll",
                    "permissions": [],
                    "crudAction": "READ",
                    "isCollectionGet": True,
                    "pathParams": [],
                    "entityName": "MarineInsurance",
                }
            ],
        },
        "/internal/ai/metadata/version": {"version": "v-dr-1"},
        "/masters/partner-roles/options": {
            "data": [{"id": 2, "name": "Importer / Customer"}],
            "total": 1,
        },
        "/masters/partners": lambda p: {
            "data": [
                x
                for x in [
                    {
                        "id": 4500,
                        "entityName": "CHARLES JACKSON & CO LTD",
                        "country": "United Kingdom",
                    },
                    {"id": 10, "entityName": "Veles Agro", "country": "UAE"},
                ]
                if not p.get("search")
                or p["search"].lower() in x["entityName"].lower()
                or p["search"].lower() == "cj"
            ],
            "total": 2,
        },
        "/masters/partners/4500": {
            "id": 4500,
            "entityName": "CHARLES JACKSON & CO LTD",
            "country": "United Kingdom",
        },
        "/employees": lambda p: {
            "data": [
                {
                    "id": 7,
                    "firstName": "Pallavi",
                    "lastName": "Khandait",
                    "email": "pallavi@agricom.test",
                    "status": "ACTIVE",
                }
            ]
            if not p.get("search") or "pall" in p["search"].lower()
            else [],
            "total": 1,
        },
        "/sales-contracts": lambda p: {
            "data": [
                sc
                for sc in [
                    {
                        "id": 901,
                        "contractNumber": "SC-agpl.1912627",
                        "businessReference": "REF-000025",
                        "buyerId": 4500,
                        "enquiryId": 55,
                        "status": "Confirmed",
                        "quantity": 600,
                        "totalValue": 310000,
                        "destinationCountry": "United Kingdom",
                        "portOfLoading": {"name": "Mundra Port"},
                        "portOfDischarge": {"name": "Felixstowe"},
                        "warehouse": {"id": 88, "name": "Mundra Godown"},
                        "buyer": {"id": 4500, "entityName": "CHARLES JACKSON & CO LTD"},
                        "items": [{"product": {"name": "Yellow Millet"}, "quantity": 600}],
                    },
                    {
                        "id": 201,
                        "contractNumber": "SC-VEL-201",
                        "businessReference": "REF-000099",
                        "buyerId": 10,
                        "status": "Confirmed",
                        "quantity": 400,
                        "totalValue": 200000,
                        "destinationCountry": "UAE",
                        "buyer": {"id": 10, "entityName": "Veles Agro"},
                        "items": [{"product": {"name": "Wheat"}, "quantity": 400}],
                    },
                ]
                if not p.get("partnerId") or int(sc["buyerId"]) == int(p["partnerId"])
            ],
            "total": 2,
        },
        "/sales-contracts/901": {
            "id": 901,
            "contractNumber": "SC-agpl.1912627",
            "businessReference": "REF-000025",
            "buyerId": 4500,
            "quantity": 600,
            "buyer": {"id": 4500, "entityName": "CHARLES JACKSON & CO LTD"},
        },
        "/sales-contracts/201": {
            "id": 201,
            "contractNumber": "SC-VEL-201",
            "businessReference": "REF-000099",
            "buyerId": 10,
            "quantity": 400,
            "buyer": {"id": 10, "entityName": "Veles Agro"},
        },
        "/purchase-contracts": {
            "data": [
                {
                    "id": 701,
                    "contractNumber": "PC-00701",
                    "businessReference": "REF-000025",
                    "seller": {"entityName": "Gujarat Agro Suppliers"},
                }
            ],
            "total": 1,
        },
        "/enquiries": {
            "data": [
                {
                    "id": 55,
                    "enquiryNumber": "ENQ-00055",
                    "buyerId": 4500,
                    "status": "Converted",
                }
            ],
            "total": 1,
        },
        "/shipments": lambda p: (
            lambda items: {"data": items, "total": len(items)}
        )(
            [
                sh
                for sh in [
                    {
                        "id": 301,
                        "businessReference": "REF-000025",
                        "shipmentRef": "agpl.1912627/3/C1/JUL/26",
                        "salesContractId": 901,
                        "buyerId": 4500,
                        "status": "Scheduled",
                        "timelineStatus": "Overdue by 10 days",
                        "etd": "2026-11-01",
                        "eta": "2026-12-01",
                        "quantity": 600,
                        "destinationCountry": "United Kingdom",
                        "buyer": {"entityName": "CHARLES JACKSON & CO LTD"},
                    },
                    {
                        "id": 302,
                        "businessReference": "REF-000099",
                        "shipmentRef": "agpl.9999/1/C1/AUG/26",
                        "salesContractId": 201,
                        "buyerId": 10,
                        "status": "Executed",
                        "quantity": 400,
                        "destinationCountry": "UAE",
                        "buyer": {"entityName": "Veles Agro"},
                    },
                ]
                if (not p.get("buyerId") or int(sh["buyerId"]) == int(p["buyerId"]))
                and (
                    not p.get("salesContractId")
                    or int(sh["salesContractId"]) == int(p["salesContractId"])
                )
                and (
                    not p.get("businessReference")
                    or sh["businessReference"] == p["businessReference"]
                )
            ]
        ),
        "/shipments/301": {
            "id": 301,
            "businessReference": "REF-000025",
            "shipmentRef": "agpl.1912627/3/C1/JUL/26",
            "salesContractId": 901,
            "buyerId": 4500,
            "status": "Scheduled",
            "timelineStatus": "Overdue by 10 days",
            "quantity": 600,
            "buyer": {"entityName": "CHARLES JACKSON & CO LTD"},
        },
        "/shipments/301/stuffing-execution": [
            {"id": 11, "containerNumber": "MSKU4455667", "netWeight": 24.0}
        ],
        "/export-invoices": lambda p: {
            "data": [
                inv
                for inv in [
                    {
                        "id": 801,
                        "invoiceNumber": "INV-00801",
                        "businessReference": "REF-000025",
                        "shipmentId": 301,
                        "salesContractId": 901,
                        "totalAmount": 310000,
                    },
                    {
                        "id": 802,
                        "invoiceNumber": "INV-00802",
                        "businessReference": "REF-000099",
                        "shipmentId": 302,
                        "salesContractId": 201,
                        "totalAmount": 195000,
                    },
                ]
                if not p.get("salesContractId")
                or int(inv["salesContractId"]) == int(p["salesContractId"])
            ],
            "total": 2,
        },
        "/export-invoices/801": {
            "id": 801,
            "invoiceNumber": "INV-00801",
            "businessReference": "REF-000025",
            "totalAmount": 310000,
        },
        "/packing-lists": {
            "data": [
                {
                    "id": 601,
                    "packingListNo": "PL-00601",
                    "businessReference": "REF-000025",
                    "shipmentId": 301,
                },
                {
                    "id": 602,
                    "packingListNo": "PL-00602",
                    "businessReference": "REF-000099",
                    "shipmentId": 302,
                },
            ],
            "total": 2,
        },
        "/logistics/quotes": {
            "data": [
                {
                    "id": 501,
                    "quoteNumber": "FQ-00501",
                    "businessReference": "REF-000025",
                    "shipmentId": 301,
                    "rateUsd": 1800,
                },
                {
                    "id": 502,
                    "quoteNumber": "FQ-00502",
                    "businessReference": "REF-000099",
                    "shipmentId": 302,
                    "rateUsd": 1200,
                },
            ],
            "total": 2,
        },
        "/warehouses": {"data": [{"id": 88, "name": "Mundra Godown"}], "total": 1},
        "/masters/ports": {
            "data": [{"id": 1, "name": "Mundra Port"}, {"id": 2, "name": "Felixstowe"}],
            "total": 2,
        },
        "/masters/products": {"data": [{"id": 5, "name": "Yellow Millet"}], "total": 1},
        "/masters/countries": {"data": [{"id": 44, "name": "United Kingdom"}], "total": 1},
        "/marine-insurances": {
            "data": [{"id": 9, "policyNo": "MAR-2026-009", "status": "ACTIVE"}],
            "total": 1,
        },
    }


def _build_orchestrator(routes: dict[str, Any]) -> ERPAgentOrchestrator:
    nestjs = _DeepMockNestJsClient(routes)
    registry = ErpMetadataRegistry(nestjs)  # type: ignore[arg-type]
    tm = ToolManager(settings=Settings(), nestjs_client=nestjs, auto_discover=True)  # type: ignore[arg-type]
    registry.register_refresh_hook(tm.sync_metadata_tools)
    hit = KnowledgeSearchHit(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        chunk_index=0,
        module="policy",
        entity_type="sop",
        entity_id="SOP-UK-01",
        title="UK Export Documentation Policy",
        chunk_text="Charles Jackson shipments to Felixstowe require phytosanitary certificate.",
        token_count=12,
        similarity_score=0.93,
        lexical_score=0.81,
        combined_score=0.89,
    )
    return ERPAgentOrchestrator(
        tool_manager=tm,
        nestjs_client=nestjs,  # type: ignore[arg-type]
        llm_router=_MockRouterDR(),  # type: ignore[arg-type]
        agent_memory=ConversationAgentMemoryStore(),
        metadata_registry=registry,
        dynamic_engine=DynamicErpIntelligenceEngine(nestjs_client=nestjs, registry=registry),  # type: ignore[arg-type]
        knowledge_retriever=_MockKnowledgeRetriever([hit]),  # type: ignore[arg-type]
        context_builder=ContextBuilder(settings=Settings()),
    )


def test_tool_ranking_never_prioritizes_forecast_over_shipment() -> None:
    tm = ToolManager(
        settings=Settings(),
        nestjs_client=_DeepMockNestJsClient(_full_erp_routes()),  # type: ignore[arg-type]
        auto_discover=True,
    )
    sel = IntelligentToolSelector(tool_manager=tm)
    ranked = sel.rank_tools("Search shipment Charles", intent="search_shipments", limit=5)
    assert ranked
    assert ranked[0].tool_name == "search_shipments"
    assert all("forecast" not in r.tool_name and "dashboard" not in r.tool_name for r in ranked[:2])


def test_fuzzy_entity_resolution_handles_partials_abbreviations_and_aliases() -> None:
    assert fuzzy_match_score("Charles", "CHARLES JACKSON & CO LTD") >= 0.90
    assert fuzzy_match_score("CJ", "CHARLES JACKSON & CO LTD") >= 0.85
    assert fuzzy_match_score("Pallvi", "Pallavi Khandait") >= 0.80


async def test_customer_deep_research_charles_jackson_cross_module_and_rag() -> None:
    orch = _build_orchestrator(_full_erp_routes())
    res = await orch.handle_query(
        message="Show complete information about Charles Jackson",
        conversation_id="dr-charles",
        context=_admin_ctx(),
    )
    assert res is not None
    txt = res.response_text
    assert "CHARLES JACKSON & CO LTD" in txt
    assert "SC-agpl.1912627" in txt
    assert "PC-00701" in txt
    assert "agpl.1912627/3/C1/JUL/26" in txt
    assert "INV-00801" in txt
    assert "PL-00601" in txt
    assert "FQ-00501" in txt
    assert "MSKU4455667" in txt
    assert "Yellow Millet" in txt
    assert "Felixstowe" in txt
    assert "Mundra Godown" in txt
    assert "phytosanitary certificate" in txt
    assert "Risk Analysis & Recommendations" in txt
    assert '"type": "bar"' in txt

    trace = orch.get_explainability_trace("dr-charles")
    assert trace is not None
    assert "entity_resolver" in trace.node_history
    assert "dependency_builder" in trace.node_history
    assert "relationship_expander" in trace.node_history
    assert "reasoning" in trace.node_history


async def test_shipment_employee_invoice_and_new_module_investigations() -> None:
    orch = _build_orchestrator(_full_erp_routes())

    # 1. Partial customer shipment search ("Search shipment Charles" no longer dumps all 71)
    sh_c = await orch.handle_query(
        message="Search shipment Charles", conversation_id="inv-sh-c", context=_admin_ctx()
    )
    assert sh_c is not None and sh_c.records_returned == 1

    # 2. Slash/dot shipment reference ("agpl.1912627/3/C1/JUL/26")
    sh_ref = await orch.handle_query(
        message="Show shipment agpl.1912627/3/C1/JUL/26",
        conversation_id="inv-sh-ref",
        context=_admin_ctx(),
    )
    assert sh_ref is not None and sh_ref.records_returned >= 1

    # 3. Employee deep investigation
    emp = await orch.handle_query(
        message="Investigate Pallavi", conversation_id="inv-emp", context=_admin_ctx()
    )
    assert emp is not None and "Pallavi" in emp.response_text

    # 4. Invoice investigation
    inv = await orch.handle_query(
        message="Investigate INV-00801", conversation_id="inv-in", context=_admin_ctx()
    )
    assert inv is not None and "INV-00801" in inv.response_text

    # 5. Newly discovered NestJS ERP module ("MarineInsurance") without any hardcoded tool code
    ins = await orch.handle_query(
        message="Show active marine insurance",
        conversation_id="inv-ins",
        context=_admin_ctx(),
    )
    assert ins is not None and "MAR-2026-009" in ins.response_text


async def test_veles_multi_turn_navigation_memory_workflow() -> None:
    orch = _build_orchestrator(_full_erp_routes())
    cid = "veles-nav"
    r1 = await orch.handle_query(
        message="Show Veles contracts", conversation_id=cid, context=_admin_ctx()
    )
    assert r1 is not None and "SC-VEL-201" in r1.response_text

    r2 = await orch.handle_query(
        message="Open first one", conversation_id=cid, context=_admin_ctx()
    )
    assert r2 is not None and "SC-VEL-201" in r2.response_text

    r3 = await orch.handle_query(
        message="Total invoice", conversation_id=cid, context=_admin_ctx()
    )
    assert r3 is not None and "195,000.00" in r3.response_text

    r4 = await orch.handle_query(
        message="Show shipment", conversation_id=cid, context=_admin_ctx()
    )
    assert r4 is not None and "REF-000099" in r4.response_text

    r5 = await orch.handle_query(
        message="Compare previous shipment", conversation_id=cid, context=_admin_ctx()
    )
    assert r5 is not None and "Shipment Comparison" in r5.response_text

    r6 = await orch.handle_query(
        message="Show freight", conversation_id=cid, context=_admin_ctx()
    )
    assert r6 is not None and "FQ-00502" in r6.response_text

    r7 = await orch.handle_query(
        message="Export documents", conversation_id=cid, context=_admin_ctx()
    )
    assert r7 is not None and "PL-00602" in r7.response_text and "INV-00802" in r7.response_text
