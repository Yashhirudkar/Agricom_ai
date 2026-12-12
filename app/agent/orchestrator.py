"""Phase 9A — ERP First Agent Orchestrator enforcing zero-hallucination live data policy."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

from app.agent.analytics import ERPAnalyticsEngine
from app.agent.intent_detector import expand_business_reference_candidates
from app.agent.memory import ConversationAgentMemoryStore
from app.agent.models import (
    AgentExecutionResult,
    AgentTurnMemory,
    DetectedIntent,
    ExecutionPlan,
    ExtractedEntities,
)
from app.agent.planner import build_execution_plan
from app.agents.supervisor import SupervisorAgent
from app.agents.workers import (
    ERPAgent,
    KnowledgeAgent,
    PlanningAgent,
    ReasoningAgent,
    ReportingAgent,
    SearchAgent,
)
from app.core.logging import get_logger
from app.erp_engine.deep_research import ErpDeepResearchEngine
from app.erp_engine.dynamic_planner import DynamicErpIntelligenceEngine
from app.erp_engine.fuzzy_resolver import UniversalEntityResolver
from app.erp_engine.metadata_client import ErpMetadataRegistry
from app.erp_engine.models import ExplainabilityTrace
from app.erp_engine.validator import ErpResponseValidator
from app.graph.checkpoint import InMemoryGraphCheckpointer
from app.graph.state import AgentWorkflowState
from app.graph.workflow import build_erp_multi_agent_workflow
from app.llm.models import LLMMessage, LLMRequest, LLMStreamChunk, TaskType
from app.llm.router import LLMRouter
from app.rag.context_builder import ContextBuilder
from app.rag.retriever import KnowledgeRetriever
from app.services.nestjs_client import NestJsClient
from app.tools.erp._shared import NestJsApiTool
from app.tools.intelligent_selector import IntelligentToolSelector
from app.tools.manager import ToolManager
from app.tools.models import ToolResultStatus
from app.tools.permissions import ToolExecutionContext

logger = get_logger("agricom.ai.agent")

_GROUNDED_SYSTEM_PROMPT = (
    "You are the official Agricom ERP Copilot operating with live PostgreSQL data via NestJS APIs. "
    "Format, summarize, and explain ONLY the exact LIVE_ERP_DATA JSON provided below. "
    "STRICT ZERO-HALLUCINATION RULES: "
    "1) NEVER invent, estimate, or guess any record, REF number, role, department, "
    "ID, or percentage. "
    "2) NEVER output template/placeholder text like '[e.g. ...]' or sample values. "
    "3) Format lists as clean Markdown tables and summaries as KPIs; preserve codes. "
    "4) NEVER instruct the user to navigate manually in the ERP UI."
)


def _today_iso() -> str:
    return datetime.now(UTC).date().isoformat()


def _record_ref(rec: dict[str, Any]) -> str | None:
    for key in (
        "businessReference",
        "business_reference",
        "shipmentNo",
        "shipmentNumber",
        "contractNumber",
        "pcNumber",
        "invoiceNumber",
        "exportInvoiceNo",
        "packingListNumber",
        "packingListNo",
        "enquiryNo",
        "quoteNumber",
        "containerNumber",
    ):
        if rec.get(key):
            return str(rec[key])
    if rec.get("id") is not None:
        return f"ID-{rec['id']}"
    return None


def _record_customer(rec: dict[str, Any]) -> str | None:
    for key in ("buyer", "customer"):
        val = rec.get(key)
        if isinstance(val, dict):
            for nested in ("entityName", "name", "companyName", "legalName"):
                if val.get(nested):
                    return str(val[nested])
        elif val:
            return str(val)
    for key in ("buyerName", "customerName", "entityName", "name"):
        if rec.get(key):
            return str(rec[key])
    # Shipments and invoices frequently nest the buyer under salesContract/contract
    for parent_key in ("salesContract", "contract", "enquiry"):
        parent = rec.get(parent_key)
        if isinstance(parent, dict):
            nested_customer = _record_customer(parent)
            if nested_customer:
                return nested_customer
    return None


def _record_destination(rec: dict[str, Any]) -> str | None:
    for key in (
        "destination",
        "portOfDischarge",
        "dischargePort",
        "destinationCountry",
        "country",
        "deliveryPlace",
        "city",
    ):
        val = rec.get(key)
        if isinstance(val, dict):
            label = val.get("name") or val.get("portName") or val.get("countryName")
            if label:
                return str(label)
        elif val:
            return str(val)
    for parent_key in ("salesContract", "contract", "logistics"):
        parent = rec.get(parent_key)
        if isinstance(parent, dict):
            nested_dest = _record_destination(parent)
            if nested_dest:
                return nested_dest
    return None


def _record_quantity(rec: dict[str, Any]) -> float:
    for key in ("quantity", "totalQuantity", "netWeightMt", "netWeight"):
        val = rec.get(key)
        if isinstance(val, (int, float)):
            return float(val)
        if isinstance(val, str):
            try:
                return float(val.replace(",", "").strip())
            except ValueError:
                continue
    return 0.0


def _record_matches_destination(rec: dict[str, Any], dest: str) -> bool:
    needle = dest.strip().lower()
    fields = [
        rec.get("destination"),
        rec.get("portOfDischarge"),
        rec.get("destinationCountry"),
        rec.get("country"),
        rec.get("deliveryPlace"),
        rec.get("origin"),
        rec.get("route"),
        rec.get("notes"),
    ]
    return any(needle in str(v).lower() for v in fields if v is not None)


def _record_created_today(rec: dict[str, Any], today: str) -> bool:
    for key in ("createdAt", "created_at", "shipmentDate", "invoiceDate", "contractDate"):
        val = rec.get(key)
        if val and str(val).startswith(today):
            return True
    return False


def _is_record_delayed(rec: dict[str, Any], today: str) -> bool:
    for key in ("status", "executionStatus", "deliveryStatus"):
        val = str(rec.get(key) or "").lower()
        if "delay" in val:
            return True
    if rec.get("isDelayed") is True:
        return True
    eta = rec.get("eta") or rec.get("expectedDeliveryDate")
    status_val = str(rec.get("status") or "").lower()
    return bool(
        eta and status_val not in {"completed", "delivered", "cancelled"} and str(eta)[:10] < today
    )


def _deterministic_format(
    *,
    records: list[dict[str, Any]],
    module: str | None,
    detected: DetectedIntent,
) -> str:
    if not records:
        return "No matching ERP records were found."

    if len(records) == 1 and detected.intent in {"open_reference", "open_ordinal"}:
        rec = records[0]
        ref = _record_ref(rec) or "Record"
        lines = [f"**{module or 'ERP'} Record: {ref}**"]
        for k, v in rec.items():
            if v is not None and v != "" and not isinstance(v, (list, dict)):
                lines.append(f"- **{k}**: {v}")
            elif isinstance(v, dict):
                label = v.get("entityName") or v.get("name") or json.dumps(v, default=str)
                lines.append(f"- **{k}**: {label}")
        return "\n".join(lines)

    lines = [f"Found **{len(records)}** live {module or 'ERP'} record(s):"]
    for idx, rec in enumerate(records[:25], start=1):
        ref = _record_ref(rec) or f"Item {idx}"
        parts = [f"{idx}. **{ref}**"]
        if status := rec.get("status"):
            parts.append(f"Status: {status}")
        if cust := _record_customer(rec):
            parts.append(f"Customer: {cust}")
        if dest := _record_destination(rec):
            parts.append(f"Destination: {dest}")
        qty = _record_quantity(rec)
        if qty > 0:
            parts.append(f"Qty: {qty:g} MT")
        lines.append(" | ".join(parts))
    return "\n".join(lines)


class ERPAgentOrchestrator:
    """Orchestrates Intent -> Entities -> Plan -> Live NestJS/Tools -> Memory -> Grounded LLM."""

    def __init__(
        self,
        *,
        tool_manager: ToolManager,
        nestjs_client: NestJsClient,
        llm_router: LLMRouter,
        agent_memory: ConversationAgentMemoryStore | None = None,
        metadata_registry: ErpMetadataRegistry | None = None,
        dynamic_engine: DynamicErpIntelligenceEngine | None = None,
        response_validator: ErpResponseValidator | None = None,
        knowledge_retriever: KnowledgeRetriever | None = None,
        context_builder: ContextBuilder | None = None,
        tool_selector: IntelligentToolSelector | None = None,
        checkpointer: InMemoryGraphCheckpointer | None = None,
    ) -> None:
        self._tools = tool_manager
        self._nestjs = nestjs_client
        self._router = llm_router
        self._memory = agent_memory or ConversationAgentMemoryStore()
        self._analytics = ERPAnalyticsEngine(nestjs_client)
        self._registry = metadata_registry or ErpMetadataRegistry(nestjs_client)
        self._validator = response_validator or ErpResponseValidator()
        self._checkpointer = checkpointer or InMemoryGraphCheckpointer()
        self._fuzzy_resolver = UniversalEntityResolver(nestjs_client, self._registry)
        self._deep_research = ErpDeepResearchEngine(
            nestjs_client=nestjs_client,
            metadata_registry=self._registry,
            fuzzy_resolver=self._fuzzy_resolver,
        )
        self._dynamic = dynamic_engine or DynamicErpIntelligenceEngine(
            nestjs_client=nestjs_client,
            registry=self._registry,
            validator=self._validator,
        )
        self._tool_selector = tool_selector or IntelligentToolSelector(
            tool_manager=tool_manager,
            llm_router=llm_router,
            metadata_registry=self._registry,
        )
        search_agent = SearchAgent(
            fuzzy_resolver=self._fuzzy_resolver,
            metadata_registry=self._registry,
        )
        self._supervisor = SupervisorAgent(
            planning_agent=PlanningAgent(
                tool_selector=self._tool_selector,
                metadata_registry=self._registry,
            ),
            erp_agent=ERPAgent(
                tool_selector=self._tool_selector,
                dynamic_engine=self._dynamic,
                legacy_executor=self._execute_plan_or_filter,
                deep_research=self._deep_research,
            ),
            knowledge_agent=KnowledgeAgent(
                retriever=knowledge_retriever,
                context_builder=context_builder,
            ),
            search_agent=search_agent,
            reasoning_agent=ReasoningAgent(search_agent=search_agent),
            reporting_agent=ReportingAgent(
                analytics_engine=self._analytics,
                dynamic_engine=self._dynamic,
                metadata_registry=self._registry,
            ),
        )
        self._workflow = build_erp_multi_agent_workflow(
            supervisor=self._supervisor,
            validator=self._validator,
            memory_loader=self._memory.get,
            memory_saver=self._save_workflow_memory,
            memory_followup_fn=self._workflow_memory_followup,
            response_formatter_fn=self._workflow_format_response,
        )
        self._traces: dict[str, ExplainabilityTrace] = {}

    @property
    def supervisor(self) -> SupervisorAgent:
        return self._supervisor

    @property
    def tool_selector(self) -> IntelligentToolSelector:
        return self._tool_selector

    @property
    def checkpointer(self) -> InMemoryGraphCheckpointer:
        return self._checkpointer

    def get_explainability_trace(self, conversation_id: str) -> ExplainabilityTrace | None:
        return self._traces.get(conversation_id)

    @property
    def memory_store(self) -> ConversationAgentMemoryStore:
        return self._memory

    async def _run_tool(
        self,
        tool_name: str,
        args: dict[str, Any],
        context: ToolExecutionContext,
        executed: list[str],
    ) -> tuple[bool, dict[str, Any], str | None]:
        executed.append(tool_name)
        resp = await self._tools.execute_tool(tool_name, args, context=context)
        if resp.status == ToolResultStatus.SUCCESS:
            return True, dict(resp.data), None
        msg = resp.error.message if resp.error else f"Tool {tool_name} failed."
        return False, {}, msg

    async def _run_nestjs_get(
        self,
        path: str,
        params: dict[str, Any],
        context: ToolExecutionContext,
        executed: list[str],
    ) -> tuple[bool, list[dict[str, Any]], int, str | None]:
        executed.append(f"GET {path}")
        try:
            raw = await self._nestjs.get(
                path,
                params=params or None,
                request_id=context.correlation_id,
                correlation_id=context.correlation_id,
                company_id=context.company_id,
                user_id=context.user_id,
                user_role=context.role_name,
                bearer_token=context.bearer_token,
                ai_tool=f"nestjs:{path}",
            )
            items, total, _ = NestJsApiTool.normalize_list_response(raw)
            if not items and isinstance(raw, dict) and raw:
                single = NestJsApiTool.normalize_single_response(raw)
                if single and "data" not in single:
                    items = [single]
                    total = 1
            return True, items, total, None
        except Exception as exc:
            return False, [], 0, str(exc)

    async def _handle_memory_followup(
        self,
        plan: ExecutionPlan,
        detected: DetectedIntent,
        memory: AgentTurnMemory,
        context: ToolExecutionContext,
        tools_executed: list[str],
    ) -> tuple[str, list[dict[str, Any]]] | None:
        intent = plan.intent
        if intent == "followup_extract_field":
            if not memory.last_results:
                return plan.empty_message, []
            refs = [r for r in (_record_ref(item) for item in memory.last_results) if r]
            if not refs:
                return "No REF numbers were present on the stored ERP records.", []
            return "\n".join(refs), memory.last_results

        if intent == "followup_record_question":
            record = (
                memory.selected_record
                or memory.last_shipment
                or memory.last_contract
                or memory.last_invoice
                or (memory.last_results[0] if memory.last_results else None)
            )
            field = detected.entities.target_field
            if field == "customer":
                cust = _record_customer(record) if record else memory.last_customer
                if not cust and record and isinstance(record.get("buyerId"), int):
                    ok_c, c_data, _ = await self._run_tool(
                        "get_customer",
                        {"partner_id": record["buyerId"]},
                        context,
                        tools_executed,
                    )
                    if ok_c and isinstance(c_data.get("partner"), dict):
                        cust = _record_customer(c_data["partner"])
                if not cust:
                    return (
                        "Customer information is not set on the active ERP record."
                        if record
                        else plan.empty_message
                    ), []
                ref = _record_ref(record) if record else memory.last_ref
                prefix = f"For {ref}, the " if ref else "The "
                return f"{prefix}customer is **{cust}**.", [record] if record else []

            if field == "destination":
                dest = _record_destination(record) if record else memory.last_destination
                if not dest:
                    return (
                        "Destination information is not set on the active ERP record."
                        if record
                        else plan.empty_message
                    ), []
                ref = _record_ref(record) if record else memory.last_ref
                prefix = f"For {ref}, the " if ref else "The "
                return f"{prefix}destination is **{dest}**.", [record] if record else []

            if field == "supplier":
                supplier_name: str | None = None
                if memory.last_purchase_contract:
                    sel = memory.last_purchase_contract.get("seller")
                    if isinstance(sel, dict):
                        supplier_name = sel.get("entityName") or sel.get("name")
                if not supplier_name and record:
                    sel = record.get("seller")
                    if isinstance(sel, dict):
                        supplier_name = sel.get("entityName") or sel.get("name")
                ref = _record_ref(record) if record else memory.last_ref
                if ref and ref.startswith("REF-"):
                    for cand_ref in expand_business_reference_candidates(ref):
                        ok_pc, pc_data, _ = await self._run_tool(
                            "search_purchase_contract",
                            {"business_reference": cand_ref, "limit": 10},
                            context,
                            tools_executed,
                        )
                        if ok_pc and pc_data.get("items"):
                            pc0 = pc_data["items"][0]
                            pc_sel = pc0.get("seller")
                            if isinstance(pc_sel, dict) and pc_sel.get("entityName"):
                                return (
                                    f"For **{cand_ref}**, supplier on Purchase Contract "
                                    f"**{pc0.get('contractNumber', '')}** is "
                                    f"**{pc_sel['entityName']}**."
                                ), [pc0]
                if supplier_name:
                    prefix = f"For {ref}, the " if ref else "The "
                    return f"{prefix}supplier is **{supplier_name}**.", [record] if record else []
                return "No matching records found.", []

            if (
                field == "container"
                and memory.last_shipment
                and isinstance(memory.last_shipment.get("id"), int)
            ):
                ship_id = memory.last_shipment["id"]
                executed_local: list[str] = []
                ok_st, st_items, _, _ = await self._run_nestjs_get(
                    f"/shipments/{ship_id}/stuffing-execution", {}, context, executed_local
                )
                tools_executed.extend(executed_local)
                if ok_st and st_items:
                    return _deterministic_format(
                        records=st_items, module="shipments", detected=detected
                    ), st_items
                return "No matching records found.", []

            if field == "timeline":
                target = memory.last_shipment or record
                if target is None:
                    return plan.empty_message, []
                ref = _record_ref(target) or memory.last_ref or "Active Record"
                timeline_fields = (
                    ("Status", target.get("status")),
                    ("Timeline Status", target.get("timelineStatus")),
                    ("ETD", target.get("etd") or target.get("expectedDepartureDate")),
                    ("ETA", target.get("eta") or target.get("expectedArrivalDate")),
                    ("Stuffing Date", target.get("stuffingDate")),
                    ("B/L Date", target.get("blDate")),
                    ("Shipment Date", target.get("shipmentDate")),
                    ("Vessel", target.get("vesselName")),
                    ("Created At", target.get("createdAt")),
                )
                rows = [f"- **{lbl}:** {val}" for lbl, val in timeline_fields if val]
                if not rows:
                    return f"No timeline dates were populated on **{ref}**.", [target]
                return f"### Timeline for **{ref}**\n" + "\n".join(rows), [target]

            if field == "delay_reason":
                source_list = (
                    [memory.last_shipment] if memory.last_shipment else memory.last_results
                )
                targets = [r for r in source_list if isinstance(r, dict)]
                if not targets:
                    return plan.empty_message, []
                delayed_lines: list[str] = []
                today_s = _today_iso()
                for t in targets[:10]:
                    ref = _record_ref(t) or "Shipment"
                    reason = (
                        t.get("delayReason")
                        or t.get("remarks")
                        or t.get("notes")
                        or t.get("timelineStatus")
                    )
                    etd = t.get("etd") or t.get("shipmentDate") or ""
                    eta = t.get("eta") or ""
                    if _is_record_delayed(t, today_s) or reason:
                        delayed_lines.append(
                            f"- **{ref}**: Status=`{t.get('status')}`, "
                            f"Timeline=`{t.get('timelineStatus') or 'N/A'}`, "
                            f"ETD=`{etd or 'N/A'}`, ETA=`{eta or 'N/A'}`"
                            + (f" — Note: {reason}" if reason else "")
                        )
                if not delayed_lines:
                    return (
                        "None of the active shipment records show overdue dates or delay notes.",
                        targets[:5],
                    )
                return (
                    "### Delay Analysis (Live ERP Dates & Statuses)\n" + "\n".join(delayed_lines)
                ), targets[:5]

            if field == "total_invoice":
                inv_args: dict[str, Any] = {"limit": 50}
                if memory.last_shipment and isinstance(memory.last_shipment.get("id"), int):
                    inv_args["shipment_id"] = memory.last_shipment["id"]
                elif memory.last_contract and isinstance(memory.last_contract.get("id"), int):
                    inv_args["sales_contract_id"] = memory.last_contract["id"]
                elif memory.last_ref:
                    inv_args["business_reference"] = memory.last_ref
                ok_in, in_data, _ = await self._run_tool(
                    "search_invoice", inv_args, context, tools_executed
                )
                in_items = list(in_data.get("items") or []) if ok_in else []
                if not in_items:
                    return "No linked invoices found for the active record.", []
                total_amt = sum(
                    float(it.get("totalAmount") or it.get("amount") or it.get("netAmount") or 0)
                    for it in in_items
                )
                nums = ", ".join(
                    str(it.get("invoiceNumber") or it.get("exportInvoiceNo") or it.get("id"))
                    for it in in_items[:10]
                )
                return (
                    f"Total across **{len(in_items)}** linked invoice(s) ({nums}): "
                    f"**${total_amt:,.2f}**."
                ), in_items

            if field == "export_documents":
                doc_args: dict[str, Any] = {"limit": 50}
                if memory.last_shipment and isinstance(memory.last_shipment.get("id"), int):
                    doc_args["shipmentId"] = memory.last_shipment["id"]
                elif memory.last_contract and isinstance(memory.last_contract.get("id"), int):
                    doc_args["salesContractId"] = memory.last_contract["id"]
                elif memory.last_ref:
                    doc_args["businessReference"] = memory.last_ref
                _, pl_items, _, _ = await self._run_nestjs_get(
                    "/packing-lists", doc_args, context, tools_executed
                )
                ok_in, in_data, _ = await self._run_tool(
                    "search_invoice",
                    {"business_reference": memory.last_ref} if memory.last_ref else {"limit": 20},
                    context,
                    tools_executed,
                )
                in_items = list(in_data.get("items") or []) if ok_in else []
                combined = [*pl_items, *in_items]
                if not combined:
                    return (
                        "No export documents (packing lists or invoices) found for this record.",
                        [],
                    )
                pl_refs = [
                    str(p.get("packingListNumber") or p.get("packingListNo") or p.get("id"))
                    for p in pl_items[:10]
                ]
                inv_refs = [
                    str(i.get("invoiceNumber") or i.get("exportInvoiceNo") or i.get("id"))
                    for i in in_items[:10]
                ]
                return (
                    f"### Linked Export Documents\n"
                    f"- **Packing Lists ({len(pl_items)}):** {', '.join(pl_refs) or 'None'}\n"
                    f"- **Export Invoices ({len(in_items)}):** {', '.join(inv_refs) or 'None'}"
                ), combined

        if intent == "followup_highest_quantity" and memory.last_results:
            ranked = sorted(memory.last_results, key=_record_quantity, reverse=True)
            best = ranked[0]
            best_qty = _record_quantity(best)
            best_ref = _record_ref(best) or "Record"
            memory.selected_record = best
            if memory.last_module == "sales_contracts":
                memory.last_contract = best
            elif memory.last_module == "shipments":
                memory.last_shipment = best
            await self._memory.save(memory)
            cust = _record_customer(best)
            cust_note = f" (Customer: **{cust}**)" if cust else ""
            return (
                f"**{best_ref}** has the highest quantity: **{best_qty:g} MT**{cust_note}."
            ), [best]

        if intent == "followup_compare":
            curr = memory.last_shipment or memory.selected_record
            other: dict[str, Any] | None = None
            if memory.last_results:
                for item in memory.last_results:
                    if curr is None or item.get("id") != curr.get("id"):
                        other = item
                        break
            if other is None:
                ok_s, s_data, _ = await self._run_tool(
                    "search_shipments",
                    {"tab": "all", "limit": 5},
                    context,
                    tools_executed,
                )
                if ok_s:
                    for item in s_data.get("items") or []:
                        if curr is None or item.get("id") != curr.get("id"):
                            other = item
                            break
            if curr is None or other is None:
                return plan.empty_message, []
            q1 = _record_quantity(curr)
            q2 = _record_quantity(other)
            diff = q1 - q2
            pct = (diff / q2 * 100.0) if q2 > 0 else 0.0
            r1 = _record_ref(curr) or "Current"
            r2 = _record_ref(other) or "Previous"
            md = (
                f"### Shipment Comparison (**{r1}** vs **{r2}**)\n\n"
                "| Field | Current (`" + r1 + "`) | Previous (`" + r2 + "`) |\n"
                "| :--- | :--- | :--- |\n"
                f"| Customer | {_record_customer(curr) or '—'} "
                f"| {_record_customer(other) or '—'} |\n"
                f"| Destination | {_record_destination(curr) or '—'} | "
                f"{_record_destination(other) or '—'} |\n"
                f"| Quantity (MT) | {q1:g} | {q2:g} ({diff:+g} MT / {pct:+.1f}%) |\n"
                f"| Status | {curr.get('status') or '—'} | {other.get('status') or '—'} |\n"
            )
            return md, [curr, other]

        if intent == "followup_sum_quantity" and memory.last_results:
            total_qty = sum(_record_quantity(rec) for rec in memory.last_results)
            unit = "MT"
            return (
                f"Total quantity across **{len(memory.last_results)}** record(s): "
                f"**{total_qty:g} {unit}**."
            ), memory.last_results

        return None

    async def _resolve_employee_lookup(
        self,
        *,
        query_name: str | None,
        attribute: str,
        plan: ExecutionPlan,
        context: ToolExecutionContext,
        executed: list[str],
    ) -> tuple[bool, list[dict[str, Any]], int, list[str], str | None]:
        """Lookup HRMS Employees, Departments, Designations, Managers & RBAC Roles."""
        params: dict[str, Any] = {"limit": 20}
        if query_name:
            params["search"] = query_name
        ok_e, emp_items, emp_total, err_e = await self._run_nestjs_get(
            "/employees", params, context, executed
        )
        if not ok_e:
            return False, [], 0, executed, err_e

        hydrated: list[dict[str, Any]] = []
        for emp in emp_items[:5]:
            emp_id = emp.get("id")
            detail = dict(emp)
            if isinstance(emp_id, int):
                ok_d, d_items, _, _ = await self._run_nestjs_get(
                    f"/employees/{emp_id}", {}, context, executed
                )
                if ok_d and d_items:
                    detail = dict(d_items[0])
            user_obj = detail.get("user") if isinstance(detail.get("user"), dict) else {}
            user_companies = (
                user_obj.get("userCompanies")
                if isinstance(user_obj.get("userCompanies"), list)
                else []
            )
            role_names: list[str] = []
            perm_count = 0
            for uc in user_companies[:3]:
                rid = uc.get("roleId") if isinstance(uc, dict) else None
                if isinstance(rid, int):
                    try:
                        executed.append("GET /GetRoleById")
                        r_raw = await self._nestjs.get(
                            "/GetRoleById",
                            params={"id": rid},
                            request_id=context.correlation_id,
                            correlation_id=context.correlation_id,
                            company_id=context.company_id,
                            user_id=context.user_id,
                            user_role=context.role_name,
                            bearer_token=context.bearer_token,
                            ai_tool="nestjs:/GetRoleById",
                        )
                        if isinstance(r_raw, dict) and r_raw.get("name"):
                            role_names.append(str(r_raw["name"]))
                        if attribute in {"permissions", "permission", "role", "profile"}:
                            executed.append("GET /GetRolePermissions")
                            rp_raw = await self._nestjs.get(
                                "/GetRolePermissions",
                                params={"roleId": rid},
                                request_id=context.correlation_id,
                                correlation_id=context.correlation_id,
                                company_id=context.company_id,
                                user_id=context.user_id,
                                user_role=context.role_name,
                                bearer_token=context.bearer_token,
                                ai_tool="nestjs:/GetRolePermissions",
                            )
                            if isinstance(rp_raw, dict) and isinstance(
                                rp_raw.get("roleActionPermissions"), list
                            ):
                                perm_count += len(rp_raw["roleActionPermissions"])
                    except Exception:
                        pass
            if role_names:
                detail["rbacRoles"] = role_names
            if perm_count:
                detail["rbacPermissionsCount"] = perm_count
            hydrated.append(detail)

        if not hydrated and query_name:
            try:
                executed.append("GET /GetUsers")
                raw_u = await self._nestjs.get(
                    "/GetUsers",
                    params={"search": query_name, "limit": 10},
                    request_id=context.correlation_id,
                    correlation_id=context.correlation_id,
                    company_id=context.company_id,
                    user_id=context.user_id,
                    user_role=context.role_name,
                    bearer_token=context.bearer_token,
                    ai_tool="nestjs:/GetUsers",
                )
                if isinstance(raw_u, dict) and isinstance(raw_u.get("users"), list):
                    hydrated = [u for u in raw_u["users"] if isinstance(u, dict)]
            except Exception:
                pass

        # Enterprise Fuzzy/Typo fallback (e.g., "Pallvi" -> "Pallavi")
        if not hydrated and query_name:
            try:
                hits = await self._fuzzy_resolver.resolve(
                    query_name,
                    context=context,
                    target_entities=["Employee", "User"],
                    apis_called=executed,
                )
                for hit in hits[:3]:
                    rec = dict(hit.record)
                    if hit.entity_name == "Employee" and isinstance(rec.get("id"), int):
                        ok_d, d_items, _, _ = await self._run_nestjs_get(
                            f"/employees/{rec['id']}", {}, context, executed
                        )
                        if ok_d and d_items:
                            rec = dict(d_items[0])
                        user_obj = rec.get("user") if isinstance(rec.get("user"), dict) else {}
                        user_companies = (
                            user_obj.get("userCompanies")
                            if isinstance(user_obj.get("userCompanies"), list)
                            else []
                        )
                        role_names: list[str] = []
                        perm_count = 0
                        for uc in user_companies[:3]:
                            rid = uc.get("roleId") if isinstance(uc, dict) else None
                            if isinstance(rid, int):
                                try:
                                    executed.append("GET /GetRoleById")
                                    r_raw = await self._nestjs.get(
                                        "/GetRoleById",
                                        params={"id": rid},
                                        request_id=context.correlation_id,
                                        correlation_id=context.correlation_id,
                                        company_id=context.company_id,
                                        user_id=context.user_id,
                                        user_role=context.role_name,
                                        bearer_token=context.bearer_token,
                                        ai_tool="nestjs:/GetRoleById",
                                    )
                                    if isinstance(r_raw, dict) and r_raw.get("name"):
                                        role_names.append(str(r_raw["name"]))
                                except Exception:
                                    pass
                        if role_names:
                            rec["rbacRoles"] = role_names
                        if perm_count:
                            rec["rbacPermissionsCount"] = perm_count
                    hydrated.append(rec)
            except Exception:
                pass

        if not hydrated:
            plan.empty_message = "No matching records found."
            return True, [], 0, executed, None
        return True, hydrated, len(hydrated), executed, None

    async def _resolve_leave_lookup(
        self,
        *,
        plan: ExecutionPlan,
        ent: ExtractedEntities,
        context: ToolExecutionContext,
        executed: list[str],
    ) -> tuple[bool, list[dict[str, Any]], int, list[str], str | None]:
        """Retrieve exact live Leave Requests & Manager Stats matching Leave Management UI."""
        args = dict(plan.steps[0].arguments)
        count_only = bool(args.pop("count_only", False))
        person_query = args.pop("person_query", None)
        status_filter = args.get("status")

        # Always fetch live stats for exact totals matching ERP Leave Management summary cards
        ok_st, st_items, _, _ = await self._run_nestjs_get(
            "/leave-requests/manager-stats", {}, context, executed
        )
        stats_obj = st_items[0] if (ok_st and st_items and isinstance(st_items[0], dict)) else {}

        if person_query:
            hits = await self._fuzzy_resolver.resolve(
                str(person_query),
                context=context,
                target_entities=["Employee", "User"],
                apis_called=executed,
            )
            if hits:
                first_hit = hits[0]
                if first_hit.entity_name == "Employee" and first_hit.record.get("id"):
                    args["employeeId"] = first_hit.record["id"]
                elif first_hit.extra_ids.get("employeeId"):
                    args["employeeId"] = first_hit.extra_ids["employeeId"]
                else:
                    args["search"] = str(person_query)
            else:
                args["search"] = str(person_query)

        if count_only and stats_obj and not person_query:
            if status_filter == "PENDING" and "pending" in stats_obj:
                return True, [{"leaveStats": stats_obj}], int(stats_obj["pending"]), executed, None
            if status_filter == "APPROVED" and "approved" in stats_obj:
                return True, [{"leaveStats": stats_obj}], int(stats_obj["approved"]), executed, None
            if status_filter == "REJECTED" and "rejected" in stats_obj:
                return True, [{"leaveStats": stats_obj}], int(stats_obj["rejected"]), executed, None
            if "totalRequests" in stats_obj:
                return (
                    True,
                    [{"leaveStats": stats_obj}],
                    int(stats_obj["totalRequests"]),
                    executed,
                    None,
                )

        try:
            items, total, pages = await NestJsApiTool.fetch_all_pages(
                self._nestjs,
                "/leave-requests",
                context,
                params={k: v for k, v in args.items() if k != "limit"},
                page_size=100,
                ai_tool="nestjs:/leave-requests",
            )
            executed.append("GET /leave-requests" + (f" (pages={pages})" if pages > 1 else ""))
        except Exception as exc:
            return False, [], 0, executed, str(exc)

        if stats_obj and items:
            # Attach exact summary stats on metadata note for count verification
            plan.resolution_note = (
                f"LeaveStats: total={stats_obj.get('totalRequests')}, "
                f"pending={stats_obj.get('pending')}, approved={stats_obj.get('approved')}, "
                f"rejected={stats_obj.get('rejected')}, "
                f"onLeaveToday={stats_obj.get('onLeaveToday')}"
            )
        return True, items, total or len(items), executed, None

    async def _resolve_enquiries_lookup(
        self,
        *,
        plan: ExecutionPlan,
        ent: ExtractedEntities,
        context: ToolExecutionContext,
        executed: list[str],
    ) -> tuple[bool, list[dict[str, Any]], int, list[str], str | None]:
        """Resolve enquiries (optionally cross-linked to Employee/User createdBy or Partner)."""
        args = dict(plan.steps[0].arguments)
        person_or_cust = ent.customer_name or ent.employee_name
        if not person_or_cust:
            if plan.intent == "followup_count":
                return await self._run_nestjs_get("/enquiries", {"limit": 1}, context, executed)
            items, total, pages = await NestJsApiTool.fetch_all_pages(
                self._nestjs,
                "/enquiries",
                context,
                params={k: v for k, v in args.items() if k != "limit"},
                page_size=100,
                ai_tool="nestjs:/enquiries",
            )
            executed.append("GET /enquiries" + (f" (pages={pages})" if pages > 1 else ""))
            return True, items, total or len(items), executed, None

        hits = await self._fuzzy_resolver.resolve(
            person_or_cust,
            context=context,
            target_entities=["Employee", "User", "Partner"],
            apis_called=executed,
        )
        if not hits:
            plan.empty_message = f"No employee or customer named {person_or_cust} was found."
            return True, [], 0, executed, None

        by_enq_id: dict[str, dict[str, Any]] = {}
        matched_labels: list[str] = []
        seen_queries: set[tuple[str, str]] = set()
        for hit in hits[:5]:
            matched_labels.append(hit.display_name)
            q_params: dict[str, Any] = {}
            if hit.entity_name == "Partner":
                q_params["partnerId"] = hit.record_id
            else:
                uid = (
                    hit.record_id
                    if hit.entity_name == "User"
                    else hit.extra_ids.get("userId")
                )
                if uid:
                    q_params["createdBy"] = uid
            if not q_params:
                continue
            q_sig = tuple(sorted((k, str(v)) for k, v in q_params.items()))
            if q_sig in seen_queries:
                continue
            seen_queries.add(q_sig)
            items, _, pages = await NestJsApiTool.fetch_all_pages(
                self._nestjs,
                "/enquiries",
                context,
                params=q_params,
                page_size=100,
                ai_tool="nestjs:/enquiries",
            )
            executed.append("GET /enquiries" + (f" (pages={pages})" if pages > 1 else ""))
            for enq in items:
                if enq.get("id") is not None:
                    by_enq_id[str(enq["id"])] = enq

        records = sorted(
            by_enq_id.values(),
            key=lambda r: (
                str(r.get("createdAt") or r.get("enquiryDate") or ""),
                str(r.get("id") or ""),
            ),
            reverse=True,
        )
        plan.resolution_note = f"Resolved {', '.join(dict.fromkeys(matched_labels[:3]))}"
        return True, records, len(records), executed, None

    async def _resolve_ref_attribute(
        self,
        *,
        raw_ref: str,
        field: str,
        plan: ExecutionPlan,
        context: ToolExecutionContext,
        executed: list[str],
    ) -> tuple[bool, list[dict[str, Any]], int, list[str], str | None]:
        """Resolve linked Shipment/Contract/Supplier/PackingList/Freight/Container for a REF."""
        candidates = expand_business_reference_candidates(raw_ref)

        if field == "supplier":
            for cand in candidates:
                ok_pc, pc_data, err_pc = await self._run_tool(
                    "search_purchase_contract",
                    {"business_reference": cand, "limit": 10},
                    context,
                    executed,
                )
                if not ok_pc:
                    return False, [], 0, executed, err_pc
                pc_items = list(pc_data.get("items") or [])
                if pc_items:
                    first_pc = pc_items[0]
                    if isinstance(first_pc.get("id"), int):
                        ok_d, d_data, _ = await self._run_tool(
                            "get_purchase_contract",
                            {"contract_id": first_pc["id"]},
                            context,
                            executed,
                        )
                        if ok_d and isinstance(d_data.get("contract"), dict):
                            return True, [d_data["contract"]], 1, executed, None
                    return True, pc_items, len(pc_items), executed, None
            for cand in candidates:
                ok_sc, sc_data, _ = await self._run_tool(
                    "search_sales_contract",
                    {"business_reference": cand, "limit": 5},
                    context,
                    executed,
                )
                if ok_sc and sc_data.get("items"):
                    sc0 = sc_data["items"][0]
                    if isinstance(sc0.get("id"), int):
                        ok_d, d_data, _ = await self._run_tool(
                            "get_sales_contract", {"contract_id": sc0["id"]}, context, executed
                        )
                        if ok_d and isinstance(d_data.get("contract"), dict):
                            return True, [d_data["contract"]], 1, executed, None
            return True, [], 0, executed, None

        if field == "sales_contract":
            for cand in candidates:
                ok_sc, sc_data, err_sc = await self._run_tool(
                    "search_sales_contract",
                    {"business_reference": cand, "limit": 10},
                    context,
                    executed,
                )
                if not ok_sc:
                    return False, [], 0, executed, err_sc
                sc_items = list(sc_data.get("items") or [])
                if sc_items:
                    if isinstance(sc_items[0].get("id"), int):
                        ok_d, d_data, _ = await self._run_tool(
                            "get_sales_contract",
                            {"contract_id": sc_items[0]["id"]},
                            context,
                            executed,
                        )
                        if ok_d and isinstance(d_data.get("contract"), dict):
                            return True, [d_data["contract"]], 1, executed, None
                    return True, sc_items, len(sc_items), executed, None
            return True, [], 0, executed, None

        if field == "packing_list":
            for cand in candidates:
                ok_pl, pl_items, pl_total, err_pl = await self._run_nestjs_get(
                    "/packing-lists", {"businessReference": cand, "limit": 20}, context, executed
                )
                if not ok_pl:
                    return False, [], 0, executed, err_pl
                if pl_items:
                    return True, pl_items, pl_total or len(pl_items), executed, None
            return True, [], 0, executed, None

        if field == "invoice":
            for cand in candidates:
                ok_in, in_data, err_in = await self._run_tool(
                    "search_invoice",
                    {"business_reference": cand, "limit": 20},
                    context,
                    executed,
                )
                if not ok_in:
                    return False, [], 0, executed, err_in
                in_items = list(in_data.get("items") or [])
                if in_items:
                    return True, in_items, int(in_data.get("total", len(in_items))), executed, None
            return True, [], 0, executed, None

        if field == "freight":
            for cand in candidates:
                ok_f, f_items, f_total, err_f = await self._run_nestjs_get(
                    "/logistics/quotes",
                    {"businessReference": cand, "limit": 20},
                    context,
                    executed,
                )
                if not ok_f:
                    return False, [], 0, executed, err_f
                if f_items:
                    return True, f_items, f_total or len(f_items), executed, None
            return True, [], 0, executed, None

        # customer / buyer / container -> resolve Shipment(s) first
        for cand in candidates:
            ok_s, s_data, err_s = await self._run_tool(
                "search_shipments",
                {"business_reference": cand, "tab": "all", "limit": 10},
                context,
                executed,
            )
            if not ok_s:
                return False, [], 0, executed, err_s
            s_items = list(s_data.get("items") or [])
            if s_items:
                first_id = s_items[0].get("id")
                if field == "container" and isinstance(first_id, int):
                    ok_st, st_items, _, _ = await self._run_nestjs_get(
                        f"/shipments/{first_id}/stuffing-execution", {}, context, executed
                    )
                    if ok_st and st_items:
                        rec = dict(st_items[0])
                        rec["noOfContainers"] = s_items[0].get("noOfContainers")
                        rec["businessReference"] = cand
                        return True, [rec], 1, executed, None
                if isinstance(first_id, int):
                    ok_d, d_data, _ = await self._run_tool(
                        "get_shipment", {"shipment_id": first_id}, context, executed
                    )
                    if ok_d and isinstance(d_data.get("shipment"), dict):
                        return True, [d_data["shipment"]], 1, executed, None
                return True, s_items, len(s_items), executed, None
        return True, [], 0, executed, None

    async def _resolve_invoices_for_customer(
        self,
        *,
        customer_name: str,
        context: ToolExecutionContext,
        executed: list[str],
    ) -> tuple[bool, list[dict[str, Any]], int, list[str], str | None]:
        """Resolve Partner -> Contracts -> Export Invoices (or search fallback)."""
        cleaned = " ".join(customer_name.strip().split())
        ok_p, p_data, err_p = await self._run_tool(
            "search_customer",
            {"query": cleaned, "include_all_roles": True, "limit": 15},
            context,
            executed,
        )
        if not ok_p:
            return False, [], 0, executed, err_p
        partners = list(p_data.get("items") or [])
        by_inv_id: dict[int, dict[str, Any]] = {}
        contract_ids: list[int] = []
        for partner in partners[:5]:
            pid = partner.get("id")
            if isinstance(pid, int):
                ok_sc, sc_data, _ = await self._run_tool(
                    "search_sales_contract", {"partner_id": pid, "limit": 50}, context, executed
                )
                if ok_sc:
                    for sc in sc_data.get("items") or []:
                        if isinstance(sc.get("id"), int):
                            contract_ids.append(sc["id"])
        for cid in contract_ids[:20]:
            ok_i, i_data, err_i = await self._run_tool(
                "search_invoice", {"sales_contract_id": cid, "limit": 50}, context, executed
            )
            if not ok_i:
                return False, [], 0, executed, err_i
            for inv in i_data.get("items") or []:
                if isinstance(inv.get("id"), int):
                    by_inv_id[inv["id"]] = inv
        if not contract_ids:
            ok_q, q_data, err_q = await self._run_tool(
                "search_invoice", {"query": cleaned, "limit": 50}, context, executed
            )
            if not ok_q:
                return False, [], 0, executed, err_q
            for inv in q_data.get("items") or []:
                if isinstance(inv.get("id"), int):
                    by_inv_id[inv["id"]] = inv
        records = list(by_inv_id.values())
        return True, records, len(records), executed, None

    async def _resolve_contracts_for_entity_query(
        self,
        *,
        query_name: str,
        plan: ExecutionPlan,
        ent: ExtractedEntities,
        context: ToolExecutionContext,
        executed: list[str],
    ) -> tuple[bool, list[dict[str, Any]], int, list[str], str | None]:
        """Resolve Partners/Contacts, Companies, and Users before querying linked contracts."""
        cleaned = " ".join(query_name.strip().split())

        # Step 1a: Partners (Customers, Buyers, Sellers, Partner Contacts across all roles)
        ok_p, p_data, err_p = await self._run_tool(
            "search_customer",
            {"query": cleaned, "include_all_roles": True, "limit": 25},
            context,
            executed,
        )
        if not ok_p:
            return False, [], 0, executed, err_p
        partners = list(p_data.get("items") or [])

        # Step 1b: Companies (e.g., "AGRICOM" -> "Agricom Impex Pvt. Ltd.")
        companies: list[dict[str, Any]] = []
        ok_co, co_items, _, _ = await self._run_nestjs_get(
            "/companies", {"search": cleaned, "limit": 20}, context, executed
        )
        if ok_co:
            companies = co_items

        # Step 1c: Sales Executives / Users (e.g., "Pallavi" -> "PALLAVI KHANDAIT BHAKTE")
        users: list[dict[str, Any]] = []
        try:
            executed.append("GET /GetUsers")
            raw_u = await self._nestjs.get(
                "/GetUsers",
                params={"search": cleaned, "limit": 20},
                request_id=context.correlation_id,
                correlation_id=context.correlation_id,
                company_id=context.company_id,
                user_id=context.user_id,
                user_role=context.role_name,
                bearer_token=context.bearer_token,
                ai_tool="nestjs:/GetUsers",
            )
            if isinstance(raw_u, dict) and isinstance(raw_u.get("users"), list):
                users = [u for u in raw_u["users"] if isinstance(u, dict)]
        except Exception:
            users = []

        if not partners and not companies and not users:
            # Fuzzy/Typo fallback across Partners/Employees/Users/Companies (e.g., "Pallvi")
            fuzzy_hits = await self._fuzzy_resolver.resolve(
                cleaned,
                context=context,
                target_entities=["Partner", "Employee", "User", "Company"],
                apis_called=executed,
            )
            for hit in fuzzy_hits[:5]:
                if hit.entity_name == "Partner":
                    partners.append(hit.record)
                elif hit.entity_name == "Company":
                    companies.append(hit.record)
                elif hit.entity_name == "User":
                    users.append(hit.record)
                elif hit.entity_name == "Employee":
                    uid = hit.extra_ids.get("userId")
                    if uid:
                        users.append({"id": uid, "name": hit.display_name})

        if not partners and not companies and not users:
            # Destination fallback when someone asks "Contracts for Dubai"
            ok_dest, sc_dest_data, _ = await self._run_tool(
                "search_sales_contract", {"limit": 100}, context, executed
            )
            if ok_dest:
                clower = cleaned.lower()
                dest_matches = [
                    sc
                    for sc in (sc_dest_data.get("items") or [])
                    if clower in str(sc.get("destinationCountry") or "").lower()
                    or clower in str(sc.get("portOfDischarge") or "").lower()
                    or clower in str(sc.get("deliveryPlace") or "").lower()
                    or clower in str(sc.get("enquiryDestination") or "").lower()
                ]
                if dest_matches:
                    return True, dest_matches, len(dest_matches), executed, None
            plan.empty_message = f"No customer named {cleaned} exists."
            return True, [], 0, executed, None

        # Step 2: Query linked sales contracts by resolved ERP IDs only (zero free-text search)
        by_contract_id: dict[int, dict[str, Any]] = {}
        matched_labels: list[str] = []

        for partner in partners[:10]:
            pid = partner.get("id")
            if isinstance(pid, int):
                if partner.get("entityName"):
                    matched_labels.append(str(partner["entityName"]))
                ok_sc, sc_data, err_sc = await self._run_tool(
                    "search_sales_contract",
                    {
                        "partner_id": pid,
                        **({"status": ent.status} if ent.status else {}),
                        **(
                            {"business_reference": ent.business_reference}
                            if ent.business_reference
                            else {}
                        ),
                        "limit": 50,
                    },
                    context,
                    executed,
                )
                if not ok_sc:
                    return False, [], 0, executed, err_sc
                for item in sc_data.get("items") or []:
                    if isinstance(item.get("id"), int):
                        by_contract_id[item["id"]] = item

        for user in users[:10]:
            uid = user.get("id")
            if isinstance(uid, int):
                if user.get("name"):
                    matched_labels.append(str(user["name"]))
                ok_sc, sc_data, err_sc = await self._run_tool(
                    "search_sales_contract",
                    {
                        "sales_executive_id": uid,
                        **({"status": ent.status} if ent.status else {}),
                        "limit": 50,
                    },
                    context,
                    executed,
                )
                if not ok_sc:
                    return False, [], 0, executed, err_sc
                for item in sc_data.get("items") or []:
                    if isinstance(item.get("id"), int):
                        by_contract_id[item["id"]] = item

        for comp in companies[:5]:
            cid = comp.get("id")
            if isinstance(cid, int):
                if comp.get("name"):
                    matched_labels.append(str(comp["name"]))
                ok_sc, sc_data, err_sc = await self._run_tool(
                    "search_sales_contract",
                    {
                        "company_id": cid,
                        **({"status": ent.status} if ent.status else {}),
                        "limit": 50,
                    },
                    context,
                    executed,
                )
                if not ok_sc:
                    return False, [], 0, executed, err_sc
                for item in sc_data.get("items") or []:
                    if isinstance(item.get("id"), int):
                        by_contract_id[item["id"]] = item

        records = sorted(
            by_contract_id.values(),
            key=lambda r: int(r.get("id", 0)),
            reverse=True,
        )
        matched_sources: list[str] = []
        if partners:
            p_names = [str(p.get("entityName")) for p in partners[:5] if p.get("entityName")]
            if p_names:
                matched_sources.append(f"Partner(s): {', '.join(p_names)}")
        if companies:
            c_names = [str(c.get("name")) for c in companies[:3] if c.get("name")]
            if c_names:
                matched_sources.append(f"Company(s): {', '.join(c_names)}")
        if users:
            u_names = [str(u.get("name")) for u in users[:3] if u.get("name")]
            if u_names:
                matched_sources.append(f"Sales Executive(s): {', '.join(u_names)}")
        if matched_sources:
            plan.resolution_note = " | ".join(matched_sources)

        if not records:
            uniq_labels = list(dict.fromkeys(matched_labels))[:5]
            label_str = ", ".join(uniq_labels) if uniq_labels else cleaned
            plan.empty_message = (
                f"Found matching ERP entity ({label_str}), "
                "but no linked sales contracts exist for them."
            )
            return True, [], 0, executed, None

        return True, records, len(records), executed, None

    async def _execute_live_plan(
        self,
        plan: ExecutionPlan,
        detected: DetectedIntent,
        memory: AgentTurnMemory,
        context: ToolExecutionContext,
    ) -> tuple[bool, list[dict[str, Any]], int, list[str], str | None]:
        """Execute planned live tools/NestJS calls and return (ok, records, total, tools, err)."""
        executed: list[str] = []
        ent = detected.entities
        records: list[dict[str, Any]] = []
        total = 0

        # Leave Management Lookup ("Show pending leaves", "Show approved leaves", "Count leaves")
        if plan.intent == "leave_lookup":
            return await self._resolve_leave_lookup(
                plan=plan,
                ent=ent,
                context=context,
                executed=executed,
            )

        # Enquiries Lookup ("Show enquiries", "Pallavi enquiries")
        if plan.intent == "search_enquiries" or (
            plan.intent == "followup_count" and plan.module == "enquiries"
        ):
            return await self._resolve_enquiries_lookup(
                plan=plan,
                ent=ent,
                context=context,
                executed=executed,
            )

        # Employee / HRMS Lookup ("Who is Pallavi", "Check role of Pallavi", etc.)
        if plan.intent == "employee_lookup":
            return await self._resolve_employee_lookup(
                query_name=ent.employee_name,
                attribute=ent.target_field or "profile",
                plan=plan,
                context=context,
                executed=executed,
            )

        # Business-Reference Scoped Relationships (Customer/Buyer/Supplier/Container of REF)
        if plan.intent == "ref_attribute" and ent.business_reference:
            return await self._resolve_ref_attribute(
                raw_ref=ent.business_reference,
                field=ent.target_field or "customer",
                plan=plan,
                context=context,
                executed=executed,
            )

        # Invoices by Customer/Partner ("Invoices of VELES")
        if plan.intent == "search_invoices" and ent.customer_name:
            return await self._resolve_invoices_for_customer(
                customer_name=ent.customer_name,
                context=context,
                executed=executed,
            )

        # Multi-Entity Resolution -> Contracts ("Show contracts of Pallavi/VELES/AGRICOM")
        # Never search sales contracts directly by customer text: resolve Partners/Contacts,
        # Companies, and Sales Executives/Users first via NestJS, then fetch by actual IDs.
        if plan.intent == "search_sales_contracts" and ent.customer_name:
            return await self._resolve_contracts_for_entity_query(
                query_name=ent.customer_name,
                plan=plan,
                ent=ent,
                context=context,
                executed=executed,
            )

        # Product/Commodity Sales Contracts ("Golden Linseed contracts")
        if plan.intent == "search_sales_contracts" and ent.product_name:
            ok_p, p_data, err_p = await self._run_tool(
                "search_product", {"query": ent.product_name, "limit": 10}, context, executed
            )
            if not ok_p:
                return False, [], 0, executed, err_p
            prods = list(p_data.get("items") or [])
            prod_ids = {p["id"] for p in prods if isinstance(p.get("id"), int)}
            ok_sc, sc_data, err_sc = await self._run_tool(
                "search_sales_contract", {"limit": 100}, context, executed
            )
            if not ok_sc:
                return False, [], 0, executed, err_sc
            pname_l = ent.product_name.lower()
            matched_scs = []
            for sc in sc_data.get("items") or []:
                for item in sc.get("items") or []:
                    it_pid = item.get("productId")
                    it_name = str((item.get("product") or {}).get("name") or "").lower()
                    if (it_pid in prod_ids) or (pname_l in it_name):
                        matched_scs.append(sc)
                        break
            return True, matched_scs, len(matched_scs), executed, None

        # Customer or Product filtered Shipments ("Shipments for First Global", etc.)
        if plan.intent == "search_shipments" and (ent.customer_name or ent.product_name):
            s_args = dict(plan.steps[0].arguments)
            s_args["tab"] = s_args.get("tab") or "all"
            if ent.customer_name:
                ok_c, c_data, err_c = await self._run_tool(
                    "search_customer",
                    {"query": ent.customer_name, "include_all_roles": True, "limit": 10},
                    context,
                    executed,
                )
                if not ok_c:
                    return False, [], 0, executed, err_c
                custs = list(c_data.get("items") or [])
                if not custs:
                    fuzzy_custs = await self._fuzzy_resolver.resolve(
                        ent.customer_name,
                        context=context,
                        target_entities=["Partner", "Company"],
                        apis_called=executed,
                    )
                    custs = [h.record for h in fuzzy_custs]
                if custs and isinstance(custs[0].get("id"), int):
                    s_args["buyer_id"] = custs[0]["id"]
                else:
                    s_args["query"] = ent.customer_name
            if ent.product_name:
                ok_pr, pr_data, err_pr = await self._run_tool(
                    "search_product", {"query": ent.product_name, "limit": 10}, context, executed
                )
                if not ok_pr:
                    return False, [], 0, executed, err_pr
                pr_items = list(pr_data.get("items") or [])
                if pr_items and isinstance(pr_items[0].get("id"), int):
                    s_args["product_id"] = pr_items[0]["id"]
                else:
                    s_args["query"] = ent.product_name
            ok_sh, sh_data, err_sh = await self._run_tool(
                "search_shipments", s_args, context, executed
            )
            if not ok_sh:
                return False, [], 0, executed, err_sh
            items = list(sh_data.get("items") or [])
            if not items and s_args.get("tab") != "all":
                retry_args = {**s_args, "tab": "all"}
                ok_sh2, sh_data2, _ = await self._run_tool(
                    "search_shipments", retry_args, context, executed
                )
                if ok_sh2 and sh_data2.get("items"):
                    sh_data = sh_data2
                    items = list(sh_data2.get("items") or [])
            return True, items, int(sh_data.get("total", len(items))), executed, None

        # Open Reference ("REF-00018", "REF-000025", "SC-00052", "agpl.1912627/3/C1/JUL/26")
        if plan.intent == "open_reference":
            step = plan.steps[0]
            if step.source == "tool":
                items: list[dict[str, Any]] = []
                active_module = plan.module or "shipments"
                ref_candidates = (
                    expand_business_reference_candidates(ent.business_reference)
                    if ent.business_reference and step.arguments.get("business_reference")
                    else [None]
                )
                for cand_ref in ref_candidates:
                    step_args = dict(step.arguments)
                    if cand_ref:
                        step_args["business_reference"] = cand_ref
                    ok, data, err = await self._run_tool(step.name, step_args, context, executed)
                    if not ok:
                        return False, [], 0, executed, err
                    items = list(data.get("items") or [])
                    if (
                        not items
                        and step.name == "search_shipments"
                        and step_args.get("tab") != "all"
                    ):
                        ok2, data2, _ = await self._run_tool(
                            step.name, {**step_args, "tab": "all"}, context, executed
                        )
                        if ok2:
                            items = list(data2.get("items") or [])
                    if (
                        not items
                        and step.name == "search_shipments"
                        and ent.shipment_number
                        and "/" in ent.shipment_number
                    ):
                        prefix_ref = ent.shipment_number.split("/", 1)[0]
                        ok3, data3, _ = await self._run_tool(
                            "search_shipments",
                            {"query": prefix_ref, "tab": "all", "limit": 20},
                            context,
                            executed,
                        )
                        if ok3:
                            items = list(data3.get("items") or [])
                    if items:
                        break
                    if cand_ref:
                        ok_sc, sc_data, _ = await self._run_tool(
                            "search_sales_contract",
                            {"business_reference": cand_ref},
                            context,
                            executed,
                        )
                        if ok_sc and sc_data.get("items"):
                            items = list(sc_data["items"])
                            active_module = "sales_contracts"
                            plan.module = active_module
                            break

                if not items:
                    return True, [], 0, executed, None

                # Hydrate single detailed record via get_* when integer id exists
                first = items[0]
                rec_id = first.get("id")
                if isinstance(rec_id, int):
                    detail_map = {
                        "shipments": ("get_shipment", "shipment_id", "shipment"),
                        "sales_contracts": ("get_sales_contract", "contract_id", "contract"),
                        "purchase_contracts": ("get_purchase_contract", "contract_id", "contract"),
                        "invoices": ("get_invoice", "invoice_id", "invoice"),
                    }
                    if active_module in detail_map:
                        g_tool, g_key, g_out = detail_map[active_module]
                        ok_d, d_data, _ = await self._run_tool(
                            g_tool, {g_key: rec_id}, context, executed
                        )
                        if ok_d and isinstance(d_data.get(g_out), dict):
                            return True, [d_data[g_out]], 1, executed, None
                return True, [first], 1, executed, None

        # Freight for shipment REF-XXXXXX
        if plan.intent == "get_freight":
            params = dict(plan.steps[0].arguments)
            ref_list = (
                expand_business_reference_candidates(ent.business_reference)
                if ent.business_reference
                else []
            )
            matched_ref = ref_list[0] if ref_list else None
            if ref_list:
                for cand_ref in ref_list:
                    ok_s, s_data, _ = await self._run_tool(
                        "search_shipments",
                        {"business_reference": cand_ref, "tab": "all", "limit": 5},
                        context,
                        executed,
                    )
                    if ok_s and s_data.get("items"):
                        matched_ref = cand_ref
                        params["businessReference"] = cand_ref
                        if isinstance(s_data["items"][0].get("id"), int):
                            params["shipmentId"] = s_data["items"][0]["id"]
                        break
            ok_f, f_items, f_total, err_f = await self._run_nestjs_get(
                "/logistics/quotes", params, context, executed
            )
            if not ok_f:
                return False, [], 0, executed, err_f
            if f_items and matched_ref:
                matched = [
                    it
                    for it in f_items
                    if not it.get("businessReference")
                    or str(it.get("businessReference")).upper() in set(ref_list)
                ]
                if matched:
                    f_items = matched
            return True, f_items, f_total or len(f_items), executed, None

        # Standard single-step plan (Tool or NestJS)
        step = plan.steps[0]
        if step.source == "tool":
            ok, data, err = await self._run_tool(step.name, step.arguments, context, executed)
            if not ok:
                return False, [], 0, executed, err

            if "items" in data:
                records = list(data.get("items") or [])
                total = int(data.get("total", len(records)))
                if (
                    not records
                    and step.name == "search_shipments"
                    and step.arguments.get("tab") != "all"
                    and not ent.tab
                ):
                    ok_all, data_all, _ = await self._run_tool(
                        "search_shipments",
                        {**step.arguments, "tab": "all"},
                        context,
                        executed,
                    )
                    if ok_all and data_all.get("items"):
                        records = list(data_all.get("items") or [])
                        total = int(data_all.get("total", len(records)))
            else:
                for key in ("shipment", "contract", "invoice", "partner", "product", "summary"):
                    if isinstance(data.get(key), dict):
                        records = [data[key]]
                        total = 1
                        break

            # Special post-processing for delayed / destination / today filters
            today = _today_iso()
            if plan.intent == "followup_delayed":
                if not records:
                    ok_all, all_data, _ = await self._run_tool(
                        "search_shipments", {"limit": 50}, context, executed
                    )
                    if ok_all:
                        records = [
                            r for r in (all_data.get("items") or []) if _is_record_delayed(r, today)
                        ]
                else:
                    records = [r for r in records if _is_record_delayed(r, today)] or records
                total = len(records)

            if ent.destination and plan.module == "shipments":
                filtered_dest = [
                    r for r in records if _record_matches_destination(r, ent.destination)
                ]
                records = filtered_dest
                total = len(records)

            if ent.date_filter == "today" and records:
                records = [r for r in records if _record_created_today(r, today)]
                total = len(records)
            elif ent.date_filter == "this_month" and records:
                ym = today[:7]
                records = [
                    r
                    for r in records
                    if ym
                    in str(
                        r.get("contractDate") or r.get("shipmentDate") or r.get("createdAt") or ""
                    )
                ]
                total = len(records)

            if plan.intent == "open_ordinal" and step.name in {
                "search_shipments",
                "search_sales_contract",
            }:
                idx = ent.ordinal_index if ent.ordinal_index is not None else 0
                if records and -len(records) <= idx < len(records):
                    chosen = records[idx]
                    rec_id = chosen.get("id")
                    if isinstance(rec_id, int):
                        if step.name == "search_shipments":
                            ok_d, d_data, _ = await self._run_tool(
                                "get_shipment", {"shipment_id": rec_id}, context, executed
                            )
                            if ok_d and isinstance(d_data.get("shipment"), dict):
                                return True, [d_data["shipment"]], 1, executed, None
                        else:
                            ok_d, d_data, _ = await self._run_tool(
                                "get_sales_contract", {"contract_id": rec_id}, context, executed
                            )
                            if ok_d and isinstance(d_data.get("contract"), dict):
                                return True, [d_data["contract"]], 1, executed, None
                    return True, [chosen], 1, executed, None

            if (
                plan.intent == "search_invoices"
                and not records
                and isinstance(memory.last_contract, dict)
                and isinstance(memory.last_contract.get("id"), int)
                and step.arguments.get("shipment_id") is not None
            ):
                ok_fb, fb_data, _ = await self._run_tool(
                    "search_invoice",
                    {"sales_contract_id": memory.last_contract["id"], "limit": 50},
                    context,
                    executed,
                )
                if ok_fb and fb_data.get("items"):
                    records = list(fb_data["items"])
                    total = int(fb_data.get("total", len(records)))

            if plan.intent == "search_containers":
                extracted_containers: list[dict[str, Any]] = []
                for ship in records:
                    for c_item in ship.get("containers") or []:
                        if isinstance(c_item, dict):
                            extracted_containers.append(
                                {**c_item, "businessReference": ship.get("businessReference")}
                            )
                if extracted_containers:
                    records = extracted_containers
                    total = len(records)

            return True, records, total, executed, None

        # NestJS list endpoint (packing-lists, enquiries, sales orders report)
        ok_n, n_items, n_total, err_n = await self._run_nestjs_get(
            step.name, step.arguments, context, executed
        )
        return ok_n, n_items, n_total, executed, err_n

    async def _execute_plan_or_filter(
        self,
        plan: ExecutionPlan,
        detected: DetectedIntent,
        memory: AgentTurnMemory | None,
        context: ToolExecutionContext,
    ) -> tuple[bool, list[dict[str, Any]], int, list[str], str | None]:
        """Execute memory filter follow-up or live NestJS/tool plan via ERPAgent."""
        ent = detected.entities
        if (
            plan.intent == "followup_filter_list"
            and ent.destination
            and memory is not None
            and memory.last_results
        ):
            filtered = [
                r for r in memory.last_results if _record_matches_destination(r, ent.destination)
            ]
            if filtered:
                return True, filtered, len(filtered), ["memory_filter"], None
            return await self._execute_live_plan(
                build_execution_plan(
                    DetectedIntent(
                        intent="search_shipments",
                        is_erp_query=True,
                        entities=ExtractedEntities(destination=ent.destination),
                        module="shipments",
                    ),
                    memory,
                ),
                DetectedIntent(
                    intent="search_shipments",
                    is_erp_query=True,
                    entities=ExtractedEntities(destination=ent.destination),
                    module="shipments",
                ),
                memory,
                context,
            )
        assert memory is not None
        return await self._execute_live_plan(plan, detected, memory, context)

    async def _save_workflow_memory(self, state: AgentWorkflowState) -> None:
        if not state.records:
            return
        plan = state.execution_plan
        detected = state.detected_intent
        if detected is not None:
            ent = detected.entities
            filters_used = {
                k: v
                for k, v in {
                    "status": ent.status,
                    "tab": ent.tab,
                    "destination": ent.destination,
                    "country": ent.country,
                    "customer_name": ent.customer_name,
                    "product_name": ent.product_name,
                    "date_filter": ent.date_filter,
                    "ref": ent.business_reference,
                }.items()
                if v is not None
            }
        else:
            filters_used = {}
        state.filters_applied = filters_used
        module_name = (
            (plan.module if plan and plan.module else None)
            or (state.entities_used[0] if state.entities_used else "shipments")
        )
        await self._memory.update_from_records(
            state.conversation_id,
            tool_name=state.tools_executed[-1]
            if state.tools_executed
            else (plan.intent if plan else "workflow"),
            module=module_name,
            records=state.records[:25],
            total=state.total or len(state.records),
            filters=filters_used,
            company_id=state.context.company_id,
            selected_record=state.records[0] if len(state.records) == 1 else None,
            query=state.message,
        )
        if state.memory is not None and (
            state.memory.last_analytics_metric or state.memory.last_product_filter
        ):
            latest_mem = await self._memory.get(state.conversation_id)
            if state.memory.last_analytics_metric:
                latest_mem.last_analytics_metric = state.memory.last_analytics_metric
            if state.memory.last_product_filter:
                latest_mem.last_product_filter = state.memory.last_product_filter
            await self._memory.save(latest_mem)

    async def _workflow_memory_followup(
        self, state: AgentWorkflowState
    ) -> tuple[str, list[dict[str, Any]]] | None:
        if state.execution_plan is None or state.detected_intent is None or state.memory is None:
            return None
        return await self._handle_memory_followup(
            state.execution_plan,
            state.detected_intent,
            state.memory,
            state.context,
            state.tools_executed,
        )

    async def _workflow_format_response(self, state: AgentWorkflowState) -> None:
        plan = state.execution_plan
        detected = state.detected_intent
        records = state.records
        total = state.total
        ent = detected.entities if detected else ExtractedEntities()

        if not records and not state.rag_context:
            state.response_text = (
                plan.empty_message if plan else "No matching ERP records were found."
            )
            state.provider = "erp-agent"
            state.model_used = "zero-hallucination-guard"
            state.bypassed_llm = True
            return

        if (
            plan
            and plan.intent == "leave_lookup"
            and len(records) == 1
            and "leaveStats" in records[0]
        ):
            ls = records[0]["leaveStats"]
            state.response_text = (
                f"There are **{int(ls.get('totalRequests') or 0)}** "
                f"total leave requests in live ERP "
                f"(**{int(ls.get('pending') or 0)}** Pending, "
                f"**{int(ls.get('approved') or 0)}** Approved, "
                f"**{int(ls.get('rejected') or 0)}** Rejected, "
                f"**{int(ls.get('onLeaveToday') or 0)}** on leave today)."
            )
            state.provider = "erp-agent"
            state.model_used = "live-erp-aggregation"
            state.calculation_method = "live_leave_manager_stats"
            state.total = int(ls.get("totalRequests") or 0)
            state.bypassed_llm = True
            return

        if plan and plan.intent == "followup_count":
            if len(records) == 1 and "pendingCount" in records[0] and "executedCount" in records[0]:
                st = records[0]
                state.response_text = (
                    f"There are **{int(st.get('total') or 0)}** total shipments in live ERP "
                    f"(**{int(st.get('pendingCount') or 0)}** Pending, "
                    f"**{int(st.get('executedCount') or 0)}** Executed / Stuffed)."
                )
                state.provider = "erp-agent"
                state.model_used = "live-erp-aggregation"
                state.total = int(st.get("total") or 0)
                state.bypassed_llm = True
                return
            count_val = total if not (ent.destination or ent.date_filter) else len(records)
            status_word = ent.tab or ent.status
            status_label = f"{status_word.lower()} " if status_word else ""
            mod_label = (plan.module or "records").replace("_", " ")
            state.response_text = (
                f"There are **{count_val}** {status_label}{mod_label} in live ERP."
            )
            state.provider = "erp-agent"
            state.model_used = "live-erp-aggregation"
            state.calculation_method = "exact_nestjs_total"
            state.total = count_val
            state.bypassed_llm = True
            return

        if ent.ref_only and records:
            refs = [r for rec in records if (r := _record_ref(rec))]
            if not refs:
                state.response_text = "No REF numbers were present on the retrieved ERP records."
                state.total = 0
            else:
                state.response_text = "\n".join(refs)
            state.provider = "erp-agent"
            state.model_used = "live-erp-ref-extractor"
            state.bypassed_llm = True
            return

        if plan and plan.intent == "followup_sum_quantity":
            total_qty = sum(_record_quantity(r) for r in records)
            state.response_text = (
                f"Total quantity across **{len(records)}** live record(s): "
                f"**{total_qty:g} MT**."
            )
            state.provider = "erp-agent"
            state.model_used = "live-erp-aggregation"
            state.bypassed_llm = True
            return

        # Synthesize grounded LLM answer combining ERP live JSON and/or compressed RAG context
        payload_parts: list[str] = [f"User request: {state.message}"]
        if state.rag_context:
            payload_parts.append(
                f"RAG_KNOWLEDGE_CONTEXT (grounded indexed docs):\n{state.rag_context}"
            )
        if records:
            live_payload_dict: dict[str, Any] = {
                "module": plan.module if plan else state.knowledge_mode,
                "intent": plan.intent if plan else state.knowledge_mode,
                "total": total,
                "count_returned": len(records),
                "records": records[:25],
            }
            if plan and plan.resolution_note:
                live_payload_dict["resolved_entities"] = plan.resolution_note
            payload_parts.append(
                "LIVE_ERP_DATA (format accurately, do not add any external data):\n"
                + json.dumps(live_payload_dict, default=str, ensure_ascii=False)
            )

        llm_req = LLMRequest(
            messages=[LLMMessage(role="user", content="\n\n".join(payload_parts))],
            system_instruction=_GROUNDED_SYSTEM_PROMPT,
            model=state.model,
            task=state.task,
        )
        try:
            gen = await self._router.generate(
                llm_req, preferred_provider=state.preferred_provider
            )
            deterministic_backup = (
                _deterministic_format(
                    records=records,
                    module=plan.module if plan else None,
                    detected=detected or DetectedIntent("general_chat", True, ent),
                )
                if records
                else state.rag_context
            )
            val_report = self._validator.validate(
                response_text=gen.text,
                raw_records=records,
                reported_total=total,
                trace=ExplainabilityTrace(
                    conversation_id=state.conversation_id,
                    query=state.message,
                    intent=plan.intent if plan else "hybrid_rag_erp",
                    records_returned=total or len(records),
                ),
                deterministic_fallback_text=deterministic_backup,
                allow_summary_count=bool(
                    (plan and plan.intent == "dashboard_summary")
                    or (state.rag_hits > 0 and not records)
                ),
            )
            state.validation_passed = val_report.passed
            state.validation_warnings = list(val_report.warnings)
            state.response_text = val_report.final_text
            state.provider = "erp-validated" if val_report.remediated else gen.provider
            state.model_used = gen.model
            state.fallback_used = gen.fallback_used
            state.fallback_from = gen.fallback_from
            state.attempts = gen.attempts
            state.prompt_tokens = gen.usage.prompt_tokens
            state.response_tokens = gen.usage.response_tokens
            state.total_tokens = gen.usage.total_tokens
            state.bypassed_llm = False
            state.calculation_method = (
                "hybrid_rag_plus_erp" if (state.rag_hits and records) else "live_erp_llm_formatted"
            )
        except Exception as exc:
            logger.warning(
                "erp_agent_llm_format_fallback",
                intent=plan.intent if plan else state.knowledge_mode,
                error=type(exc).__name__,
            )
            if records:
                state.response_text = _deterministic_format(
                    records=records,
                    module=plan.module if plan else None,
                    detected=detected or DetectedIntent("general_chat", True, ent),
                )
            else:
                state.response_text = f"### Indexed Knowledge Context\n{state.rag_context}"
            state.provider = "erp-agent"
            state.model_used = "deterministic-erp-formatter"
            state.bypassed_llm = True

    def _finalize_trace_and_result(
        self,
        final_state: AgentWorkflowState,
        *,
        elapsed_ms: float,
    ) -> AgentExecutionResult | None:
        if not final_state.handled_as_erp:
            return None

        plan = final_state.execution_plan
        trace = ExplainabilityTrace(
            conversation_id=final_state.conversation_id,
            query=final_state.message,
            intent=plan.intent if plan else final_state.knowledge_mode,
            metadata_version=self._registry.graph.version[:12],
            apis_called=list(final_state.tools_executed),
            entities_used=list(final_state.entities_used),
            relationships_traversed=list(final_state.relationships_traversed),
            filters_applied=dict(final_state.filters_applied),
            pagination_pages=final_state.pagination_pages,
            calculation_method=final_state.calculation_method,
            records_returned=final_state.total or len(final_state.records),
            validation_passed=final_state.validation_passed,
            validation_warnings=list(final_state.validation_warnings),
            final_response_source=final_state.provider,
            execution_time_ms=round(elapsed_ms, 2),
            node_history=list(final_state.node_history),
            agents_invoked=list(final_state.supervisor_agents),
            rag_hits=final_state.rag_hits,
            memory_hits=final_state.memory_hits,
            reflection_loops=max(0, final_state.attempt - 1),
            retry_count=final_state.retry_count,
            tool_scores=[c.to_dict() for c in final_state.ranked_tools],
            execution_graph=list(final_state.execution_graph),
        )
        self._traces[final_state.conversation_id] = trace
        ErpResponseValidator.emit_trace_audit(
            trace,
            company_id=final_state.context.company_id,
            authenticated_user=str(final_state.context.user_id or "system-ai"),
        )
        return AgentExecutionResult(
            handled_as_erp=True,
            response_text=final_state.response_text,
            provider=final_state.provider,
            model=final_state.model_used,
            fallback_used=final_state.fallback_used,
            fallback_from=final_state.fallback_from,
            attempts=final_state.attempts,
            prompt_tokens=final_state.prompt_tokens,
            response_tokens=final_state.response_tokens,
            total_tokens=final_state.total_tokens,
            tools_executed=list(final_state.tools_executed),
            records_returned=final_state.total or len(final_state.records),
            used_memory=final_state.used_memory,
            bypassed_llm=final_state.bypassed_llm,
            checkpoint_id=final_state.checkpoint_id,
            approval_status=final_state.approval_status,
            pending_action=final_state.pending_action,
            self_reflection=final_state.self_reflection or None,
            confidence=final_state.tool_confidence,
        )

    async def handle_query(
        self,
        *,
        message: str,
        conversation_id: str,
        context: ToolExecutionContext,
        preferred_provider: str | None = None,
        model: str | None = None,
        task: TaskType = "chat",
    ) -> AgentExecutionResult | None:
        """Run LangGraph Supervisor workflow with step checkpointing & approval gating."""
        import time

        t0 = time.perf_counter()
        state = AgentWorkflowState(
            conversation_id=conversation_id,
            message=message,
            context=context,
            preferred_provider=preferred_provider,
            model=model,
            task=task,
            thread_id=conversation_id,
        )
        final_state = await self._workflow.ainvoke(
            state,
            checkpointer=self._checkpointer,
            thread_id=conversation_id,
        )
        return self._finalize_trace_and_result(
            final_state, elapsed_ms=(time.perf_counter() - t0) * 1000.0
        )

    async def approve_and_resume(
        self,
        *,
        conversation_id: str,
        approved: bool,
        reviewer: str | None = None,
    ) -> AgentExecutionResult | None:
        """Apply human approval/rejection decision and resume paused LangGraph thread."""
        import time

        t0 = time.perf_counter()
        updated = await self._checkpointer.mark_approval_decision(
            conversation_id,
            approved=approved,
            reviewer=reviewer,
        )
        if updated is None:
            return None
        snap = updated.state_snapshot
        start_at = (
            "formatter"
            if not approved
            else (getattr(snap, "resume_next_node", None) or updated.next_node or "tool_selection")
        )
        final_state = await self._workflow.ainvoke(
            snap,
            checkpointer=self._checkpointer,
            thread_id=conversation_id,
            start_node=start_at,
        )
        return self._finalize_trace_and_result(
            final_state, elapsed_ms=(time.perf_counter() - t0) * 1000.0
        )

    async def get_thread_checkpoints(self, conversation_id: str) -> list[dict[str, Any]]:
        history = await self._checkpointer.list_history(conversation_id)
        return [cp.summary() for cp in history]

    async def stream_query(
        self,
        *,
        message: str,
        conversation_id: str,
        context: ToolExecutionContext,
        preferred_provider: str | None = None,
        model: str | None = None,
        task: TaskType = "chat",
    ) -> AsyncIterator[LLMStreamChunk] | None:
        """Stream live LangGraph node progress, tool events, retrieved data & grounded answer."""
        import time

        t0 = time.perf_counter()
        state = AgentWorkflowState(
            conversation_id=conversation_id,
            message=message,
            context=context,
            preferred_provider=preferred_provider,
            model=model,
            task=task,
            thread_id=conversation_id,
        )
        stream_iter = self._workflow.astream(
            state,
            checkpointer=self._checkpointer,
            thread_id=conversation_id,
        )

        # Advance through memory + planner + approval_gate to decide ERP/RAG vs general chat
        prefetched_events = []
        async for step_ev in stream_iter:
            prefetched_events.append(step_ev)
            if step_ev.node in {"approval_gate", "planner"} and step_ev.next_node == "validation":
                break
            if step_ev.node == "approval_gate" or step_ev.interrupted:
                break

        is_agent_handled = bool(
            state.handled_as_erp
            or state.approval_status == "pending"
            or state.knowledge_mode in {"erp", "rag", "hybrid"}
            or (state.detected_intent and state.detected_intent.is_erp_query)
            or bool(state.records or state.rag_hits)
        )
        if not is_agent_handled:
            async for _ in stream_iter:
                pass
            if not state.handled_as_erp:
                return None

        async def _emit() -> AsyncIterator[LLMStreamChunk]:
            from app.models.schemas.chat import TokenUsage

            def _to_step_chunk(ev: Any) -> LLMStreamChunk:
                return LLMStreamChunk(
                    text="",
                    provider=state.provider,
                    model=state.model_used,
                    event_type="step",
                    event_data={
                        "node": ev.node,
                        "status": ev.status,
                        "elapsed_ms": ev.elapsed_ms,
                        "next_node": ev.next_node,
                        "checkpoint_id": ev.checkpoint_id,
                        "interrupted": ev.interrupted,
                        "agents": list(state.supervisor_agents),
                        "tools": list(state.tools_executed),
                        "records_count": len(state.records),
                        "rag_hits": state.rag_hits,
                    },
                )

            for ev in prefetched_events:
                yield _to_step_chunk(ev)

            async for ev in stream_iter:
                yield _to_step_chunk(ev)
                if ev.node in {"knowledge_retrieval", "parallel_executor"} and (
                    state.records or state.rag_hits
                ):
                    yield LLMStreamChunk(
                        text="",
                        provider=state.provider,
                        model=state.model_used,
                        event_type="retrieved_data",
                        event_data={
                            "records_count": len(state.records),
                            "rag_hits": state.rag_hits,
                            "tools": list(state.tools_executed),
                            "confidence": state.tool_confidence,
                        },
                    )
                if ev.node == "reasoning" and state.self_reflection:
                    yield LLMStreamChunk(
                        text="",
                        provider=state.provider,
                        model=state.model_used,
                        event_type="thinking",
                        event_data={
                            "self_reflection": state.self_reflection,
                            "entities": list(state.entities_used),
                        },
                    )

            res = self._finalize_trace_and_result(
                state, elapsed_ms=(time.perf_counter() - t0) * 1000.0
            )
            if res is None:
                return
            yield LLMStreamChunk(
                text=res.response_text,
                provider=res.provider,
                model=res.model,
                usage=TokenUsage(
                    prompt_tokens=res.prompt_tokens,
                    response_tokens=res.response_tokens,
                    total_tokens=res.total_tokens,
                ),
                fallback_used=res.fallback_used,
                fallback_from=res.fallback_from,
                event_data={
                    "checkpoint_id": res.checkpoint_id,
                    "approval_status": res.approval_status,
                    "pending_action": res.pending_action,
                    "self_reflection": res.self_reflection,
                    "confidence": res.confidence,
                    "erp_tools_used": res.tools_executed,
                    "erp_records_count": res.records_returned,
                },
            )

        return _emit()
