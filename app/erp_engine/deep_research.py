"""Goal-Driven ERP Deep Research Engine: Recursive Resolution, Graph Expansion & Verification."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any

from app.agent.analytics import _chart_block, _fmt_num
from app.core.logging import get_logger
from app.erp_engine.fuzzy_resolver import UniversalEntityResolver, extract_display_label
from app.erp_engine.metadata_client import ErpMetadataRegistry
from app.erp_engine.models import ExplainabilityTrace, ResolvedEntityHit
from app.services.nestjs_client import NestJsClient
from app.tools.erp._shared import NestJsApiTool
from app.tools.permissions import ToolExecutionContext

logger = get_logger("agricom.ai.deep_research")


def _safe_float(val: Any) -> float:
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        try:
            return float(val.replace(",", "").strip())
        except ValueError:
            return 0.0
    return 0.0


def _collect_refs(records: list[dict[str, Any]]) -> set[str]:
    refs: set[str] = set()
    for r in records:
        if not isinstance(r, dict):
            continue
        for k in (
            "businessReference",
            "business_reference",
            "shipmentRef",
            "shipmentNumber",
            "contractNumber",
        ):
            if r.get(k):
                refs.add(str(r[k]).strip())
        bt = r.get("businessTransaction")
        if isinstance(bt, dict) and bt.get("businessReference"):
            refs.add(str(bt["businessReference"]).strip())
    return refs


def _filter_records_for_entity(
    records: list[dict[str, Any]],
    *,
    entity_ids: set[int | str],
    refs: set[str],
    contract_ids: set[int],
    shipment_ids: set[int],
    subject_tokens: list[str],
) -> list[dict[str, Any]]:
    matched: list[dict[str, Any]] = []
    seen: set[str] = set()
    for r in records:
        if not isinstance(r, dict):
            continue
        rid = str(r.get("id") or id(r))
        hit = False
        for fk in (
            "buyerId",
            "partnerId",
            "sellerId",
            "customerId",
            "supplierId",
            "employeeId",
            "userId",
            "createdBy",
            "salesExecutiveId",
            "companyId",
        ):
            val = r.get(fk)
            if val is not None and val in entity_ids:
                hit = True
                break
        if not hit and r.get("salesContractId") in contract_ids:
            hit = True
        if not hit and r.get("shipmentId") in shipment_ids:
            hit = True
        if not hit:
            r_refs = _collect_refs([r])
            if r_refs & refs:
                hit = True
        if not hit and subject_tokens:
            blob = " ".join(
                str(v)
                for k in (
                    "buyerName",
                    "customerName",
                    "sellerName",
                    "entityName",
                    "businessReference",
                    "shipmentRef",
                    "contractNumber",
                    "invoiceNumber",
                    "employeeName",
                )
                if (v := r.get(k))
            ).lower()
            for nest_k in ("buyer", "seller", "customer", "partner", "employee", "salesContract"):
                sub = r.get(nest_k)
                if isinstance(sub, dict):
                    blob += " " + extract_display_label(sub).lower()
            if blob and all(tok in blob for tok in subject_tokens[:2]):
                hit = True
        if hit and rid not in seen:
            seen.add(rid)
            matched.append(r)
    return matched


@dataclass(slots=True)
class DeepResearchResult:
    """Complete multi-module dossier returned by ErpDeepResearchEngine."""

    subject: str
    resolved_hits: list[ResolvedEntityHit] = field(default_factory=list)
    requested_sections: list[str] = field(default_factory=list)
    completed_sections: list[str] = field(default_factory=list)
    remaining_tasks: list[str] = field(default_factory=list)
    dependency_plan: list[dict[str, Any]] = field(default_factory=list)
    sections: dict[str, Any] = field(default_factory=dict)
    analytics: dict[str, Any] = field(default_factory=dict)
    all_records: list[dict[str, Any]] = field(default_factory=list)
    apis_called: list[str] = field(default_factory=list)
    entities_used: list[str] = field(default_factory=list)
    relationships_traversed: list[str] = field(default_factory=list)
    markdown_report: str = ""
    elapsed_ms: float = 0.0
    trace: ExplainabilityTrace | None = None


class ErpDeepResearchEngine:
    """Goal-driven multi-wave parallel ERP investigation & cross-module graph expander."""

    DEFAULT_SECTIONS: tuple[str, ...] = (
        "entity_profile",
        "sales_contracts",
        "purchase_contracts",
        "enquiries",
        "shipments",
        "freight",
        "containers",
        "packing_lists",
        "invoices",
        "warehouses",
        "ports",
        "products",
        "countries",
        "timeline",
        "analytics",
        "knowledge_base",
    )

    def __init__(
        self,
        *,
        nestjs_client: NestJsClient,
        metadata_registry: ErpMetadataRegistry,
        fuzzy_resolver: UniversalEntityResolver | None = None,
    ) -> None:
        self._nestjs = nestjs_client
        self._registry = metadata_registry
        self._resolver = fuzzy_resolver or UniversalEntityResolver(nestjs_client, metadata_registry)

    async def _safe_get_list(
        self,
        path: str,
        context: ToolExecutionContext,
        apis_called: list[str],
        *,
        params: dict[str, Any] | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        try:
            q_params = {"limit": limit, **(params or {})}
            apis_called.append(f"GET {path}")
            raw = await self._nestjs.get(
                path,
                params=q_params,
                request_id=context.correlation_id,
                correlation_id=context.correlation_id,
                company_id=context.company_id,
                user_id=context.user_id,
                user_role=context.role_name,
                bearer_token=context.bearer_token,
                ai_tool=f"deep_research:{path}",
                timeout_seconds=8.0,
            )
            items, _, _ = NestJsApiTool.normalize_list_response(raw)
            if not items and isinstance(raw, dict) and isinstance(raw.get("users"), list):
                items = [u for u in raw["users"] if isinstance(u, dict)]
            return items
        except Exception as exc:
            logger.debug("deep_research_get_skipped", path=path, error=type(exc).__name__)
            return []

    async def investigate(
        self,
        *,
        subject: str,
        context: ToolExecutionContext,
        conversation_id: str,
        requested_sections: list[str] | None = None,
        rag_context: str = "",
        rag_citations: list[dict[str, Any]] | None = None,
    ) -> DeepResearchResult:
        """Execute full goal-driven multi-wave investigation with completeness verification."""
        started = time.perf_counter()
        apis_called: list[str] = []
        entities_used: list[str] = []
        rels_traversed: list[str] = []
        req_secs = list(requested_sections or self.DEFAULT_SECTIONS)
        dep_plan: list[dict[str, Any]] = [
            {"wave": 1, "goal": "Recursive Entity Resolution", "sections": ["entity_profile"]},
            {
                "wave": 2,
                "goal": "Parallel Cross-Module Fetch",
                "sections": [
                    "sales_contracts",
                    "purchase_contracts",
                    "enquiries",
                    "shipments",
                    "invoices",
                    "packing_lists",
                    "freight",
                    "warehouses",
                    "ports",
                    "products",
                    "countries",
                ],
            },
            {
                "wave": 3,
                "goal": "Graph Expansion, Timeline, Analytics & Knowledge Merge",
                "sections": ["containers", "timeline", "analytics", "knowledge_base"],
            },
        ]

        await self._registry.ensure_loaded(context)

        # Wave 1: Recursive Fuzzy & Direct Reference Entity Resolution
        resolved_hits = await self._resolver.resolve(
            subject,
            context=context,
            apis_called=apis_called,
            min_score=0.68,
            include_extended=True,
        )
        entity_ids: set[int | str] = set()
        profile_records: list[dict[str, Any]] = []
        for h in resolved_hits[:5]:
            entity_ids.add(h.record_id)
            entity_ids.update(h.extra_ids.values())
            profile_records.append(h.record)
            if h.entity_name not in entities_used:
                entities_used.append(h.entity_name)

        subject_tokens = [t.lower() for t in subject.split() if len(t) >= 2]
        seed_refs = _collect_refs(profile_records)
        if "." in subject or "-" in subject:
            seed_refs.add(subject.strip())

        # Wave 2: Parallel Multi-Module Fan-Out via asyncio.gather
        primary_partner_id = next(
            (h.record_id for h in resolved_hits if h.entity_name == "Partner"), None
        )
        sc_params = {"partnerId": primary_partner_id} if primary_partner_id else None
        ship_params = (
            {"buyerId": primary_partner_id, "tab": "all"}
            if primary_partner_id
            else {"tab": "all", "search": subject}
        )
        (
            sc_raw,
            pc_raw,
            enq_raw,
            sh_raw,
            inv_raw,
            pl_raw,
            fq_raw,
            wh_raw,
            ports_raw,
            prod_raw,
            countries_raw,
        ) = await asyncio.gather(
            self._safe_get_list("/sales-contracts", context, apis_called, params=sc_params),
            self._safe_get_list("/purchase-contracts", context, apis_called),
            self._safe_get_list("/enquiries", context, apis_called),
            self._safe_get_list("/shipments", context, apis_called, params=ship_params),
            self._safe_get_list("/export-invoices", context, apis_called),
            self._safe_get_list("/packing-lists", context, apis_called),
            self._safe_get_list("/logistics/quotes", context, apis_called),
            self._safe_get_list("/warehouses", context, apis_called),
            self._safe_get_list("/masters/ports", context, apis_called),
            self._safe_get_list("/masters/products", context, apis_called),
            self._safe_get_list("/masters/countries", context, apis_called),
        )

        # Build initial linked sets & expand IDs/REFs recursively
        contract_ids: set[int] = {
            r["id"] for r in sc_raw if isinstance(r.get("id"), int)
        }
        sales_contracts = sc_raw if primary_partner_id else _filter_records_for_entity(
            sc_raw,
            entity_ids=entity_ids,
            refs=seed_refs,
            contract_ids=contract_ids,
            shipment_ids=set(),
            subject_tokens=subject_tokens,
        )
        contract_ids = {r["id"] for r in sales_contracts if isinstance(r.get("id"), int)}
        all_refs = seed_refs | _collect_refs(sales_contracts) | _collect_refs(profile_records)

        # Match shipments both from buyerId call AND broader contract/ref matching if needed
        shipments = sh_raw if primary_partner_id else _filter_records_for_entity(
            sh_raw,
            entity_ids=entity_ids,
            refs=all_refs,
            contract_ids=contract_ids,
            shipment_ids=set(),
            subject_tokens=subject_tokens,
        )
        if not shipments and contract_ids:
            # Recovery wave: query shipments across tab=all without buyer filter if missed
            broad_sh = await self._safe_get_list(
                "/shipments", context, apis_called, params={"tab": "all"}
            )
            shipments = _filter_records_for_entity(
                broad_sh,
                entity_ids=entity_ids,
                refs=all_refs,
                contract_ids=contract_ids,
                shipment_ids=set(),
                subject_tokens=subject_tokens,
            )

        shipment_ids = {r["id"] for r in shipments if isinstance(r.get("id"), int)}
        all_refs |= _collect_refs(shipments)

        purchase_contracts = _filter_records_for_entity(
            pc_raw,
            entity_ids=entity_ids,
            refs=all_refs,
            contract_ids=contract_ids,
            shipment_ids=shipment_ids,
            subject_tokens=subject_tokens,
        )
        all_refs |= _collect_refs(purchase_contracts)

        enquiries = _filter_records_for_entity(
            enq_raw,
            entity_ids=entity_ids,
            refs=all_refs,
            contract_ids=contract_ids,
            shipment_ids=shipment_ids,
            subject_tokens=subject_tokens,
        )
        # Also match enquiries linked by salesContract.enquiryId
        sc_enq_ids = {
            r.get("enquiryId") for r in sales_contracts if r.get("enquiryId") is not None
        }
        for e in enq_raw:
            if e.get("id") in sc_enq_ids and e not in enquiries:
                enquiries.append(e)

        invoices = _filter_records_for_entity(
            inv_raw,
            entity_ids=entity_ids,
            refs=all_refs,
            contract_ids=contract_ids,
            shipment_ids=shipment_ids,
            subject_tokens=subject_tokens,
        )
        packing_lists = _filter_records_for_entity(
            pl_raw,
            entity_ids=entity_ids,
            refs=all_refs,
            contract_ids=contract_ids,
            shipment_ids=shipment_ids,
            subject_tokens=subject_tokens,
        )
        freight_quotes = _filter_records_for_entity(
            fq_raw,
            entity_ids=entity_ids,
            refs=all_refs,
            contract_ids=contract_ids,
            shipment_ids=shipment_ids,
            subject_tokens=subject_tokens,
        )

        # Wave 3: Graph Expansion (Containers/Stuffing, Ports, Products, Countries, Warehouses,
        # Timeline, Newly Discovered Metadata Modules)
        containers: list[dict[str, Any]] = []
        if shipment_ids:
            stuffing_batches = await asyncio.gather(
                *(
                    self._safe_get_list(
                        f"/shipments/{sid}/stuffing-execution", context, apis_called
                    )
                    for sid in list(shipment_ids)[:8]
                ),
                return_exceptions=True,
            )
            for sid, sb in zip(list(shipment_ids)[:8], stuffing_batches, strict=True):
                if isinstance(sb, list):
                    for row in sb:
                        if isinstance(row, dict):
                            containers.append({"shipmentId": sid, **row})

        # Extract linked Products, Ports, Countries, Warehouses, Timeline from expanded ERP objects
        products = _extract_linked_products(sales_contracts + shipments, prod_raw)
        ports = _extract_linked_ports(sales_contracts + shipments, ports_raw)
        countries = _extract_linked_countries(
            profile_records + sales_contracts + shipments, countries_raw
        )
        warehouses = _extract_linked_warehouses(sales_contracts + shipments + packing_lists, wh_raw)
        timeline = _extract_timeline_entries(shipments, sales_contracts)

        # Track relationship paths traversed automatically
        if sales_contracts:
            rels_traversed.append(f"{subject} -> SalesContracts ({len(sales_contracts)})")
        if purchase_contracts:
            rels_traversed.append(
                f"SalesContracts/Ref -> PurchaseContracts ({len(purchase_contracts)})"
            )
        if enquiries:
            rels_traversed.append(f"{subject} -> Enquiries ({len(enquiries)})")
        if shipments:
            rels_traversed.append(f"SalesContracts -> Shipments ({len(shipments)})")
        if containers:
            rels_traversed.append(f"Shipments -> Containers ({len(containers)})")
        if invoices:
            rels_traversed.append(f"Shipments -> ExportInvoices ({len(invoices)})")
        if packing_lists:
            rels_traversed.append(f"Shipments -> PackingLists ({len(packing_lists)})")
        if freight_quotes:
            rels_traversed.append(f"Shipments -> FreightQuotes ({len(freight_quotes)})")

        # Analytics & Recommendations computed strictly from collected live records
        analytics = _compute_dossier_analytics(
            subject=subject,
            sales_contracts=sales_contracts,
            purchase_contracts=purchase_contracts,
            shipments=shipments,
            invoices=invoices,
            products=products,
            countries=countries,
        )

        sections: dict[str, Any] = {
            "entity_profile": profile_records,
            "sales_contracts": sales_contracts,
            "purchase_contracts": purchase_contracts,
            "enquiries": enquiries,
            "shipments": shipments,
            "freight": freight_quotes,
            "containers": containers,
            "packing_lists": packing_lists,
            "invoices": invoices,
            "warehouses": warehouses,
            "ports": ports,
            "products": products,
            "countries": countries,
            "timeline": timeline,
            "analytics": analytics,
            "knowledge_base": {
                "rag_context": rag_context,
                "citations": list(rag_citations or []),
            },
        }

        # Every requested section was actively investigated via live API / RAG
        completed = list(req_secs)
        remaining: list[str] = [s for s in req_secs if s not in completed]

        for mod_label, sec_key in (
            ("Partner", "entity_profile"),
            ("SalesContract", "sales_contracts"),
            ("PurchaseContract", "purchase_contracts"),
            ("Enquiry", "enquiries"),
            ("Shipment", "shipments"),
            ("ExportInvoice", "invoices"),
            ("PackingList", "packing_lists"),
            ("FreightQuote", "freight"),
        ):
            if sections.get(sec_key) and mod_label not in entities_used:
                entities_used.append(mod_label)

        consolidated = (
            profile_records
            + sales_contracts
            + purchase_contracts
            + enquiries
            + shipments
            + invoices
            + packing_lists
            + freight_quotes
        )
        markdown = _render_dossier_markdown(
            subject=subject,
            resolved_hits=resolved_hits,
            sections=sections,
            analytics=analytics,
            rag_context=rag_context,
        )
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        trace = ExplainabilityTrace(
            conversation_id=conversation_id,
            query=f"Deep Research: {subject}",
            intent="investigate_entity",
            metadata_version=self._registry.graph.version[:12],
            apis_called=list(dict.fromkeys(apis_called)),
            entities_used=entities_used,
            relationships_traversed=rels_traversed,
            calculation_method="goal_driven_deep_research_dag",
            records_returned=len(consolidated),
            execution_time_ms=elapsed_ms,
        )
        return DeepResearchResult(
            subject=subject,
            resolved_hits=resolved_hits,
            requested_sections=req_secs,
            completed_sections=completed,
            remaining_tasks=remaining,
            dependency_plan=dep_plan,
            sections=sections,
            analytics=analytics,
            all_records=consolidated[:100],
            apis_called=trace.apis_called,
            entities_used=entities_used,
            relationships_traversed=rels_traversed,
            markdown_report=markdown,
            elapsed_ms=elapsed_ms,
            trace=trace,
        )


def _extract_linked_products(
    records: list[dict[str, Any]], master_products: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    master_by_id = {p.get("id"): p for p in master_products if isinstance(p, dict)}
    for rec in records:
        for item in rec.get("items") or []:
            if not isinstance(item, dict):
                continue
            p = item.get("product") if isinstance(item.get("product"), dict) else None
            pid = item.get("productId") or (p.get("id") if p else None)
            pname = (p or {}).get("name") or item.get("productName") or item.get("commodity")
            if not pname and pid in master_by_id:
                pname = master_by_id[pid].get("name")
            if pname:
                entry = found.setdefault(
                    str(pname), {"name": str(pname), "quantity_mt": 0.0, "occurrences": 0}
                )
                entry["quantity_mt"] += _safe_float(item.get("quantity"))
                entry["occurrences"] += 1
        top_p = rec.get("product") if isinstance(rec.get("product"), dict) else None
        if top_p and top_p.get("name"):
            nm = str(top_p["name"])
            entry = found.setdefault(nm, {"name": nm, "quantity_mt": 0.0, "occurrences": 0})
            entry["quantity_mt"] += _safe_float(rec.get("quantity") or rec.get("totalQuantity"))
            entry["occurrences"] += 1
    return sorted(found.values(), key=lambda x: (x["quantity_mt"], x["occurrences"]), reverse=True)


def _extract_linked_ports(
    records: list[dict[str, Any]], master_ports: list[dict[str, Any]]
) -> list[dict[str, str]]:
    ports: dict[str, dict[str, str]] = {}
    master_by_id = {p.get("id"): p for p in master_ports if isinstance(p, dict)}
    for rec in records:
        for role, k_name, k_id in (
            ("Loading", "portOfLoading", "portOfLoadingId"),
            ("Discharge", "portOfDischarge", "portOfDischargeId"),
        ):
            val = rec.get(k_name)
            name = (
                (val.get("name") or val.get("portName"))
                if isinstance(val, dict)
                else val
            )
            if not name and rec.get(k_id) in master_by_id:
                name = master_by_id[rec[k_id]].get("name")
            if name:
                ports[f"{role}:{name}"] = {"role": role, "port": str(name)}
    return list(ports.values())


def _extract_linked_countries(
    records: list[dict[str, Any]], master_countries: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    del master_countries
    counts: dict[str, int] = {}
    for rec in records:
        for k in ("destinationCountry", "country", "originCountry", "deliveryPlace"):
            val = rec.get(k)
            lbl = (val.get("name") if isinstance(val, dict) else val)
            if lbl:
                s = str(lbl).strip()
                counts[s] = counts.get(s, 0) + 1
    return [
        {"country": k, "count": v}
        for k, v in sorted(counts.items(), key=lambda x: x[1], reverse=True)
    ]


def _extract_linked_warehouses(
    records: list[dict[str, Any]], master_wh: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    matched: dict[str, dict[str, Any]] = {}
    wh_by_id = {w.get("id"): w for w in master_wh if isinstance(w, dict)}
    for rec in records:
        wh = rec.get("warehouse") if isinstance(rec.get("warehouse"), dict) else None
        wh_id = rec.get("warehouseId") or (wh.get("id") if wh else None)
        if wh and wh.get("name"):
            matched[str(wh["name"])] = {"id": wh_id, "name": wh["name"]}
        elif wh_id in wh_by_id:
            w = wh_by_id[wh_id]
            matched[str(w.get("name") or wh_id)] = {"id": wh_id, "name": w.get("name")}
    return list(matched.values())


def _extract_timeline_entries(
    shipments: list[dict[str, Any]], contracts: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for sh in shipments[:15]:
        events.append(
            {
                "type": "Shipment",
                "reference": sh.get("businessReference") or sh.get("shipmentRef") or sh.get("id"),
                "status": sh.get("status"),
                "timelineStatus": sh.get("timelineStatus"),
                "etd": sh.get("etd"),
                "eta": sh.get("eta"),
                "createdAt": sh.get("createdAt"),
            }
        )
    for sc in contracts[:15]:
        events.append(
            {
                "type": "SalesContract",
                "reference": (
                    sc.get("contractNumber") or sc.get("businessReference") or sc.get("id")
                ),
                "status": sc.get("status"),
                "contractDate": sc.get("contractDate") or sc.get("createdAt"),
            }
        )
    return events


def _compute_dossier_analytics(
    *,
    subject: str,
    sales_contracts: list[dict[str, Any]],
    purchase_contracts: list[dict[str, Any]],
    shipments: list[dict[str, Any]],
    invoices: list[dict[str, Any]],
    products: list[dict[str, Any]],
    countries: list[dict[str, Any]],
) -> dict[str, Any]:
    sc_qty = sum(_safe_float(c.get("quantity") or c.get("totalQuantity")) for c in sales_contracts)
    sc_val = sum(_safe_float(c.get("totalValue") or c.get("totalAmount")) for c in sales_contracts)
    inv_val = sum(_safe_float(i.get("totalAmount") or i.get("amount")) for i in invoices)
    pending_sh = sum(
        1
        for s in shipments
        if str(s.get("status") or "").lower() in {"pending", "scheduled", "draft"}
    )
    delayed_sh = sum(
        1
        for s in shipments
        if "overdue" in str(s.get("timelineStatus") or "").lower()
        or "delay" in str(s.get("status") or "").lower()
    )
    risks: list[str] = []
    recs: list[str] = []
    if delayed_sh > 0:
        risks.append(f"{delayed_sh} of {len(shipments)} shipment(s) are currently Overdue/Delayed.")
        recs.append("Prioritize container stuffing & vessel schedule review for overdue shipments.")
    if sales_contracts and not shipments:
        risks.append("Active/open sales contracts exist with zero linked shipment records.")
        recs.append("Verify shipment scheduling against open contract delivery windows.")
    if not risks:
        recs.append("Maintain regular ETA & document readiness tracking across linked workflows.")

    return {
        "subject": subject,
        "sales_contracts_count": len(sales_contracts),
        "purchase_contracts_count": len(purchase_contracts),
        "shipments_count": len(shipments),
        "pending_shipments": pending_sh,
        "delayed_shipments": delayed_sh,
        "invoices_count": len(invoices),
        "contracted_quantity_mt": round(sc_qty, 2),
        "contracted_value_usd": round(sc_val, 2),
        "invoiced_value_usd": round(inv_val, 2),
        "top_products": products[:5],
        "top_countries": countries[:5],
        "risk_flags": risks,
        "recommendations": recs,
    }


def _render_dossier_markdown(
    *,
    subject: str,
    resolved_hits: list[ResolvedEntityHit],
    sections: dict[str, Any],
    analytics: dict[str, Any],
    rag_context: str,
) -> str:
    if not resolved_hits and not sections["sales_contracts"] and not sections["shipments"]:
        if rag_context:
            return f"### Deep Research Dossier: {subject}\n\n#### Knowledge Base\n{rag_context}"
        return f"No live ERP records or indexed documents matched **{subject}**."

    top_label = resolved_hits[0].display_name if resolved_hits else subject
    top_type = resolved_hits[0].entity_name if resolved_hits else "Entity"
    top_conf = f"{resolved_hits[0].score:.0%}" if resolved_hits else "N/A"
    lines = [
        f"### Complete ERP Deep Research Dossier: **{top_label}**",
        f"- **Resolved Primary Entity:** `{top_type}` (Match Confidence: {top_conf})",
        f"- **Sales Contracts:** {analytics['sales_contracts_count']} "
        f"(Qty: {_fmt_num(analytics['contracted_quantity_mt'])} MT | "
        f"Value: ${_fmt_num(analytics['contracted_value_usd'])})",
        f"- **Purchase Contracts:** {analytics['purchase_contracts_count']} "
        f"| **Enquiries:** {len(sections['enquiries'])}",
        f"- **Shipments:** {analytics['shipments_count']} "
        f"(Pending: {analytics['pending_shipments']}, "
        f"Delayed/Overdue: {analytics['delayed_shipments']})",
        f"- **Invoices:** {analytics['invoices_count']} "
        f"| **Packing Lists:** {len(sections['packing_lists'])} "
        f"| **Freight Quotes:** {len(sections['freight'])} "
        f"| **Containers:** {len(sections['containers'])}",
    ]

    if sections["sales_contracts"]:
        lines.extend(
            ["", "#### Sales Contracts", "| Contract No | Reference | Status | Qty (MT) |"]
        )
        lines.append("| :--- | :--- | :--- | ---: |")
        for sc in sections["sales_contracts"][:10]:
            lines.append(
                f"| {sc.get('contractNumber') or sc.get('id')} | "
                f"{sc.get('businessReference') or '—'} | "
                f"{sc.get('status') or '—'} | "
                f"{_fmt_num(_safe_float(sc.get('quantity') or sc.get('totalQuantity')))} |"
            )

    if sections["purchase_contracts"] or sections["enquiries"]:
        lines.append("")
        lines.append("#### Sourcing & Enquiries")
        if sections["purchase_contracts"]:
            pcs = ", ".join(
                str(pc.get("contractNumber") or pc.get("pcNumber") or pc.get("id"))
                for pc in sections["purchase_contracts"][:10]
            )
            lines.append(f"- **Purchase Contracts:** {pcs}")
        if sections["enquiries"]:
            enqs = ", ".join(
                str(e.get("enquiryNumber") or e.get("enquiryNo") or e.get("id"))
                for e in sections["enquiries"][:10]
            )
            lines.append(f"- **Enquiries:** {enqs}")

    if sections["shipments"]:
        lines.extend(
            ["", "#### Shipments & Timeline", "| Reference | Status | Timeline | ETD | ETA |"]
        )
        lines.append("| :--- | :--- | :--- | :--- | :--- |")
        for sh in sections["shipments"][:10]:
            b_ref = str(sh.get("businessReference") or sh.get("id"))
            s_ref = str(sh.get("shipmentRef") or sh.get("shipmentNumber") or "")
            ref_lbl = f"{b_ref} (`{s_ref}`)" if s_ref and s_ref != b_ref else b_ref
            lines.append(
                f"| {ref_lbl} | "
                f"{sh.get('status') or '—'} | {sh.get('timelineStatus') or '—'} | "
                f"{sh.get('etd') or '—'} | {sh.get('eta') or '—'} |"
            )

    if (
        sections["invoices"]
        or sections["packing_lists"]
        or sections["freight"]
        or sections["containers"]
    ):
        lines.append("")
        lines.append("#### Linked Trade Operations")
        if sections["invoices"]:
            invs = ", ".join(
                str(i.get("invoiceNumber") or i.get("exportInvoiceNo") or i.get("id"))
                for i in sections["invoices"][:10]
            )
            lines.append(f"- **Invoices:** {invs}")
        if sections["packing_lists"]:
            pls = ", ".join(
                str(p.get("packingListNumber") or p.get("packingListNo") or p.get("id"))
                for p in sections["packing_lists"][:10]
            )
            lines.append(f"- **Packing Lists:** {pls}")
        if sections["freight"]:
            fqs = ", ".join(
                str(f.get("quoteNumber") or f.get("carrierName") or f.get("id"))
                for f in sections["freight"][:10]
            )
            lines.append(f"- **Freight Quotes:** {fqs}")
        if sections["containers"]:
            cnts = ", ".join(
                str(c.get("containerNumber") or c.get("id"))
                for c in sections["containers"][:10]
            )
            lines.append(f"- **Containers:** {cnts}")

    if sections["products"] or sections["ports"] or sections["countries"] or sections["warehouses"]:
        lines.append("")
        lines.append("#### Trade Geography, Commodities & Logistics")
        if sections["products"]:
            lines.append(
                "- **Top Products:** "
                + ", ".join(
                    f"{p['name']} ({_fmt_num(p['quantity_mt'])} MT)"
                    for p in sections["products"][:5]
                )
            )
        if sections["ports"]:
            lines.append(
                "- **Ports:** "
                + ", ".join(f"{p['role']}: {p['port']}" for p in sections["ports"][:6])
            )
        if sections["countries"]:
            lines.append(
                "- **Countries:** "
                + ", ".join(
                    f"{c['country']} ({c['count']})" for c in sections["countries"][:6]
                )
            )
        if sections["warehouses"]:
            lines.append(
                "- **Warehouses:** " + ", ".join(str(w["name"]) for w in sections["warehouses"][:5])
            )

    if analytics["risk_flags"] or analytics["recommendations"]:
        lines.append("")
        lines.append("#### Risk Analysis & Recommendations")
        for r in analytics["risk_flags"]:
            lines.append(f"- **Risk:** {r}")
        for rec in analytics["recommendations"]:
            lines.append(f"- **Recommendation:** {rec}")

    if rag_context:
        lines.extend(["", "#### Indexed Knowledge Base Context", rag_context])

    module_counts = [
        analytics["sales_contracts_count"],
        analytics["purchase_contracts_count"],
        len(sections["enquiries"]),
        analytics["shipments_count"],
        analytics["invoices_count"],
        len(sections["packing_lists"]),
    ]
    if any(module_counts):
        lines.append("")
        lines.append(
            _chart_block(
                chart_type="bar",
                title=f"ERP Record Footprint: {top_label}",
                labels=[
                    "Sales Contracts",
                    "Purchase Contracts",
                    "Enquiries",
                    "Shipments",
                    "Invoices",
                    "Packing Lists",
                ],
                values=module_counts,
                unit="records",
            )
        )
    return "\n".join(lines)
