"""ERP Execution Planner mapping intents + entities + conversation memory to tool plans."""

from __future__ import annotations

from typing import Any

from app.agent.models import (
    AgentTurnMemory,
    DetectedIntent,
    ExecutionPlan,
    PlannedToolStep,
)


def build_execution_plan(
    detected: DetectedIntent,
    memory: AgentTurnMemory,
) -> ExecutionPlan:
    """Create a deterministic tool/NestJS execution plan respecting ERP-First policy."""
    ent = detected.entities
    intent = detected.intent

    if intent == "general_chat":
        return ExecutionPlan(intent=intent, module=None)

    if intent == "investigate_entity":
        subj = (
            ent.investigation_subject
            or ent.customer_name
            or ent.supplier_name
            or ent.employee_name
            or ent.business_reference
            or ent.sales_contract_number
            or ent.shipment_number
            or ent.invoice_number
            or ""
        )
        return ExecutionPlan(
            intent=intent,
            module="investigation",
            steps=[
                PlannedToolStep(
                    source="tool",
                    name="deep_research",
                    arguments={"subject": subj, "sections": ent.requested_sections},
                )
            ],
            empty_message=f"No live ERP records or documents found for '{subj}'.",
        )

    if intent == "analytics_query":
        return ExecutionPlan(
            intent=intent,
            module="reports",
            steps=[
                PlannedToolStep(
                    source="tool",
                    name="analytics_engine",
                    arguments={
                        "metric": ent.analytics_metric or "dashboard",
                        "chart_type": ent.chart_type,
                    },
                )
            ],
            empty_message="No matching records found.",
        )

    if intent == "leave_lookup":
        leave_args: dict[str, Any] = {"limit": 100}
        if ent.status and ent.status.upper() in {
            "PENDING",
            "APPROVED",
            "REJECTED",
            "CANCELLED",
        }:
            leave_args["status"] = ent.status.upper()
        if ent.customer_name or ent.employee_name:
            leave_args["person_query"] = ent.customer_name or ent.employee_name
        if ent.target_field == "count":
            leave_args["count_only"] = True
        return ExecutionPlan(
            intent=intent,
            module="leaves",
            steps=[PlannedToolStep(source="nestjs", name="/leave-requests", arguments=leave_args)],
            empty_message="No matching leave request was found.",
        )

    if intent == "employee_lookup":
        emp_args: dict[str, Any] = {"limit": 20}
        if ent.employee_name:
            emp_args["search"] = ent.employee_name
        return ExecutionPlan(
            intent=intent,
            module="employees",
            steps=[PlannedToolStep(source="nestjs", name="/employees", arguments=emp_args)],
            empty_message="No matching records found.",
        )

    if intent == "ref_attribute":
        return ExecutionPlan(
            intent=intent,
            module=detected.module or "shipments",
            steps=[
                PlannedToolStep(
                    source="nestjs",
                    name="/shipments",
                    arguments={
                        "businessReference": ent.business_reference,
                        "field": ent.target_field,
                    },
                )
            ],
            empty_message="No matching records found.",
        )

    if intent == "followup_extract_field":
        target = ent.target_field or "ref"
        return ExecutionPlan(
            intent=intent,
            module=memory.last_module,
            steps=[
                PlannedToolStep(
                    source="memory",
                    name="extract_field",
                    arguments={"field": target},
                )
            ],
            use_memory_only=True,
            empty_message="No previous ERP results are stored in this conversation yet.",
        )

    if intent == "followup_record_question":
        return ExecutionPlan(
            intent=intent,
            module=memory.last_module,
            steps=[
                PlannedToolStep(
                    source="memory",
                    name="record_qa",
                    arguments={"field": ent.target_field},
                )
            ],
            use_memory_only=True,
            empty_message="No previous ERP record is loaded to inspect.",
        )

    if intent == "followup_sum_quantity":
        if memory.last_results:
            return ExecutionPlan(
                intent=intent,
                module=memory.last_module,
                steps=[PlannedToolStep(source="memory", name="sum_quantity")],
                use_memory_only=True,
            )
        return ExecutionPlan(
            intent=intent,
            module="shipments",
            steps=[
                PlannedToolStep(
                    source="tool",
                    name="search_shipments",
                    arguments={"limit": 100},
                )
            ],
            empty_message="No matching shipment was found.",
        )

    if intent == "followup_highest_quantity":
        if memory.last_results:
            return ExecutionPlan(
                intent=intent,
                module=memory.last_module,
                steps=[PlannedToolStep(source="memory", name="highest_quantity")],
                use_memory_only=True,
            )
        return ExecutionPlan(
            intent=intent,
            module="sales_contracts",
            steps=[
                PlannedToolStep(
                    source="tool",
                    name="search_sales_contract",
                    arguments={"limit": 100},
                )
            ],
            empty_message="No matching contract was found.",
        )

    if intent == "followup_compare":
        return ExecutionPlan(
            intent=intent,
            module="shipments",
            steps=[PlannedToolStep(source="memory", name="compare_shipments")],
            use_memory_only=True,
            empty_message="Not enough shipment records exist to compare.",
        )

    if intent == "followup_filter_list" and memory.last_results:
        return ExecutionPlan(
            intent=intent,
            module=memory.last_module,
            steps=[
                PlannedToolStep(
                    source="memory",
                    name="filter_destination",
                    arguments={"destination": ent.destination},
                )
            ],
            use_memory_only=True,
            empty_message=f"No matching shipment was found for {ent.destination}.",
        )

    if intent == "open_ordinal":
        target_mod = detected.module or memory.last_module
        if ent.ordinal_index is None:
            chosen = (
                memory.selected_record
                or memory.last_contract
                or memory.last_shipment
                or memory.last_invoice
                or (memory.last_results[0] if memory.last_results else None)
            )
            can_use_memory_list = chosen is not None
            idx = 0
        else:
            idx = ent.ordinal_index
            tab_matches_memory = (
                ent.tab is None or memory.last_filters.get("tab") == ent.tab
            )
            can_use_memory_list = (
                bool(memory.last_results)
                and memory.last_module == target_mod
                and tab_matches_memory
                and -len(memory.last_results) <= idx < len(memory.last_results)
            )
            chosen = memory.last_results[idx] if can_use_memory_list else None
        if can_use_memory_list and chosen is not None:
            rec_id = chosen.get("id")
            if isinstance(rec_id, int):
                if target_mod == "sales_contracts":
                    return ExecutionPlan(
                        intent=intent,
                        module="sales_contracts",
                        steps=[
                            PlannedToolStep(
                                source="tool",
                                name="get_sales_contract",
                                arguments={"contract_id": rec_id},
                            )
                        ],
                        empty_message="No matching sales contract was found.",
                    )
                if target_mod == "invoices":
                    return ExecutionPlan(
                        intent=intent,
                        module="invoices",
                        steps=[
                            PlannedToolStep(
                                source="tool",
                                name="get_invoice",
                                arguments={"invoice_id": rec_id},
                            )
                        ],
                        empty_message="No matching invoice was found.",
                    )
                if target_mod == "purchase_contracts":
                    return ExecutionPlan(
                        intent=intent,
                        module="purchase_contracts",
                        steps=[
                            PlannedToolStep(
                                source="tool",
                                name="get_purchase_contract",
                                arguments={"contract_id": rec_id},
                            )
                        ],
                        empty_message="No matching purchase contract was found.",
                    )
                return ExecutionPlan(
                    intent=intent,
                    module="shipments",
                    steps=[
                        PlannedToolStep(
                            source="tool",
                            name="get_shipment",
                            arguments={"shipment_id": rec_id},
                        )
                    ],
                    empty_message="No matching shipment was found.",
                )

        # Memory does not yet hold the requested list/tab: fetch live list first, then open ordinal.
        if target_mod == "shipments":
            s_args: dict[str, Any] = {"limit": 50}
            if ent.tab:
                s_args["tab"] = ent.tab
            return ExecutionPlan(
                intent=intent,
                module="shipments",
                steps=[PlannedToolStep(source="tool", name="search_shipments", arguments=s_args)],
                empty_message="No matching shipment was found.",
            )
        if target_mod == "sales_contracts":
            return ExecutionPlan(
                intent=intent,
                module="sales_contracts",
                steps=[
                    PlannedToolStep(
                        source="tool",
                        name="search_sales_contract",
                        arguments={"limit": 50},
                    )
                ],
                empty_message="No matching sales contract was found.",
            )

    if intent == "open_reference":
        if ent.sales_contract_number:
            return ExecutionPlan(
                intent=intent,
                module="sales_contracts",
                steps=[
                    PlannedToolStep(
                        source="tool",
                        name="search_sales_contract",
                        arguments={"query": ent.sales_contract_number},
                    )
                ],
                empty_message=f"No matching sales contract {ent.sales_contract_number} was found.",
            )
        if ent.purchase_contract_number:
            return ExecutionPlan(
                intent=intent,
                module="purchase_contracts",
                steps=[
                    PlannedToolStep(
                        source="tool",
                        name="search_purchase_contract",
                        arguments={"query": ent.purchase_contract_number},
                    )
                ],
                empty_message=(
                    f"No matching purchase contract {ent.purchase_contract_number} was found."
                ),
            )
        if ent.invoice_number:
            return ExecutionPlan(
                intent=intent,
                module="invoices",
                steps=[
                    PlannedToolStep(
                        source="tool",
                        name="search_invoice",
                        arguments={"query": ent.invoice_number},
                    )
                ],
                empty_message=f"No matching invoice {ent.invoice_number} was found.",
            )
        if ent.shipment_number:
            return ExecutionPlan(
                intent=intent,
                module="shipments",
                steps=[
                    PlannedToolStep(
                        source="tool",
                        name="search_shipments",
                        arguments={"query": ent.shipment_number},
                    )
                ],
                empty_message=f"No matching shipment {ent.shipment_number} was found.",
            )
        if ent.packing_list_number:
            return ExecutionPlan(
                intent=intent,
                module="packing_lists",
                steps=[
                    PlannedToolStep(
                        source="nestjs",
                        name="/packing-lists",
                        arguments={"search": ent.packing_list_number},
                    )
                ],
                empty_message=f"No matching packing list {ent.packing_list_number} was found.",
            )
        if ent.enquiry_number:
            return ExecutionPlan(
                intent=intent,
                module="enquiries",
                steps=[
                    PlannedToolStep(
                        source="nestjs",
                        name="/enquiries",
                        arguments={"search": ent.enquiry_number},
                    )
                ],
                empty_message=f"No matching enquiry {ent.enquiry_number} was found.",
            )
        if ent.business_reference:
            return ExecutionPlan(
                intent=intent,
                module="shipments",
                steps=[
                    PlannedToolStep(
                        source="tool",
                        name="search_shipments",
                        arguments={"business_reference": ent.business_reference},
                    )
                ],
                empty_message=f"No matching record was found for {ent.business_reference}.",
            )

    if intent == "get_freight":
        params: dict[str, Any] = {}
        if ent.business_reference:
            params["businessReference"] = ent.business_reference
        elif memory.last_ref:
            params["businessReference"] = memory.last_ref
        elif memory.last_shipment and isinstance(memory.last_shipment.get("id"), int):
            params["shipmentId"] = memory.last_shipment["id"]
        if ent.destination:
            params["destination"] = ent.destination
        if ent.origin:
            params["origin"] = ent.origin
        return ExecutionPlan(
            intent=intent,
            module="freight",
            steps=[PlannedToolStep(source="nestjs", name="/logistics/quotes", arguments=params)],
            empty_message="No matching freight quote was found.",
        )

    if (
        intent == "followup_count"
        and detected.module == "shipments"
        and not ent.tab
        and not ent.status
        and not ent.destination
        and not ent.country
    ):
        return ExecutionPlan(
            intent=intent,
            module="shipments",
            steps=[PlannedToolStep(source="nestjs", name="/shipments/stats", arguments={})],
            empty_message="No matching records found.",
        )

    if intent in {"search_shipments", "followup_delayed"} or (
        intent == "followup_count" and detected.module == "shipments"
    ):
        args: dict[str, Any] = {"limit": 50}
        if ent.tab:
            args["tab"] = ent.tab
        elif ent.customer_name or ent.product_name:
            args["tab"] = "all"
        elif (
            intent == "search_shipments"
            and not ent.status
            and not ent.destination
            and not ent.country
            and not ent.business_reference
        ):
            if memory.last_contract is not None and isinstance(memory.last_contract.get("id"), int):
                args["sales_contract_id"] = memory.last_contract["id"]
                args["tab"] = "all"
            elif memory.last_ref:
                args["business_reference"] = memory.last_ref
                args["tab"] = "all"
        if intent == "followup_delayed":
            args["tab"] = args.get("tab") or "pending"
            args["timeline"] = "Overdue"
        elif ent.status and ent.tab != "executed":
            args["status"] = ent.status
        if ent.business_reference:
            args["business_reference"] = ent.business_reference
        if ent.destination:
            args["query"] = ent.destination
        elif ent.country:
            args["country"] = ent.country
        return ExecutionPlan(
            intent=intent,
            module="shipments",
            steps=[PlannedToolStep(source="tool", name="search_shipments", arguments=args)],
            empty_message="No matching records found.",
        )

    if intent == "search_sales_contracts" or (
        intent == "followup_count" and detected.module == "sales_contracts"
    ):
        # If user asks "Show sales contract" (singular, no new filters) right after opening a
        # shipment/REF, fetch the linked sales contract automatically.
        is_singular_linked = (
            intent == "search_sales_contracts"
            and not ent.customer_name
            and not ent.status
            and not ent.business_reference
            and memory.last_shipment is not None
        )
        if is_singular_linked:
            sc_id = memory.last_shipment.get("salesContractId")
            if isinstance(sc_id, int):
                return ExecutionPlan(
                    intent=intent,
                    module="sales_contracts",
                    steps=[
                        PlannedToolStep(
                            source="tool",
                            name="get_sales_contract",
                            arguments={"contract_id": sc_id},
                        )
                    ],
                    empty_message="No linked sales contract was found.",
                )
            if memory.last_ref:
                return ExecutionPlan(
                    intent=intent,
                    module="sales_contracts",
                    steps=[
                        PlannedToolStep(
                            source="tool",
                            name="search_sales_contract",
                            arguments={"business_reference": memory.last_ref, "limit": 10},
                        )
                    ],
                    empty_message=f"No linked sales contract was found for {memory.last_ref}.",
                )

        steps: list[PlannedToolStep] = []
        if ent.customer_name:
            steps.append(
                PlannedToolStep(
                    source="tool",
                    name="search_customer",
                    arguments={"query": ent.customer_name, "limit": 10},
                )
            )
        contract_args: dict[str, Any] = {"limit": 50}
        if ent.status:
            contract_args["status"] = ent.status
        if ent.business_reference:
            contract_args["business_reference"] = ent.business_reference
        steps.append(
            PlannedToolStep(
                source="tool",
                name="search_sales_contract",
                arguments=contract_args,
            )
        )
        return ExecutionPlan(
            intent=intent,
            module="sales_contracts",
            steps=steps,
            empty_message="No matching sales contract was found.",
        )

    if intent == "search_purchase_contracts" or (
        intent == "followup_count" and detected.module == "purchase_contracts"
    ):
        args = {"limit": 1 if intent == "followup_count" else 100}
        if ent.status:
            args["status"] = ent.status
        if ent.supplier_name:
            args["query"] = ent.supplier_name
        return ExecutionPlan(
            intent=intent,
            module="purchase_contracts",
            steps=[PlannedToolStep(source="tool", name="search_purchase_contract", arguments=args)],
            empty_message="No matching purchase contract was found.",
        )

    if intent == "search_invoices" or (
        intent == "followup_count" and detected.module == "invoices"
    ):
        args = {"limit": 50}
        if ent.status:
            args["status"] = ent.status
        if ent.customer_name:
            args["query"] = ent.customer_name
        elif ent.business_reference:
            args["business_reference"] = ent.business_reference
        elif memory.last_shipment:
            if isinstance(memory.last_shipment.get("id"), int):
                args["shipment_id"] = memory.last_shipment["id"]
            elif isinstance(memory.last_contract, dict) and isinstance(
                memory.last_contract.get("id"), int
            ):
                args["sales_contract_id"] = memory.last_contract["id"]
            elif memory.last_ref:
                args["business_reference"] = memory.last_ref
        elif isinstance(memory.last_contract, dict) and isinstance(
            memory.last_contract.get("id"), int
        ):
            args["sales_contract_id"] = memory.last_contract["id"]
        elif memory.last_ref and not ent.status:
            args["business_reference"] = memory.last_ref
        return ExecutionPlan(
            intent=intent,
            module="invoices",
            steps=[PlannedToolStep(source="tool", name="search_invoice", arguments=args)],
            empty_message="No matching records found.",
        )

    if intent == "search_customers" or (
        intent == "followup_count" and detected.module == "customers"
    ):
        args = {"limit": 1 if intent == "followup_count" else 50}
        if ent.customer_name:
            args["query"] = ent.customer_name
        if ent.country:
            args["country"] = ent.country
        return ExecutionPlan(
            intent=intent,
            module="customers",
            steps=[PlannedToolStep(source="tool", name="search_customer", arguments=args)],
            empty_message="No matching customer was found.",
        )

    if intent == "search_suppliers" or (
        intent == "followup_count" and detected.module == "suppliers"
    ):
        args = {"limit": 1 if intent == "followup_count" else 50}
        if ent.supplier_name:
            args["query"] = ent.supplier_name
        if ent.country:
            args["country"] = ent.country
        return ExecutionPlan(
            intent=intent,
            module="suppliers",
            steps=[PlannedToolStep(source="tool", name="search_supplier", arguments=args)],
            empty_message="No matching supplier was found.",
        )

    if intent == "followup_count" and detected.module == "employees":
        return ExecutionPlan(
            intent=intent,
            module="employees",
            steps=[PlannedToolStep(source="nestjs", name="/employees", arguments={"limit": 1})],
            empty_message="No matching employee was found.",
        )

    if intent == "search_products" or (
        intent == "followup_count" and detected.module == "products"
    ):
        args = {"limit": 1 if intent == "followup_count" else 50}
        if ent.product_name:
            args["query"] = ent.product_name
        if ent.country:
            args["country"] = ent.country
        return ExecutionPlan(
            intent=intent,
            module="products",
            steps=[PlannedToolStep(source="tool", name="search_product", arguments=args)],
            empty_message="No matching product was found.",
        )

    if intent == "search_containers":
        args = {"limit": 50}
        if ent.container_number:
            args["query"] = ent.container_number
        return ExecutionPlan(
            intent=intent,
            module="containers",
            steps=[PlannedToolStep(source="tool", name="search_shipments", arguments=args)],
            empty_message="No matching container was found.",
        )

    if intent == "search_packing_lists":
        pl_args: dict[str, Any] = {"limit": 50}
        if ent.business_reference:
            pl_args["businessReference"] = ent.business_reference
        elif memory.last_shipment and isinstance(memory.last_shipment.get("id"), int):
            pl_args["shipmentId"] = memory.last_shipment["id"]
        elif isinstance(memory.last_contract, dict) and isinstance(
            memory.last_contract.get("id"), int
        ):
            pl_args["salesContractId"] = memory.last_contract["id"]
        elif memory.last_ref:
            pl_args["businessReference"] = memory.last_ref
        return ExecutionPlan(
            intent=intent,
            module="packing_lists",
            steps=[
                PlannedToolStep(source="nestjs", name="/packing-lists", arguments=pl_args)
            ],
            empty_message="No matching packing list was found.",
        )

    if intent == "search_enquiries" or (
        intent == "followup_count" and detected.module == "enquiries"
    ):
        enq_args: dict[str, Any] = {"limit": 1 if intent == "followup_count" else 100}
        if ent.status:
            enq_args["status"] = ent.status
        return ExecutionPlan(
            intent=intent,
            module="enquiries",
            steps=[PlannedToolStep(source="nestjs", name="/enquiries", arguments=enq_args)],
            empty_message="No matching enquiry was found.",
        )

    if intent == "dashboard_summary":
        return ExecutionPlan(
            intent=intent,
            module="reports",
            steps=[PlannedToolStep(source="tool", name="dashboard_summary", arguments={})],
            empty_message="No dashboard summary data was available.",
        )

    if intent == "sales_report":
        return ExecutionPlan(
            intent=intent,
            module="reports",
            steps=[
                PlannedToolStep(
                    source="nestjs",
                    name="/reports/sales/orders",
                    arguments={"limit": 50},
                )
            ],
            empty_message="No sales report records were found.",
        )

    return ExecutionPlan(intent="general_chat", module=None)
