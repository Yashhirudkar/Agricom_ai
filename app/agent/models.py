"""Typed domain models for Phase 9A — ERP First Agent orchestration."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

IntentName = Literal[
    "general_chat",
    "open_reference",
    "open_ordinal",
    "search_shipments",
    "get_freight",
    "search_sales_contracts",
    "search_purchase_contracts",
    "search_invoices",
    "search_customers",
    "search_suppliers",
    "search_products",
    "search_containers",
    "search_packing_lists",
    "search_enquiries",
    "dashboard_summary",
    "sales_report",
    "followup_extract_field",
    "followup_filter_list",
    "followup_count",
    "followup_sum_quantity",
    "followup_highest_quantity",
    "followup_compare",
    "followup_delayed",
    "followup_record_question",
    "employee_lookup",
    "leave_lookup",
    "ref_attribute",
    "analytics_query",
    "investigate_entity",
]


@dataclass(slots=True)
class ExtractedEntities:
    """Structured business entities and filters extracted from natural language prompts."""

    business_reference: str | None = None
    sales_contract_number: str | None = None
    purchase_contract_number: str | None = None
    invoice_number: str | None = None
    shipment_number: str | None = None
    packing_list_number: str | None = None
    enquiry_number: str | None = None
    container_number: str | None = None
    customer_name: str | None = None
    supplier_name: str | None = None
    employee_name: str | None = None
    product_name: str | None = None
    status: str | None = None
    tab: str | None = None
    ref_only: bool = False
    destination: str | None = None
    origin: str | None = None
    country: str | None = None
    port: str | None = None
    date_filter: str | None = None
    ordinal_index: int | None = None
    target_field: str | None = None
    chart_type: Literal["pie", "bar", "line"] | None = None
    analytics_metric: str | None = None
    investigation_subject: str | None = None
    requested_sections: list[str] = field(default_factory=list)
    query_text: str | None = None


@dataclass(slots=True)
class DetectedIntent:
    """Output of IntentDetector + EntityExtractor."""

    intent: IntentName
    is_erp_query: bool
    entities: ExtractedEntities
    confidence: float = 1.0
    module: str | None = None


@dataclass(slots=True)
class PlannedToolStep:
    """Single step in an ERP execution plan (Tool Gateway or direct NestJS read endpoint)."""

    source: Literal["tool", "nestjs", "memory"]
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    description: str = ""


@dataclass(slots=True)
class ExecutionPlan:
    """Ordered plan constructed by ERPPlanner."""

    intent: IntentName
    module: str | None
    steps: list[PlannedToolStep] = field(default_factory=list)
    use_memory_only: bool = False
    empty_message: str = "No matching ERP records were found."
    resolution_note: str | None = None


@dataclass(slots=True)
class AgentTurnMemory:
    """Rich ERP operational memory tracked per conversation_id."""

    conversation_id: str
    last_tool: str | None = None
    last_module: str | None = None
    last_results: list[dict[str, Any]] = field(default_factory=list)
    last_total: int = 0
    last_filters: dict[str, Any] = field(default_factory=dict)
    last_customer: str | None = None
    last_customer_id: int | None = None
    last_supplier: str | None = None
    last_supplier_id: int | None = None
    last_shipment: dict[str, Any] | None = None
    last_contract: dict[str, Any] | None = None
    last_purchase_contract: dict[str, Any] | None = None
    last_invoice: dict[str, Any] | None = None
    last_packing_list: dict[str, Any] | None = None
    last_product: dict[str, Any] | None = None
    last_employee: dict[str, Any] | None = None
    last_warehouse: dict[str, Any] | None = None
    last_freight: list[dict[str, Any]] = field(default_factory=list)
    last_ref: str | None = None
    last_references: list[str] = field(default_factory=list)
    last_searches: list[dict[str, Any]] = field(default_factory=list)
    user_preferences: dict[str, Any] = field(default_factory=dict)
    last_rag_context: str | None = None
    last_company_id: int | None = None
    last_country: str | None = None
    last_destination: str | None = None
    last_product_filter: str | None = None
    last_analytics_metric: str | None = None
    selected_record: dict[str, Any] | None = None
    updated_at: datetime | None = None


@dataclass(slots=True)
class AgentExecutionResult:
    """Structured response produced by ERPAgentOrchestrator."""

    handled_as_erp: bool
    response_text: str
    provider: str
    model: str
    fallback_used: bool = False
    fallback_from: str | None = None
    attempts: int = 1
    prompt_tokens: int = 0
    response_tokens: int = 0
    total_tokens: int = 0
    tools_executed: list[str] = field(default_factory=list)
    records_returned: int = 0
    used_memory: bool = False
    bypassed_llm: bool = False
    checkpoint_id: str | None = None
    approval_status: str = "none"
    pending_action: dict[str, Any] | None = None
    self_reflection: dict[str, Any] | None = None
    confidence: dict[str, Any] | None = None
