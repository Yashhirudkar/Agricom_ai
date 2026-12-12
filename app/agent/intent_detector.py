"""Intent Detection, Entity Extraction, and Reference Resolution for Agricom ERP."""

from __future__ import annotations

import re

from app.agent.models import AgentTurnMemory, DetectedIntent, ExtractedEntities

_REF_PATTERN = re.compile(r"\b(REF-\d{2,10})\b", re.IGNORECASE)
_AGPL_REF_PATTERN = re.compile(r"\b([a-z]{2,8}\.\d+(?:/[a-z0-9.-]+)*)\b", re.IGNORECASE)
_SC_PATTERN = re.compile(r"\b(SC-[A-Za-z0-9./-]{2,40})\b", re.IGNORECASE)
_PC_PATTERN = re.compile(r"\b((?:PC|MTT)-[A-Za-z0-9./-]{2,40})\b", re.IGNORECASE)
_INV_PATTERN = re.compile(r"\b(INV-[A-Za-z0-9./-]{2,40})\b", re.IGNORECASE)
_SHIP_PATTERN = re.compile(r"\b((?:SHIP|SHP)-[A-Za-z0-9./-]{2,40})\b", re.IGNORECASE)
_PL_PATTERN = re.compile(r"\b(PL-[A-Za-z0-9./-]{2,40})\b", re.IGNORECASE)
_ENQ_PATTERN = re.compile(r"\b(ENQ-[A-Za-z0-9./-]{2,40})\b", re.IGNORECASE)
_CONTAINER_PATTERN = re.compile(r"\b([A-Z]{4}\d{7})\b")

_STATUS_KEYWORDS: dict[str, str] = {
    "pending": "Pending",
    "delayed": "Delayed",
    "active": "Active",
    "confirmed": "Confirmed",
    "completed": "Completed",
    "draft": "Draft",
    "in transit": "In Transit",
    "delivered": "Delivered",
    "cancelled": "Cancelled",
    "canceled": "Cancelled",
    "unpaid": "Unpaid",
    "overdue": "Overdue",
    "approved": "Approved",
    "open_status": "Open",
}

_ORDINAL_PATTERNS: list[tuple[re.Pattern[str], int]] = [
    (re.compile(r"\b(?:first|1st)\b", re.IGNORECASE), 0),
    (re.compile(r"\b(?:second|2nd)\b", re.IGNORECASE), 1),
    (re.compile(r"\b(?:third|3rd)\b", re.IGNORECASE), 2),
    (re.compile(r"\b(?:fourth|4th)\b", re.IGNORECASE), 3),
    (re.compile(r"\b(?:last)\b", re.IGNORECASE), -1),
]

_ERP_DOMAIN_TERMS: tuple[str, ...] = (
    "shipment",
    "shipments",
    "sales contract",
    "sales contracts",
    "purchase contract",
    "purchase contracts",
    "contract",
    "contracts",
    "invoice",
    "invoices",
    "customer",
    "customers",
    "buyer",
    "buyers",
    "supplier",
    "suppliers",
    "seller",
    "sellers",
    "product",
    "products",
    "container",
    "containers",
    "freight",
    "quote",
    "quotes",
    "enquiry",
    "enquiries",
    "packing list",
    "packing lists",
    "dashboard",
    "sales report",
    "business reference",
    "ref number",
    "ref numbers",
    "employee",
    "employees",
    "staff",
    "leave",
    "leaves",
    "leave request",
    "leave requests",
)

_STOP_EXTRACTED_WORDS = {
    "all",
    "active",
    "pending",
    "executed",
    "stuffed",
    "delayed",
    "completed",
    "cancelled",
    "canceled",
    "draft",
    "approved",
    "rejected",
    "today",
    "this month",
    "this week",
    "me",
    "our",
    "the",
    "first",
    "only",
    "leave",
    "leaves",
    "count",
    "role",
    "department",
    "analytics",
    "distribution",
    "conversion",
}

_NON_PERSON_PREFIX_WORDS = _STOP_EXTRACTED_WORDS | {
    "sales",
    "purchase",
    "export",
    "import",
    "show",
    "get",
    "open",
    "list",
    "find",
    "search",
    "check",
    "total",
    "employee",
    "employees",
    "shipment",
    "shipments",
    "customer",
    "customers",
    "buyer",
    "buyers",
    "supplier",
    "suppliers",
    "product",
    "products",
    "invoice",
    "invoices",
    "contract",
    "contracts",
    "enquiry",
    "enquiries",
    "freight",
    "container",
    "packing",
    "dashboard",
    "monthly",
    "top",
    "my",
    "second",
    "third",
    "fourth",
    "last",
    "how",
    "many",
    "linked",
    "commodity",
    "country",
}


def expand_business_reference_candidates(ref: str) -> list[str]:
    """Expand short numeric refs like REF-00018 -> ['REF-000018', 'REF-00018']."""
    cleaned = ref.strip().upper()
    m = re.fullmatch(r"REF-(\d+)", cleaned)
    if not m:
        return [cleaned]
    digits = m.group(1)
    if len(digits) < 6:
        padded = f"REF-{int(digits):06d}"
        if padded != cleaned:
            return [padded, cleaned]
    return [cleaned]


def _normalize_possessives(message: str) -> str:
    """Convert 'Pallavi's contracts' and 'Pallavi role/contracts/enquiries' to '... of Pallavi'."""
    msg = re.sub(
        r"\b([A-Za-z][A-Za-z0-9]{1,35})['’]s\s+"
        r"(contracts?|sales\s+contracts?|enquir(?:y|ies)|shipments?|invoices?|leaves?|"
        r"role|department|designation|email|phone|manager|permissions?)\b",
        r"\2 of \1",
        message,
        flags=re.IGNORECASE,
    )

    def _prefix_repl(match: re.Match[str]) -> str:
        prefix = match.group(1) or ""
        person = match.group(2)
        noun = match.group(3)
        if person.lower() in _NON_PERSON_PREFIX_WORDS:
            return match.group(0)
        return f"{prefix}{noun} of {person}"

    msg = re.sub(
        r"(^|\b(?:show|check|get|list|give\s+me)\s+)([A-Za-z][A-Za-z0-9]{1,30})\s+"
        r"(contracts?|sales\s+contracts?|enquir(?:y|ies)|leaves?|"
        r"role|department|designation|email|phone|reporting\s+manager|manager|permissions?)\b",
        _prefix_repl,
        msg,
        flags=re.IGNORECASE,
    )
    return msg


def _extract_entities(message: str) -> ExtractedEntities:
    message = _normalize_possessives(message)
    entities = ExtractedEntities()
    lower = message.lower()

    if m := _REF_PATTERN.search(message):
        entities.business_reference = m.group(1).upper()
    if m := _SC_PATTERN.search(message):
        entities.sales_contract_number = m.group(1)
    if m := _PC_PATTERN.search(message):
        entities.purchase_contract_number = m.group(1)
    if m := _INV_PATTERN.search(message):
        entities.invoice_number = m.group(1)
    if m := _SHIP_PATTERN.search(message):
        entities.shipment_number = m.group(1)
    elif (
        (m_agpl := _AGPL_REF_PATTERN.search(message))
        and not entities.sales_contract_number
        and not entities.purchase_contract_number
    ):
        entities.shipment_number = m_agpl.group(1)
    if m := _PL_PATTERN.search(message):
        entities.packing_list_number = m.group(1).upper()
    if m := _ENQ_PATTERN.search(message):
        entities.enquiry_number = m.group(1).upper()
    if m := _CONTAINER_PATTERN.search(message):
        entities.container_number = m.group(1).upper()

    if re.search(r"\b(?:executed|stuffed)\b", lower):
        entities.tab = "executed"
    elif re.search(r"\bpending\b", lower) and "shipment" in lower:
        entities.tab = "pending"
    elif re.search(r"\b(?:completed|cancelled|canceled)\b", lower) and "shipment" in lower:
        entities.tab = "all"

    if re.search(r"\bref(?:erence)?\s*(?:numbers?|nos?|ids?)\b", lower):
        entities.ref_only = True

    if "pie chart" in lower:
        entities.chart_type = "pie"
    elif "bar chart" in lower:
        entities.chart_type = "bar"
    elif "line chart" in lower:
        entities.chart_type = "line"

    for key, canonical in _STATUS_KEYWORDS.items():
        if key == "open_status":
            continue
        if re.search(rf"\b{re.escape(key)}\b", lower):
            entities.status = canonical
            break

    if re.search(r"\b(?:created\s+today|today)\b", lower):
        entities.date_filter = "today"
    elif re.search(r"\b(?:this\s+week)\b", lower):
        entities.date_filter = "this_week"
    elif re.search(r"\b(?:this\s+month)\b", lower):
        entities.date_filter = "this_month"

    for pat, idx in _ORDINAL_PATTERNS:
        if pat.search(lower):
            entities.ordinal_index = idx
            break

    # Extract destination like "to Dubai", "only Dubai shipments", "contracts for Dubai"
    dest_match = re.search(
        r"\b(?:to|destination)\s+([A-Z][a-zA-Z0-9\s-]{1,30}?)(?=\s+(?:created|today|shipment|"
        r"shipments|contract|only|decreasing|declining|dropping|increasing|growing|falling|$)|[?.!]|$)",
        message,
        re.IGNORECASE,
    ) or re.search(
        r"\bonly\s+([A-Z][a-zA-Z0-9\s-]{1,25}?)\s+(?:shipment|shipments)\b",
        message,
        re.IGNORECASE,
    )
    if dest_match:
        cand = dest_match.group(1).strip()
        if cand.lower() not in _STOP_EXTRACTED_WORDS and cand.lower() != "ref":
            entities.destination = cand

    origin_match = re.search(
        r"\b(?:from|origin)\s+([A-Z][a-zA-Z0-9\s-]{1,30}?)(?=\s+(?:to|shipment|shipments|$)|[?.!]|$)",
        message,
        re.IGNORECASE,
    )
    if origin_match:
        entities.origin = origin_match.group(1).strip()

    # Customer / entity extraction: "customer ABC Ltd", "contracts of Pallavi",
    # "invoices of VELES", "shipments for First Global", "Search shipment Charles"
    cust_match = (
        re.search(
            r"\b(?:customer|buyer)\s+(?:named\s+|is\s+)?([A-Za-z0-9&.,' -]{2,60}?)(?=[?.!]|$)",
            message,
            re.IGNORECASE,
        )
        or re.search(
            r"\b(?:sales\s+contracts?|contracts?|invoices?|shipments?|enquiries?|leaves?)\s+"
            r"(?:for|of|by|with|under)\s+([A-Za-z0-9&.,' -]{2,60}?)(?=[?.!]|$)",
            message,
            re.IGNORECASE,
        )
        or re.search(
            r"\b(?:search|find|get|show)\s+(?:sales\s+contracts?|contracts?|shipments?|"
            r"invoices?|enquiries?)\s+([A-Za-z][A-Za-z0-9&.,' -]{1,50}?)(?=[?.!]|$)",
            message,
            re.IGNORECASE,
        )
    )
    if cust_match:
        raw_cust = cust_match.group(1).strip()
        raw_words = [w.lower() for w in re.split(r"\s+", raw_cust) if w]
        blocked_cust = _STOP_EXTRACTED_WORDS | {
            "in",
            "for",
            "to",
            "from",
            "created",
            "pending",
            "executed",
            "stuffed",
            "delayed",
            "active",
            "status",
            "detail",
            "details",
            "info",
            "information",
        }
        leading_fillers = {
            "in",
            "for",
            "to",
            "from",
            "of",
            "by",
            "with",
            "under",
            "created",
            "named",
            "status",
            "detail",
            "details",
            "info",
            "information",
            "only",
            "pending",
            "executed",
            "stuffed",
            "delayed",
            "active",
            "all",
        }
        if (
            raw_cust.lower() not in blocked_cust
            and raw_words
            and raw_words[0] not in leading_fillers
            and not _REF_PATTERN.search(raw_cust)
            and not _SC_PATTERN.search(raw_cust)
            and not _INV_PATTERN.search(raw_cust)
            and not _AGPL_REF_PATTERN.search(raw_cust)
        ):
            entities.customer_name = raw_cust

    # Supplier extraction: "supplier Prairie Farms"
    sup_match = re.search(
        r"\b(?:supplier|seller|vendor)\s+(?:named\s+)?([A-Za-z0-9&.,' -]{2,60}?)(?=[?.!]|$)",
        message,
        re.IGNORECASE,
    )
    if sup_match:
        sup_cand = sup_match.group(1).strip()
        if not _REF_PATTERN.search(sup_cand) and sup_cand.lower() not in _STOP_EXTRACTED_WORDS:
            entities.supplier_name = sup_cand

    # Product extraction ("Show products Wheat", "Yellow Millet shipments")
    prod_match = (
        re.search(
            r"\bproducts?\s+(?:for|named|like)?\s*([A-Za-z0-9&.,' -]{2,50}?)(?=[?.!]|$)",
            message,
            re.IGNORECASE,
        )
        or re.search(
            r"\b(?:show|find|get|search|list)\s+([A-Za-z0-9-]{2,40})\s+products?\b",
            message,
            re.IGNORECASE,
        )
        or re.search(
            r"\b(?:buys?|purchases?|orders?)\s+(?:the\s+)?(?:most|highest|top)\s+"
            r"([A-Za-z0-9\s-]{2,40}?)(?=[?.!]|$)",
            message,
            re.IGNORECASE,
        )
    )
    if prod_match:
        candidate = prod_match.group(1).strip()
        if candidate.lower() not in _STOP_EXTRACTED_WORDS:
            entities.product_name = candidate
    else:
        body = re.sub(
            r"^\s*(?:show|list|find|get|search|open|give\s+me)\s+",
            "",
            message,
            flags=re.IGNORECASE,
        ).strip()
        commodity_prefix = re.match(
            r"^([A-Za-z][A-Za-z0-9\s-]{2,40}?)\s+(?:sales\s+|purchase\s+)?(?:shipments?|contracts?)\s*[?.!]*$",
            body,
            re.IGNORECASE,
        )
        if commodity_prefix:
            cand = commodity_prefix.group(1).strip()
            words = {w.lower() for w in re.split(r"\s+", cand) if w}
            blocked_words = _STOP_EXTRACTED_WORDS | {
                "show",
                "list",
                "find",
                "get",
                "search",
                "open",
                "sales",
                "purchase",
                "count",
                "how",
                "many",
                "second",
                "third",
                "fourth",
                "last",
                "linked",
                "monthly",
                "ref",
            }
            if words and not (words & blocked_words):
                entities.product_name = cand

    return entities


def _is_bare_reference(message: str, entities: ExtractedEntities) -> bool:
    tokens = [t for t in re.split(r"\s+", message.strip()) if t]
    has_ref = any(
        [
            entities.business_reference,
            entities.sales_contract_number,
            entities.purchase_contract_number,
            entities.invoice_number,
            entities.shipment_number,
            entities.packing_list_number,
            entities.enquiry_number,
            entities.container_number,
        ]
    )
    return has_ref and len(tokens) <= 4


def _detect_investigation_subject(
    cleaned: str, lower: str, entities: ExtractedEntities
) -> str | None:
    """Detect deep-research / complete-info investigation queries for any ERP entity."""
    m = re.search(
        r"\b(?:complete\s+(?:information|details?|profile|records?|data)|"
        r"full\s+(?:information|details?|profile|investigation|overview)|"
        r"(?:tell\s+me\s+)?everything|deep\s+research|investigat(?:e|ion)|"
        r"360\s*(?:degree\s+)?view|all\s+(?:data|records?|details?|information))\s+"
        r"(?:about|for|of|on)\s+(?:customer\s+|supplier\s+|employee\s+|shipment\s+|"
        r"contract\s+|invoice\s+)?([A-Za-z0-9&.,'/_ -]{2,70}?)(?=[?.!]|$)",
        cleaned,
        re.IGNORECASE,
    ) or re.match(
        r"^\s*investigate\s+(?:customer\s+|supplier\s+|employee\s+|shipment\s+|"
        r"contract\s+|invoice\s+)?([A-Za-z0-9&.,'/_ -]{2,70}?)\s*[?.!]*$",
        cleaned,
        re.IGNORECASE,
    )
    if not m:
        return None
    subj = m.group(1).strip()
    if subj.lower() in {"dashboard", "erp", "system", "sales", "shipments", "contracts"}:
        return None
    return subj


def _detect_analytics_metric(
    lower: str,
    entities: ExtractedEntities,
    memory: AgentTurnMemory | None = None,
) -> str | None:
    """Classify analytics, ranking, KPI, prediction, diagnostic & chart requests."""
    if re.search(
        r"\b(?:complete\s+(?:information|details?|profile)|everything\s+about|"
        r"deep\s+research|investigat(?:e|ion)|360\s*view)\b",
        lower,
    ):
        return None
    if re.search(
        r"\b(?:predict|forecast|project(?:ion)?)\s+(?:the\s+)?next\s+(?:quarter|month|year)\b",
        lower,
    ):
        if entities.chart_type is None:
            entities.chart_type = "line"
        if not entities.product_name and memory and memory.last_product_filter:
            entities.product_name = memory.last_product_filter
        return "predict_next_quarter"
    if re.search(
        r"\bwhy\b.*?\b(?:decreasing|declining|dropping|falling|down|slowing|increasing|growing)\b",
        lower,
    ):
        if entities.chart_type is None:
            entities.chart_type = "bar"
        return "export_decline_diagnostic"
    if re.search(r"\b(?:yearly|annual)\s+trend\b|\btrend\b", lower) and (
        "yearly" in lower or "annual" in lower or (memory and memory.last_product_filter)
    ):
        if entities.chart_type is None:
            entities.chart_type = "line"
        if not entities.product_name and memory and memory.last_product_filter:
            entities.product_name = memory.last_product_filter
        return "yearly_trend"
    if re.search(
        r"\bwhich\s+(?:customer|buyer)\s+(?:buys?|purchases?|orders?)\s+(?:the\s+)?most\b",
        lower,
    ):
        if entities.chart_type is None:
            entities.chart_type = "bar"
        return "product_top_customers"
    if re.search(r"\b(?:sales\s+team|employee\s+performance|top\s+employees?)\b", lower):
        if "chart" in lower and entities.chart_type is None:
            entities.chart_type = "bar"
        return "sales_team"
    if re.search(
        r"\b(?:enquiry\s+conversion|contract\s+conversion|sales\s+conversion|"
        r"conversion\s*%?|conversion\s+rate)\b",
        lower,
    ):
        if "chart" in lower and entities.chart_type is None:
            entities.chart_type = "pie"
        return "enquiry_conversion"
    if re.search(r"\b(?:top\s+customers?|buyer\s+analysis)\b", lower):
        return "top_customers"
    if re.search(r"\b(?:top\s+suppliers?|supplier\s+analysis)\b", lower):
        return "top_suppliers"
    if re.search(
        r"\b(?:top\s+products?|top\s+commodities|commodity\s+(?:analysis|distribution)|"
        r"product\s+distribution)\b",
        lower,
    ):
        return "top_products"
    if re.search(
        r"\b(?:top\s+countries|top\s+destinations?|country\s+(?:analysis|distribution)|"
        r"destination\s+distribution)\b",
        lower,
    ):
        return "top_countries"
    if re.search(
        r"\b(?:shipment\s+status\s+analysis|delayed\s+shipments?\s+analysis|"
        r"executed\s+shipments?\s+analysis|pending\s+shipments?\s+analysis|"
        r"shipment\s+analysis|shipments?\s+(?:status\s+)?analytics)\b",
        lower,
    ):
        return "shipment_status"
    if re.search(r"\b(?:monthly\s+sales|revenue\s+analysis)\b", lower):
        return "monthly_sales"
    if re.search(r"\bmonthly\s+shipments?\b", lower):
        return "monthly_shipments"
    if re.search(r"\bfreight\s+analysis\b", lower):
        return "freight"
    if re.search(r"\bcontainer\s+utilization\b", lower):
        return "containers"
    if re.search(r"\bpurchase\s+analysis\b", lower):
        return "purchases"
    if re.search(r"\binvoice\s+collection\b", lower):
        return "invoices"
    if entities.chart_type is not None or re.search(
        r"\b(?:make\s+(?:a\s+)?(?:pie|bar|line\s+)?chart|make\s+chart|show\s+chart|show\s+graph|"
        r"visualize|analytics)\b",
        lower,
    ):
        if entities.chart_type is None:
            is_yearly = bool(memory and memory.last_analytics_metric == "yearly_trend")
            entities.chart_type = "line" if is_yearly else "bar"
        if memory and memory.last_analytics_metric:
            if not entities.product_name and memory.last_product_filter:
                entities.product_name = memory.last_product_filter
            return memory.last_analytics_metric
        return "dashboard"
    if "dashboard" in lower and "summary" not in lower:
        return "dashboard"
    return None


def _detect_employee_query(cleaned: str, lower: str) -> tuple[str | None, str | None]:
    """Return (employee_name, attribute) for HR/Employee/Role queries."""
    normalized = _normalize_possessives(cleaned)
    m_attr = re.search(
        r"\b(?:check\s+)?(role|department|designation|email|phone|mobile|"
        r"reporting\s+manager|manager|permissions?|status)\s+(?:of|for)\s+"
        r"([A-Za-z][A-Za-z\s.'-]{1,40}?)(?=[?.!]|$)",
        normalized,
        re.IGNORECASE,
    )
    if m_attr:
        attr = m_attr.group(1).lower().strip()
        person = m_attr.group(2).strip()
        if (
            person.lower() not in _STOP_EXTRACTED_WORDS
            and not _REF_PATTERN.search(person)
            and not re.search(
                r"\b(?:shipment|contract|invoice|order|customer|buyer|supplier)\b", person, re.I
            )
        ):
            return person, attr

    m_who = re.search(
        r"\bwho\s+is\s+(?:employee\s+)?([A-Za-z][A-Za-z\s.'-]{1,40}?)(?=[?.!]|$)",
        normalized,
        re.IGNORECASE,
    )
    if m_who:
        person = m_who.group(1).strip()
        if not re.search(
            r"\b(?:the\s+)?(?:customer|buyer|supplier|seller|vendor|importer|exporter)\b",
            person,
            re.IGNORECASE,
        ):
            return person, "profile"

    if re.search(r"\bemployees?\b", lower):
        return "", "list"
    return None, None


def detect_intent_and_entities(
    message: str,
    memory: AgentTurnMemory | None = None,
) -> DetectedIntent:
    """Detect ERP intent, follow-up context, or classify non-ERP general conversation."""
    cleaned = message.strip()
    normalized = _normalize_possessives(cleaned)
    lower = normalized.lower()
    entities = _extract_entities(cleaned)
    has_memory = bool(
        memory
        and (
            memory.last_results
            or memory.selected_record
            or memory.last_shipment
            or memory.last_contract
        )
    )

    # 0a-pre. Deep-Research Investigation ("Show complete information about Charles Jackson", etc.)
    inv_subj = _detect_investigation_subject(cleaned, lower, entities)
    if inv_subj:
        entities.investigation_subject = inv_subj
        if (
            not entities.customer_name
            and not entities.business_reference
            and not entities.sales_contract_number
            and not entities.shipment_number
            and not entities.invoice_number
        ):
            entities.customer_name = inv_subj
        entities.requested_sections = [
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
        ]
        return DetectedIntent(
            intent="investigate_entity",
            is_erp_query=True,
            entities=entities,
            module="investigation",
        )

    # 0a. Analytics, Rankings, Conversion %, KPIs & Charts
    if analytics_metric := _detect_analytics_metric(lower, entities, memory):
        entities.analytics_metric = analytics_metric
        return DetectedIntent(
            intent="analytics_query",
            is_erp_query=True,
            entities=entities,
            module="reports",
        )

    # 0b. Reference-scoped Relationship Queries ("Customer of REF-00018", "Supplier of REF-00018",
    # "Packing List of REF-00018", "Container of REF-00018", "Freight of REF-00018", etc.)
    if entities.business_reference:
        if re.search(r"\b(?:packing\s+list)\b", lower):
            entities.target_field = "packing_list"
            return DetectedIntent(
                intent="ref_attribute", is_erp_query=True, entities=entities, module="packing_lists"
            )
        if re.search(r"\bcontainer\b", lower):
            entities.target_field = "container"
            return DetectedIntent(
                intent="ref_attribute", is_erp_query=True, entities=entities, module="shipments"
            )
        if re.search(r"\b(?:freight|quote)\b", lower):
            entities.target_field = "freight"
            return DetectedIntent(
                intent="ref_attribute", is_erp_query=True, entities=entities, module="freight"
            )
        if re.search(r"\b(?:supplier|seller|vendor)\b", lower):
            entities.target_field = "supplier"
            return DetectedIntent(
                intent="ref_attribute",
                is_erp_query=True,
                entities=entities,
                module="purchase_contracts",
            )
        if re.search(r"\b(?:customer|buyer)\b", lower):
            entities.target_field = "customer"
            return DetectedIntent(
                intent="ref_attribute", is_erp_query=True, entities=entities, module="shipments"
            )
        if re.search(r"\bsales\s+contract\b", lower):
            entities.target_field = "sales_contract"
            return DetectedIntent(
                intent="ref_attribute",
                is_erp_query=True,
                entities=entities,
                module="sales_contracts",
            )
        if re.search(r"\binvoice\b", lower):
            entities.target_field = "invoice"
            return DetectedIntent(
                intent="ref_attribute", is_erp_query=True, entities=entities, module="invoices"
            )

    # 0c. Employee / HRMS / Role Questions ("Who is Pallavi", "Check role of Pallavi", etc.)
    if not re.search(r"\bleaves?\b", lower):
        emp_name, emp_attr = _detect_employee_query(cleaned, lower)
        if emp_name is not None:
            if emp_attr == "list" and re.search(r"\b(?:how\s+many|count)\b", lower):
                return DetectedIntent(
                    intent="followup_count",
                    is_erp_query=True,
                    entities=entities,
                    module="employees",
                )
            entities.employee_name = emp_name or None
            entities.target_field = emp_attr
            return DetectedIntent(
                intent="employee_lookup",
                is_erp_query=True,
                entities=entities,
                module="employees",
            )

    # 1. Freight for a specific shipment / general freight quotes
    if "freight" in lower or "quote" in lower:
        return DetectedIntent(
            intent="get_freight",
            is_erp_query=True,
            entities=entities,
            module="freight",
        )

    # 2. Follow-ups over stored conversation ERP memory
    if has_memory:
        if (
            re.search(
                r"\b(?:only|just|give\s+me)?\s*(?:the\s+)?ref(?:erence)?\s*(?:numbers?|nos?|ids?)?\b",
                lower,
            )
            and not entities.business_reference
            and "shipment" not in lower
            and entities.tab is None
            and entities.status is None
        ):
            entities.target_field = "ref"
            return DetectedIntent(
                intent="followup_extract_field",
                is_erp_query=True,
                entities=entities,
                module=memory.last_module if memory else None,
            )

        if (
            (
                re.search(
                    r"\b(?:who\s+is\s+(?:the\s+)?(?:customer|buyer)|customer\s+name|which\s+customer|"
                    r"who\s+bought|buyer)\b",
                    lower,
                )
                or re.fullmatch(r"(?:customer|buyer)\s*\??", lower)
            )
            and "show customer" not in lower
            and "search" not in lower
        ):
            entities.target_field = "customer"
            return DetectedIntent(
                intent="followup_record_question",
                is_erp_query=True,
                entities=entities,
                module=memory.last_module if memory else None,
            )

        if (
            re.search(r"\b(?:who\s+is\s+(?:the\s+)?(?:supplier|seller)|supplier\s+name)\b", lower)
            or re.fullmatch(r"(?:supplier|seller)\s*\??", lower)
        ) and "show supplier" not in lower:
            entities.target_field = "supplier"
            return DetectedIntent(
                intent="followup_record_question",
                is_erp_query=True,
                entities=entities,
                module=memory.last_module if memory else None,
            )

        if re.fullmatch(r"(?:show\s+)?containers?\s*\??", lower) or re.search(
            r"\b(?:which|what\s+is\s+the)\s+container\b", lower
        ):
            entities.target_field = "container"
            return DetectedIntent(
                intent="followup_record_question",
                is_erp_query=True,
                entities=entities,
                module="shipments",
            )

        if re.search(
            r"\b(?:what(?:'s|\s+is)\s+(?:the\s+)?destination|where\s+is\s+it\s+going|destination\s*\??)\b",
            lower,
        ):
            entities.target_field = "destination"
            return DetectedIntent(
                intent="followup_record_question",
                is_erp_query=True,
                entities=entities,
                module=memory.last_module if memory else None,
            )

        if re.search(r"\b(?:what\s+is\s+the\s+total\s+quantity|total\s+quantity)\b", lower):
            return DetectedIntent(
                intent="followup_sum_quantity",
                is_erp_query=True,
                entities=entities,
                module=memory.last_module if memory else None,
            )

        if (
            re.search(
                r"\b(?:highest|largest|biggest|max(?:imum)?)\s+(?:quantity|qty|tonnage|volume)\b",
                lower,
            )
        ):
            return DetectedIntent(
                intent="followup_highest_quantity",
                is_erp_query=True,
                entities=entities,
                module=memory.last_module if memory else None,
            )

        if re.search(
            r"\bcompare\b.*?\b(?:last|previous|prior)\s+(?:shipment|contract|order)\b",
            lower,
        ):
            mod = (
                "shipments"
                if "shipment" in lower
                else (memory.last_module if memory else None)
            )
            return DetectedIntent(
                intent="followup_compare",
                is_erp_query=True,
                entities=entities,
                module=mod,
            )

        if re.search(r"\b(?:total\s+invoice|invoice\s+total)\b", lower):
            entities.target_field = "total_invoice"
            return DetectedIntent(
                intent="followup_record_question",
                is_erp_query=True,
                entities=entities,
                module="invoices",
            )

        if re.search(r"\bexport\s+documents?\b", lower):
            entities.target_field = "export_documents"
            return DetectedIntent(
                intent="followup_record_question",
                is_erp_query=True,
                entities=entities,
                module=memory.last_module if memory else "shipments",
            )

        if re.fullmatch(r"(?:show\s+)?timelines?\s*\??", lower) or re.search(
            r"\b(?:what(?:'s|\s+is)\s+(?:the\s+)?timeline|shipment\s+timeline|milestones?)\b",
            lower,
        ):
            entities.target_field = "timeline"
            return DetectedIntent(
                intent="followup_record_question",
                is_erp_query=True,
                entities=entities,
                module=memory.last_module if memory else "shipments",
            )

        if re.search(
            r"\b(?:explain\s+delays?|why\s+is\s+(?:it|shipment)\s+delayed|delay\s+reasons?|"
            r"reasons?\s+for\s+delay)\b",
            lower,
        ):
            entities.target_field = "delay_reason"
            return DetectedIntent(
                intent="followup_record_question",
                is_erp_query=True,
                entities=entities,
                module=memory.last_module if memory else "shipments",
            )

        if re.fullmatch(r"(?:open|show|view)\s+(?:it|that|this)\s*[.?!]*", lower):
            entities.ordinal_index = None
            return DetectedIntent(
                intent="open_ordinal",
                is_erp_query=True,
                entities=entities,
                module=memory.last_module if memory else None,
            )

        if (
            entities.destination
            and re.search(r"\b(?:only|filter)\b", lower)
            and (memory and memory.last_module == "shipments")
        ):
            return DetectedIntent(
                intent="followup_filter_list",
                is_erp_query=True,
                entities=entities,
                module="shipments",
            )

    # Ordinal selection ("Open first contract", "Open first executed shipment", etc.)
    has_ordinal_erp_target = bool(
        re.search(
            r"\b(?:first|1st|second|2nd|third|3rd|fourth|4th|last)\s+"
            r"(?:one|item|record|row|result|executed|stuffed|pending|delayed|active|"
            r"shipment|shipments|sales\s+contract|purchase\s+contract|contract|contracts|"
            r"invoice|invoices|packing\s+list)\b",
            lower,
        )
    )
    if (
        entities.ordinal_index is not None
        and has_ordinal_erp_target
        and not entities.customer_name
        and not entities.supplier_name
        and ("open" in lower or "show" in lower or "select" in lower or "details" in lower)
    ):
        target_mod = memory.last_module if memory else None
        if "shipment" in lower or entities.tab is not None:
            target_mod = "shipments"
        elif "sales contract" in lower or ("contract" in lower and "purchase" not in lower):
            target_mod = "sales_contracts"
        elif "purchase contract" in lower:
            target_mod = "purchase_contracts"
        elif "invoice" in lower:
            target_mod = "invoices"
        elif "packing list" in lower:
            target_mod = "packing_lists"
        if target_mod is not None:
            return DetectedIntent(
                intent="open_ordinal",
                is_erp_query=True,
                entities=entities,
                module=target_mod,
            )

    # 3. Direct Reference Resolution ("Open REF-00018", "SC-00045", "INV-00045", "SHIP-00012")
    has_any_ref = any(
        [
            entities.sales_contract_number,
            entities.purchase_contract_number,
            entities.invoice_number,
            entities.shipment_number,
            entities.business_reference,
            entities.packing_list_number,
            entities.enquiry_number,
            entities.container_number,
        ]
    )
    has_ref_verb = (
        _is_bare_reference(cleaned, entities)
        or "open" in lower
        or "show" in lower
        or "get" in lower
    )
    if has_any_ref and has_ref_verb:
        mod = "shipments"
        if entities.sales_contract_number:
            mod = "sales_contracts"
        elif entities.purchase_contract_number:
            mod = "purchase_contracts"
        elif entities.invoice_number:
            mod = "invoices"
        elif entities.packing_list_number:
            mod = "packing_lists"
        elif entities.enquiry_number:
            mod = "enquiries"
        elif entities.container_number:
            mod = "containers"
        return DetectedIntent(
            intent="open_reference",
            is_erp_query=True,
            entities=entities,
            module=mod,
        )

    # 4. Aggregation / Count / Leave / Delay checks on ERP
    if re.search(r"\b(?:how\s+many|count)\b", lower) and any(t in lower for t in _ERP_DOMAIN_TERMS):
        if "leave" in lower:
            entities.target_field = "count"
            return DetectedIntent(
                intent="leave_lookup",
                is_erp_query=True,
                entities=entities,
                module="leaves",
            )
        if "shipment" in lower:
            return DetectedIntent(
                intent="followup_count",
                is_erp_query=True,
                entities=entities,
                module="shipments",
            )
        if "purchase contract" in lower:
            return DetectedIntent(
                intent="followup_count",
                is_erp_query=True,
                entities=entities,
                module="purchase_contracts",
            )
        if "contract" in lower:
            return DetectedIntent(
                intent="followup_count",
                is_erp_query=True,
                entities=entities,
                module="sales_contracts",
            )
        if "invoice" in lower:
            return DetectedIntent(
                intent="followup_count",
                is_erp_query=True,
                entities=entities,
                module="invoices",
            )
        if "enquir" in lower:
            return DetectedIntent(
                intent="followup_count",
                is_erp_query=True,
                entities=entities,
                module="enquiries",
            )
        if "customer" in lower or "buyer" in lower:
            return DetectedIntent(
                intent="followup_count",
                is_erp_query=True,
                entities=entities,
                module="customers",
            )
        if "supplier" in lower or "seller" in lower or "vendor" in lower:
            return DetectedIntent(
                intent="followup_count",
                is_erp_query=True,
                entities=entities,
                module="suppliers",
            )
        if "employee" in lower or "staff" in lower:
            return DetectedIntent(
                intent="followup_count",
                is_erp_query=True,
                entities=entities,
                module="employees",
            )
        if "product" in lower:
            return DetectedIntent(
                intent="followup_count",
                is_erp_query=True,
                entities=entities,
                module="products",
            )

    if re.search(r"\b(?:leaves?|leave\s+requests?)\b", lower):
        return DetectedIntent(
            intent="leave_lookup",
            is_erp_query=True,
            entities=entities,
            module="leaves",
        )

    if "delayed" in lower and "shipment" in lower:
        entities.status = "Delayed"
        return DetectedIntent(
            intent="followup_delayed",
            is_erp_query=True,
            entities=entities,
            module="shipments",
        )

    if re.search(r"\b(?:what\s+is\s+the\s+total\s+quantity|total\s+quantity)\b", lower):
        return DetectedIntent(
            intent="followup_sum_quantity",
            is_erp_query=True,
            entities=entities,
            module="shipments",
        )

    # 5. Standard Module Intents
    if "dashboard" in lower:
        return DetectedIntent(
            intent="dashboard_summary",
            is_erp_query=True,
            entities=entities,
            module="reports",
        )
    if "sales report" in lower:
        return DetectedIntent(
            intent="sales_report",
            is_erp_query=True,
            entities=entities,
            module="reports",
        )
    if "packing list" in lower:
        return DetectedIntent(
            intent="search_packing_lists",
            is_erp_query=True,
            entities=entities,
            module="packing_lists",
        )
    if "enquir" in lower:
        return DetectedIntent(
            intent="search_enquiries",
            is_erp_query=True,
            entities=entities,
            module="enquiries",
        )
    if "container" in lower:
        return DetectedIntent(
            intent="search_containers",
            is_erp_query=True,
            entities=entities,
            module="containers",
        )
    if "purchase contract" in lower:
        return DetectedIntent(
            intent="search_purchase_contracts",
            is_erp_query=True,
            entities=entities,
            module="purchase_contracts",
        )
    if "sales contract" in lower or ("contract" in lower and not entities.purchase_contract_number):
        return DetectedIntent(
            intent="search_sales_contracts",
            is_erp_query=True,
            entities=entities,
            module="sales_contracts",
        )
    if "invoice" in lower:
        return DetectedIntent(
            intent="search_invoices",
            is_erp_query=True,
            entities=entities,
            module="invoices",
        )
    if "shipment" in lower:
        return DetectedIntent(
            intent="search_shipments",
            is_erp_query=True,
            entities=entities,
            module="shipments",
        )
    if "customer" in lower or "buyer" in lower:
        return DetectedIntent(
            intent="search_customers",
            is_erp_query=True,
            entities=entities,
            module="customers",
        )
    if "supplier" in lower or "seller" in lower or "vendor" in lower:
        return DetectedIntent(
            intent="search_suppliers",
            is_erp_query=True,
            entities=entities,
            module="suppliers",
        )
    if "product" in lower:
        return DetectedIntent(
            intent="search_products",
            is_erp_query=True,
            entities=entities,
            module="products",
        )

    return DetectedIntent(
        intent="general_chat",
        is_erp_query=False,
        entities=entities,
    )
