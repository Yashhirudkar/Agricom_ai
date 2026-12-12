"""ERP Knowledge Extractors converting NestJS JSON payloads into AI Documents.

Strictly communicates with ERP data via NestJsClient REST calls (never queries SQL tables).
Supports all 13 Agricom domain entities:
Customer, Supplier, Product, Sales Contract, Purchase Contract, Shipment, Invoice,
Packing List, Freight, Container, Company, Port, Warehouse.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from app.core.exceptions import NotFoundError
from app.models.schemas.knowledge import ExtractedKnowledgeDocument
from app.services.nestjs_client import NestJsClient
from app.tools.erp._shared import NestJsApiTool
from app.tools.permissions import ToolExecutionContext

SENSITIVE_KEYS = {
    "password",
    "bank_details",
    "bankdetails",
    "accountnumber",
    "account_number",
    "iban",
    "swiftcode",
    "swift_code",
}


def _safe_str(val: Any) -> str:
    if val is None:
        return "N/A"
    if isinstance(val, dict):
        for key in ("entityName", "name", "title", "code", "portName", "contractNumber"):
            if val.get(key):
                return str(val[key])
        return str(val)
    return str(val)


def _parse_iso_dt(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _redact_dict(payload: dict[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for k, v in payload.items():
        if k.lower() in SENSITIVE_KEYS:
            cleaned[k] = "[REDACTED]"
        elif isinstance(v, dict):
            cleaned[k] = _redact_dict(v)
        else:
            cleaned[k] = v
    return cleaned


def _extract_customer_or_supplier(
    record: dict[str, Any],
    *,
    entity_type: str,
    company_id: int | None,
) -> ExtractedKnowledgeDocument:
    entity_id = str(record.get("id", "unknown"))
    name = _safe_str(
        record.get("entityName") or record.get("name") or f"{entity_type} #{entity_id}"
    )
    country = _safe_str(record.get("country"))
    city = _safe_str(record.get("city"))
    address = _safe_str(record.get("address"))
    loading_addr = _safe_str(record.get("loadingAddress"))
    turnover = _safe_str(record.get("annualTurnover"))
    fin_status = _safe_str(record.get("financialStatus"))
    notes = _safe_str(record.get("productNotes"))
    role_name = _safe_str(record.get("partnerRole") or entity_type)

    natural_text = "\n".join(
        [
            f"# {entity_type.title()}: {name}",
            f"- Partner ID: {entity_id}",
            f"- Role Classification: {role_name}",
            f"- Country / City: {country} / {city}",
            f"- Registered Address: {address}",
            f"- Loading Address: {loading_addr}",
            f"- Annual Turnover: {turnover}",
            f"- Financial / Credit Status: {fin_status}",
            f"- Product Notes: {notes}",
        ]
    )
    relationships: list[dict[str, Any]] = []
    if record.get("partnerRoleId"):
        relationships.append(
            {
                "target_type": "partner_role",
                "target_id": str(record["partnerRoleId"]),
                "relation": "HAS_ROLE",
            }
        )
    return ExtractedKnowledgeDocument(
        entity_type=entity_type,
        entity_id=entity_id,
        module=entity_type,
        company_id=record.get("companyId") or company_id,
        title=f"{entity_type.title()}: {name}",
        natural_text=natural_text,
        metadata=_redact_dict(
            {
                "partner_id": entity_id,
                "country": record.get("country"),
                "city": record.get("city"),
                "partner_role_id": record.get("partnerRoleId"),
                "is_active": record.get("isActive", True),
            }
        ),
        relationships=relationships,
        tags=[t for t in [entity_type, str(record.get("country") or "").lower()] if t],
        source_info={"erp_endpoint": "/masters/partners", "module": entity_type},
        source_updated_at=_parse_iso_dt(record.get("updatedAt") or record.get("updated_at")),
    )


def _extract_product(
    record: dict[str, Any], *, company_id: int | None
) -> ExtractedKnowledgeDocument:
    entity_id = str(record.get("id", "unknown"))
    name = _safe_str(record.get("name") or f"Product #{entity_id}")
    natural_text = "\n".join(
        [
            f"# Product: {name}",
            f"- Product ID: {entity_id}",
            f"- Origin Country: {_safe_str(record.get('country'))}",
            f"- HS Code: {_safe_str(record.get('hsCode') or record.get('hs_code'))}",
            f"- Quality Sub-Type: {_safe_str(record.get('qualitySubType'))}",
            f"- Specification: {_safe_str(record.get('specification'))}",
            f"- 20ft / 40ft / 40HC Capacity: {_safe_str(record.get('qty20ftContainer'))} / "
            f"{_safe_str(record.get('qty40ftContainer'))} / "
            f"{_safe_str(record.get('qty40hcContainer'))}",
            f"- Truck / Wagon Capacity: {_safe_str(record.get('truckCapacity'))} / "
            f"{_safe_str(record.get('wagonCapacity'))}",
        ]
    )
    relationships = []
    if record.get("categoryId"):
        relationships.append(
            {
                "target_type": "category",
                "target_id": str(record["categoryId"]),
                "relation": "IN_CATEGORY",
            }
        )
    return ExtractedKnowledgeDocument(
        entity_type="product",
        entity_id=entity_id,
        module="product",
        company_id=record.get("companyId") or company_id,
        title=f"Product: {name}",
        natural_text=natural_text,
        metadata={
            "product_id": entity_id,
            "hs_code": record.get("hsCode") or record.get("hs_code"),
            "country": record.get("country"),
            "category_id": record.get("categoryId"),
        },
        relationships=relationships,
        tags=[t for t in ["product", str(record.get("hsCode") or "")] if t],
        source_info={"erp_endpoint": "/masters/products", "module": "product"},
        source_updated_at=_parse_iso_dt(record.get("updatedAt") or record.get("updated_at")),
    )


def _extract_sales_contract(
    record: dict[str, Any], *, company_id: int | None
) -> ExtractedKnowledgeDocument:
    entity_id = str(record.get("id", "unknown"))
    contract_no = _safe_str(record.get("contractNumber") or f"SC #{entity_id}")
    items = record.get("items") or []
    item_lines = [
        f"  - {_safe_str(it.get('productName') or it.get('product'))}: "
        f"{_safe_str(it.get('quantity'))} MT @ {_safe_str(it.get('unitPrice'))}"
        for it in (items if isinstance(items, list) else [])
    ]
    natural_text = "\n".join(
        [
            f"# Sales Contract: {contract_no}",
            f"- Contract ID: {entity_id}",
            f"- Export Commercial Code: {_safe_str(record.get('exportCommercialCode'))}",
            f"- Status: {_safe_str(record.get('status'))}",
            f"- Financial Year: {_safe_str(record.get('financialYear'))}",
            f"- Buyer: {_safe_str(record.get('buyer'))} (ID: {_safe_str(record.get('buyerId'))})",
            f"- Seller: {_safe_str(record.get('seller'))}",
            f"- Currency & Total Amount: {_safe_str(record.get('currencyCode'))} "
            f"{_safe_str(record.get('totalAmount'))}",
            f"- Total Quantity: {_safe_str(record.get('totalQuantity'))} MT",
            f"- Origin / Destination: {_safe_str(record.get('originCountry'))} -> "
            f"{_safe_str(record.get('destinationCountry'))}",
            f"- Port of Loading / Discharge: {_safe_str(record.get('portOfLoading'))} -> "
            f"{_safe_str(record.get('portOfDischarge'))}",
            f"- Terms & Conditions: {_safe_str(record.get('terms'))}",
            "## Line Items",
            *(item_lines or ["  - No line items attached."]),
        ]
    )
    relationships: list[dict[str, Any]] = []
    if record.get("buyerId"):
        relationships.append(
            {"target_type": "customer", "target_id": str(record["buyerId"]), "relation": "SOLD_TO"}
        )
    return ExtractedKnowledgeDocument(
        entity_type="sales_contract",
        entity_id=entity_id,
        module="sales_contract",
        company_id=record.get("companyId") or company_id,
        title=f"Sales Contract {contract_no}",
        natural_text=natural_text,
        metadata={
            "contract_id": entity_id,
            "contract_number": contract_no,
            "status": record.get("status"),
            "customer_id": record.get("buyerId"),
            "financial_year": record.get("financialYear"),
            "currency": record.get("currencyCode"),
        },
        relationships=relationships,
        tags=[t for t in ["sales_contract", str(record.get("status") or "").lower()] if t],
        source_info={"erp_endpoint": "/sales-contracts", "module": "sales_contract"},
        source_updated_at=_parse_iso_dt(record.get("updatedAt") or record.get("contractDate")),
    )


def _extract_purchase_contract(
    record: dict[str, Any], *, company_id: int | None
) -> ExtractedKnowledgeDocument:
    entity_id = str(record.get("id", "unknown"))
    contract_no = _safe_str(record.get("contractNumber") or f"PC #{entity_id}")
    natural_text = "\n".join(
        [
            f"# Purchase Contract: {contract_no}",
            f"- Contract ID: {entity_id}",
            f"- Type: {_safe_str(record.get('purchaseType'))} | "
            f"Status: {_safe_str(record.get('status'))}",
            f"- Linked Sales Contract ID: {_safe_str(record.get('salesContractId'))}",
            f"- Supplier: {_safe_str(record.get('seller'))} "
            f"(ID: {_safe_str(record.get('sellerId'))})",
            f"- Quantity: {_safe_str(record.get('quantity'))} MT",
            f"- Delivery / Loading Place: {_safe_str(record.get('deliveryPlace'))} / "
            f"{_safe_str(record.get('placeOfLoading'))}",
            f"- Payment Terms: {_safe_str(record.get('paymentTermsText'))}",
        ]
    )
    relationships: list[dict[str, Any]] = []
    if record.get("salesContractId"):
        relationships.append(
            {
                "target_type": "sales_contract",
                "target_id": str(record["salesContractId"]),
                "relation": "SUPPLIES_CONTRACT",
            }
        )
    if record.get("sellerId"):
        relationships.append(
            {
                "target_type": "supplier",
                "target_id": str(record["sellerId"]),
                "relation": "PURCHASED_FROM",
            }
        )
    return ExtractedKnowledgeDocument(
        entity_type="purchase_contract",
        entity_id=entity_id,
        module="purchase_contract",
        company_id=record.get("companyId") or company_id,
        title=f"Purchase Contract {contract_no}",
        natural_text=natural_text,
        metadata={
            "contract_id": entity_id,
            "contract_number": contract_no,
            "purchase_type": record.get("purchaseType"),
            "status": record.get("status"),
            "sales_contract_id": record.get("salesContractId"),
            "supplier_id": record.get("sellerId"),
        },
        relationships=relationships,
        tags=[t for t in ["purchase_contract", str(record.get("purchaseType") or "").lower()] if t],
        source_info={"erp_endpoint": "/purchase-contracts", "module": "purchase_contract"},
        source_updated_at=_parse_iso_dt(record.get("updatedAt") or record.get("contractDate")),
    )


def _extract_shipment(
    record: dict[str, Any], *, company_id: int | None
) -> ExtractedKnowledgeDocument:
    entity_id = str(record.get("id", "unknown"))
    ref = _safe_str(
        record.get("shipmentNo")
        or record.get("shipmentReference")
        or f"Shipment #{entity_id}"
    )
    natural_text = "\n".join(
        [
            f"# Shipment: {ref}",
            f"- Shipment ID: {entity_id}",
            f"- Sales Contract ID: {_safe_str(record.get('salesContractId'))}",
            f"- Status: {_safe_str(record.get('status'))} | "
            f"Execution Status: {_safe_str(record.get('executionStatus'))}",
            f"- Quantity: {_safe_str(record.get('quantity'))} MT",
            f"- Containers: {_safe_str(record.get('noOfContainers'))}",
            f"- Route: {_safe_str(record.get('origin'))} -> {_safe_str(record.get('destination'))}",
            f"- Freight Required: {_safe_str(record.get('freightRequired'))} | "
            f"Amount: {_safe_str(record.get('freight'))} "
            f"{_safe_str(record.get('freightCurrency'))}",
            f"- Cargo Ready Confirmed: {_safe_str(record.get('cargoReadyConfirmed'))} "
            f"({_safe_str(record.get('cargoReadyDate'))})",
        ]
    )
    relationships: list[dict[str, Any]] = []
    if record.get("salesContractId"):
        relationships.append(
            {
                "target_type": "sales_contract",
                "target_id": str(record["salesContractId"]),
                "relation": "PART_OF_SC",
            }
        )
    return ExtractedKnowledgeDocument(
        entity_type="shipment",
        entity_id=entity_id,
        module="shipment",
        company_id=record.get("companyId") or company_id,
        title=f"Shipment {ref}",
        natural_text=natural_text,
        metadata={
            "shipment_id": entity_id,
            "contract_id": record.get("salesContractId"),
            "status": record.get("status"),
            "origin": record.get("origin"),
            "destination": record.get("destination"),
        },
        relationships=relationships,
        tags=[t for t in ["shipment", str(record.get("status") or "").lower()] if t],
        source_info={"erp_endpoint": "/shipments", "module": "shipment"},
        source_updated_at=_parse_iso_dt(record.get("updatedAt") or record.get("shipmentDate")),
    )


def _extract_invoice(
    record: dict[str, Any], *, company_id: int | None
) -> ExtractedKnowledgeDocument:
    entity_id = str(record.get("id", "unknown"))
    inv_no = _safe_str(record.get("invoiceNumber") or f"INV #{entity_id}")
    natural_text = "\n".join(
        [
            f"# Export Invoice: {inv_no}",
            f"- Invoice ID: {entity_id}",
            f"- Status: {_safe_str(record.get('status'))}",
            f"- Invoice Date: {_safe_str(record.get('invoiceDate'))}",
            f"- Sales Contract ID: {_safe_str(record.get('salesContractId'))} | "
            f"Shipment ID: {_safe_str(record.get('shipmentId'))}",
            f"- Total Quantity: {_safe_str(record.get('totalQuantity'))} MT",
            f"- Total Amount: {_safe_str(record.get('currency'))} "
            f"{_safe_str(record.get('totalAmount'))}",
            f"- Port of Loading / Discharge: {_safe_str(record.get('portOfLoading'))} -> "
            f"{_safe_str(record.get('portOfDischarge'))}",
            f"- Consignee: {_safe_str(record.get('consigneeDetails'))}",
            f"- Container Numbers: {_safe_str(record.get('containerNumbers'))}",
        ]
    )
    relationships: list[dict[str, Any]] = []
    if record.get("salesContractId"):
        relationships.append(
            {
                "target_type": "sales_contract",
                "target_id": str(record["salesContractId"]),
                "relation": "BILLS_SC",
            }
        )
    if record.get("shipmentId"):
        relationships.append(
            {
                "target_type": "shipment",
                "target_id": str(record["shipmentId"]),
                "relation": "BILLS_SHIPMENT",
            }
        )
    return ExtractedKnowledgeDocument(
        entity_type="invoice",
        entity_id=entity_id,
        module="invoice",
        company_id=record.get("companyId") or company_id,
        title=f"Export Invoice {inv_no}",
        natural_text=natural_text,
        metadata={
            "invoice_id": entity_id,
            "invoice_number": inv_no,
            "contract_id": record.get("salesContractId"),
            "shipment_id": record.get("shipmentId"),
            "currency": record.get("currency"),
            "status": record.get("status"),
        },
        relationships=relationships,
        tags=[t for t in ["invoice", str(record.get("currency") or "").lower()] if t],
        source_info={"erp_endpoint": "/export-invoices", "module": "invoice"},
        source_updated_at=_parse_iso_dt(record.get("updatedAt") or record.get("invoiceDate")),
    )


def _extract_packing_list(
    record: dict[str, Any], *, company_id: int | None
) -> ExtractedKnowledgeDocument:
    entity_id = str(record.get("id", "unknown"))
    pl_no = _safe_str(record.get("packingListNumber") or f"PL #{entity_id}")
    natural_text = "\n".join(
        [
            f"# Packing List: {pl_no}",
            f"- Packing List ID: {entity_id}",
            f"- Status: {_safe_str(record.get('status'))}",
            f"- Date: {_safe_str(record.get('packingListDate'))}",
            f"- Total Packages: {_safe_str(record.get('totalPackages'))}",
            f"- Total Net / Gross Weight: {_safe_str(record.get('totalNetWeight'))} / "
            f"{_safe_str(record.get('totalGrossWeight'))}",
            f"- Goods Summary: {_safe_str(record.get('goodsItems'))}",
        ]
    )
    relationships: list[dict[str, Any]] = []
    if record.get("shipmentId"):
        relationships.append(
            {
                "target_type": "shipment",
                "target_id": str(record["shipmentId"]),
                "relation": "DOCUMENTS_SHIPMENT",
            }
        )
    return ExtractedKnowledgeDocument(
        entity_type="packing_list",
        entity_id=entity_id,
        module="packing_list",
        company_id=record.get("companyId") or company_id,
        title=f"Packing List {pl_no}",
        natural_text=natural_text,
        metadata={
            "packing_list_id": entity_id,
            "contract_id": record.get("salesContractId"),
            "shipment_id": record.get("shipmentId"),
            "status": record.get("status"),
        },
        relationships=relationships,
        tags=["packing_list"],
        source_info={"erp_endpoint": "/packing-lists", "module": "packing_list"},
        source_updated_at=_parse_iso_dt(record.get("updatedAt") or record.get("packingListDate")),
    )


def _extract_freight(
    record: dict[str, Any], *, company_id: int | None
) -> ExtractedKnowledgeDocument:
    entity_id = str(record.get("id", "unknown"))
    ref = _safe_str(
        record.get("quoteNumber") or record.get("logisticsNumber") or f"Freight #{entity_id}"
    )
    natural_text = "\n".join(
        [
            f"# Freight & Logistics: {ref}",
            f"- ID: {entity_id} | "
            f"Mode: {_safe_str(record.get('transportMode') or record.get('mode'))}",
            f"- Status: {_safe_str(record.get('status'))}",
            f"- Route: {_safe_str(record.get('origin') or record.get('pol'))} -> "
            f"{_safe_str(record.get('destination') or record.get('pod'))}",
            f"- Freight Amount: {_safe_str(record.get('currency'))} "
            f"{_safe_str(record.get('freightAmount'))}",
            f"- Transit Days: {_safe_str(record.get('transitDays'))} | "
            f"Preferred: {_safe_str(record.get('isPreferred'))}",
            f"- Remarks: {_safe_str(record.get('remarks'))}",
        ]
    )
    return ExtractedKnowledgeDocument(
        entity_type="freight",
        entity_id=entity_id,
        module="freight",
        company_id=record.get("companyId") or company_id,
        title=f"Freight {ref}",
        natural_text=natural_text,
        metadata={
            "freight_id": entity_id,
            "shipment_id": record.get("shipmentId"),
            "status": record.get("status"),
            "transport_mode": record.get("transportMode"),
        },
        relationships=[],
        tags=["freight", "logistics"],
        source_info={"erp_endpoint": "/logistics", "module": "freight"},
        source_updated_at=_parse_iso_dt(record.get("updatedAt")),
    )


def _extract_container(
    record: dict[str, Any], *, company_id: int | None
) -> ExtractedKnowledgeDocument:
    entity_id = str(record.get("containerNumber") or record.get("id") or "unknown")
    natural_text = "\n".join(
        [
            f"# Container: {entity_id}",
            f"- Container Number: {entity_id}",
            f"- Type / Size: {_safe_str(record.get('containerType'))} / "
            f"{_safe_str(record.get('containerSize'))}",
            f"- Seal Number: {_safe_str(record.get('sealNumber'))}",
            f"- Shipment ID: {_safe_str(record.get('shipmentId'))}",
            f"- Gross / Net Weight: {_safe_str(record.get('grossWeight'))} / "
            f"{_safe_str(record.get('netWeight'))}",
            f"- Dispatch Status: {_safe_str(record.get('dispatch') or record.get('status'))}",
        ]
    )
    return ExtractedKnowledgeDocument(
        entity_type="container",
        entity_id=entity_id,
        module="container",
        company_id=record.get("companyId") or company_id,
        title=f"Container {entity_id}",
        natural_text=natural_text,
        metadata={
            "container_number": entity_id,
            "shipment_id": record.get("shipmentId"),
        },
        relationships=(
            [
                {
                    "target_type": "shipment",
                    "target_id": str(record["shipmentId"]),
                    "relation": "LOADED_ON",
                }
            ]
            if record.get("shipmentId")
            else []
        ),
        tags=["container"],
        source_info={"erp_endpoint": "/shipments", "module": "container"},
        source_updated_at=_parse_iso_dt(record.get("updatedAt")),
    )


def _extract_company(
    record: dict[str, Any], *, company_id: int | None
) -> ExtractedKnowledgeDocument:
    entity_id = str(record.get("id", company_id or "unknown"))
    name = _safe_str(record.get("name") or record.get("legalName") or f"Company #{entity_id}")
    natural_text = "\n".join(
        [
            f"# Company Workspace: {name}",
            f"- Company ID: {entity_id} | Code: {_safe_str(record.get('companyCode'))}",
            f"- Legal Name: {_safe_str(record.get('legalName'))}",
            f"- Type / Industry: {_safe_str(record.get('companyType'))} / "
            f"{_safe_str(record.get('industryType'))}",
            f"- Location: {_safe_str(record.get('city'))}, {_safe_str(record.get('country'))}",
            f"- Status: {_safe_str(record.get('status'))}",
        ]
    )
    return ExtractedKnowledgeDocument(
        entity_type="company",
        entity_id=entity_id,
        module="company",
        company_id=record.get("id") or company_id,
        title=f"Company: {name}",
        natural_text=natural_text,
        metadata={"company_code": record.get("companyCode"), "status": record.get("status")},
        relationships=[],
        tags=["company"],
        source_info={"erp_endpoint": "/GetCompanies", "module": "company"},
        source_updated_at=_parse_iso_dt(record.get("updatedAt")),
    )


def _extract_port(
    record: dict[str, Any], *, company_id: int | None
) -> ExtractedKnowledgeDocument:
    entity_id = str(record.get("id", "unknown"))
    name = _safe_str(record.get("portName") or record.get("name") or f"Port #{entity_id}")
    natural_text = "\n".join(
        [
            f"# Port: {name}",
            f"- Port Code / UNLOCODE: {_safe_str(record.get('portCode'))} / "
            f"{_safe_str(record.get('unlocode'))}",
            f"- Port Type: {_safe_str(record.get('portType'))}",
            f"- City / Country: {_safe_str(record.get('cityName'))} / "
            f"{_safe_str(record.get('country'))}",
        ]
    )
    return ExtractedKnowledgeDocument(
        entity_type="port",
        entity_id=entity_id,
        module="port",
        company_id=record.get("companyId") or company_id,
        title=f"Port: {name}",
        natural_text=natural_text,
        metadata={"port_code": record.get("portCode"), "port_type": record.get("portType")},
        relationships=[],
        tags=["port"],
        source_info={"erp_endpoint": "/masters/ports", "module": "port"},
        source_updated_at=_parse_iso_dt(record.get("updatedAt")),
    )


def _extract_warehouse(
    record: dict[str, Any], *, company_id: int | None
) -> ExtractedKnowledgeDocument:
    doc = _extract_customer_or_supplier(record, entity_type="warehouse", company_id=company_id)
    doc.source_info = {"erp_endpoint": "/masters/partners", "module": "warehouse"}
    return doc


@dataclass(frozen=True, slots=True)
class ExtractorSpec:
    module: str
    erp_path: str
    default_params: dict[str, Any]
    mapper: Callable[[dict[str, Any], int | None], ExtractedKnowledgeDocument]


def _make_partner_mapper(
    entity_type: str,
) -> Callable[[dict[str, Any], int | None], ExtractedKnowledgeDocument]:
    return lambda rec, cid: _extract_customer_or_supplier(
        rec, entity_type=entity_type, company_id=cid
    )


class KnowledgeExtractorRegistry:
    """Registry converting ERP NestJS REST payloads across 13 modules into AI documents."""

    SPECS: dict[str, ExtractorSpec] = {
        "customer": ExtractorSpec(
            "customer", "/masters/partners", {"limit": 50}, _make_partner_mapper("customer")
        ),
        "supplier": ExtractorSpec(
            "supplier", "/masters/partners", {"limit": 50}, _make_partner_mapper("supplier")
        ),
        "product": ExtractorSpec(
            "product",
            "/masters/products",
            {"limit": 50},
            lambda r, c: _extract_product(r, company_id=c),
        ),
        "sales_contract": ExtractorSpec(
            "sales_contract",
            "/sales-contracts",
            {"limit": 50},
            lambda r, c: _extract_sales_contract(r, company_id=c),
        ),
        "purchase_contract": ExtractorSpec(
            "purchase_contract",
            "/purchase-contracts",
            {"limit": 50},
            lambda r, c: _extract_purchase_contract(r, company_id=c),
        ),
        "shipment": ExtractorSpec(
            "shipment",
            "/shipments",
            {"limit": 50},
            lambda r, c: _extract_shipment(r, company_id=c),
        ),
        "invoice": ExtractorSpec(
            "invoice",
            "/export-invoices",
            {"limit": 50},
            lambda r, c: _extract_invoice(r, company_id=c),
        ),
        "packing_list": ExtractorSpec(
            "packing_list",
            "/packing-lists",
            {"limit": 50},
            lambda r, c: _extract_packing_list(r, company_id=c),
        ),
        "freight": ExtractorSpec(
            "freight",
            "/logistics",
            {"limit": 50},
            lambda r, c: _extract_freight(r, company_id=c),
        ),
        "container": ExtractorSpec(
            "container",
            "/shipments",
            {"limit": 50},
            lambda r, c: _extract_container(r, company_id=c),
        ),
        "company": ExtractorSpec(
            "company",
            "/GetCompanies",
            {},
            lambda r, c: _extract_company(r, company_id=c),
        ),
        "port": ExtractorSpec(
            "port",
            "/masters/ports",
            {"limit": 50},
            lambda r, c: _extract_port(r, company_id=c),
        ),
        "warehouse": ExtractorSpec(
            "warehouse",
            "/masters/partners",
            {"limit": 50},
            lambda r, c: _extract_warehouse(r, company_id=c),
        ),
    }

    @classmethod
    def supported_modules(cls) -> list[str]:
        return sorted(cls.SPECS.keys())

    @classmethod
    def extract_record(
        cls,
        module: str,
        record: dict[str, Any],
        *,
        company_id: int | None = None,
    ) -> ExtractedKnowledgeDocument:
        spec = cls.SPECS.get(module)
        if spec is None:
            raise NotFoundError(
                f"Unsupported knowledge module '{module}'.",
                error_code="UNSUPPORTED_KNOWLEDGE_MODULE",
            )
        return spec.mapper(record, company_id)

    @classmethod
    def extract_generic_record(
        cls,
        *,
        module: str,
        entity_name: str,
        record: dict[str, Any],
        company_id: int | None = None,
    ) -> ExtractedKnowledgeDocument:
        """Transform any dynamically discovered future ERP module record into an AI Document."""
        cleaned_rec = _redact_dict(record)
        entity_id = str(
            cleaned_rec.get("id")
            or cleaned_rec.get("code")
            or cleaned_rec.get("businessReference")
            or "unknown"
        )
        title_label = _safe_str(
            cleaned_rec.get("name")
            or cleaned_rec.get("entityName")
            or cleaned_rec.get("title")
            or cleaned_rec.get("businessReference")
            or cleaned_rec.get("contractNumber")
            or cleaned_rec.get("code")
            or f"{entity_name} #{entity_id}"
        )
        lines = [f"# {entity_name}: {title_label}"]
        for key, val in cleaned_rec.items():
            if val is None or val == "" or key in {"id"}:
                continue
            if isinstance(val, (dict, list)):
                lines.append(f"- {key}: {_safe_str(val)}")
            else:
                lines.append(f"- {key}: {val}")

        tags = [module.lower(), entity_name.lower()]
        if cleaned_rec.get("status"):
            tags.append(str(cleaned_rec["status"]).lower())
        relationships: list[dict[str, Any]] = []
        for rk in (
            "companyId",
            "employeeId",
            "userId",
            "partnerId",
            "buyerId",
            "sellerId",
            "salesContractId",
            "shipmentId",
        ):
            if cleaned_rec.get(rk) is not None:
                relationships.append(
                    {
                        "target_type": rk[:-2].lower(),
                        "target_id": str(cleaned_rec[rk]),
                        "relation": "LINKED",
                    }
                )

        return ExtractedKnowledgeDocument(
            entity_type=entity_name.lower(),
            entity_id=entity_id,
            module=module.lower(),
            company_id=cleaned_rec.get("companyId") or company_id,
            title=f"{entity_name}: {title_label}",
            natural_text="\n".join(lines),
            metadata={
                **cleaned_rec,
                "owner": cleaned_rec.get("createdBy") or cleaned_rec.get("ownerId"),
                "updated_by": cleaned_rec.get("updatedBy"),
                "document_type": "erp_record",
            },
            relationships=relationships,
            tags=list(dict.fromkeys(tags)),
            source_updated_at=_parse_iso_dt(
                cleaned_rec.get("updatedAt") or cleaned_rec.get("createdAt")
            ),
        )

    @classmethod
    async def fetch_and_extract(
        cls,
        *,
        module: str,
        nestjs_client: NestJsClient,
        context: ToolExecutionContext,
        limit: int = 50,
        metadata_registry: Any = None,
    ) -> list[ExtractedKnowledgeDocument]:
        """Fetch records from NestJS internal REST API and transform into AI documents."""
        spec = cls.SPECS.get(module)
        if spec is None:
            # Future-proof dynamic discovery extraction via ErpMetadataRegistry!
            if metadata_registry is not None:
                await metadata_registry.ensure_loaded(context)
                matched = metadata_registry.match_entities_from_text(module)
                if matched:
                    ep = metadata_registry.select_list_endpoint(matched[0].name)
                    if ep is not None:
                        raw = await nestjs_client.get(
                            ep.path,
                            params={"limit": limit},
                            company_id=context.company_id,
                            user_id=context.user_id,
                            user_role=context.role_name,
                            bearer_token=context.bearer_token,
                            correlation_id=context.correlation_id,
                        )
                        rows, _, _ = NestJsApiTool.normalize_list_response(raw)
                        return [
                            cls.extract_generic_record(
                                module=module,
                                entity_name=matched[0].name,
                                record=r,
                                company_id=context.company_id,
                            )
                            for r in rows
                        ]
            raise NotFoundError(
                f"Unsupported knowledge module '{module}'.",
                error_code="UNSUPPORTED_KNOWLEDGE_MODULE",
            )

        params: dict[str, Any] = {**spec.default_params}
        if "limit" in params:
            params["limit"] = limit

        if module in {"customer", "supplier", "warehouse"}:
            role_kw = (
                ("buyer", "customer", "importer")
                if module == "customer"
                else ("supplier", "seller", "vendor")
                if module == "supplier"
                else ("warehouse", "godown", "storage")
            )
            roles_raw = await nestjs_client.get(
                "/masters/partner-roles/options",
                params={"limit": 100},
                company_id=context.company_id,
                user_id=context.user_id,
                user_role=context.role_name,
                bearer_token=context.bearer_token,
                correlation_id=context.correlation_id,
            )
            roles, _, _ = NestJsApiTool.normalize_list_response(roles_raw)
            for role in roles:
                r_name = str(role.get("name", "")).lower()
                if any(k in r_name for k in role_kw) and isinstance(role.get("id"), int):
                    params["partnerRoleId"] = role["id"]
                    break

        raw = await nestjs_client.get(
            spec.erp_path,
            params=params or None,
            company_id=context.company_id,
            user_id=context.user_id,
            user_role=context.role_name,
            bearer_token=context.bearer_token,
            correlation_id=context.correlation_id,
        )
        rows, _, _ = NestJsApiTool.normalize_list_response(raw)

        extracted: list[ExtractedKnowledgeDocument] = []
        if module == "container":
            for ship in rows:
                containers = ship.get("containers")
                if isinstance(containers, list) and containers:
                    for c_item in containers:
                        if isinstance(c_item, dict):
                            extracted.append(
                                _extract_container(
                                    {**c_item, "shipmentId": ship.get("id")},
                                    company_id=context.company_id,
                                )
                            )
                elif ship.get("containerNumber"):
                    extracted.append(_extract_container(ship, company_id=context.company_id))
            return extracted

        for row in rows:
            extracted.append(spec.mapper(row, context.company_id))
        return extracted
