"""Bounded RAM ERP operational memory keyed by conversation_id."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from copy import deepcopy
from datetime import UTC, datetime
from typing import Any

from app.agent.models import AgentTurnMemory


class ConversationAgentMemoryStore:
    """Stores last tool, results, filters, and active ERP entities per conversation."""

    def __init__(self, *, max_conversations: int = 1000) -> None:
        self._max_conversations = max(10, max_conversations)
        self._store: OrderedDict[str, AgentTurnMemory] = OrderedDict()
        self._lock = asyncio.Lock()

    async def get(self, conversation_id: str) -> AgentTurnMemory:
        async with self._lock:
            existing = self._store.get(conversation_id)
            if existing is None:
                return AgentTurnMemory(conversation_id=conversation_id)
            self._store.move_to_end(conversation_id)
            return deepcopy(existing)

    async def save(self, memory: AgentTurnMemory) -> None:
        memory.updated_at = datetime.now(UTC)
        async with self._lock:
            if memory.conversation_id not in self._store and (
                len(self._store) >= self._max_conversations
            ):
                self._store.popitem(last=False)
            self._store[memory.conversation_id] = deepcopy(memory)
            self._store.move_to_end(memory.conversation_id)

    async def update_from_records(
        self,
        conversation_id: str,
        *,
        tool_name: str,
        module: str,
        records: list[dict[str, Any]],
        total: int | None = None,
        filters: dict[str, Any] | None = None,
        company_id: int | None = None,
        selected_record: dict[str, Any] | None = None,
        query: str | None = None,
    ) -> AgentTurnMemory:
        current = await self.get(conversation_id)
        current.last_tool = tool_name
        current.last_module = module
        current.last_results = list(records)
        resolved_total = total if total is not None else len(records)
        current.last_total = resolved_total
        if filters is not None:
            current.last_filters = dict(filters)
        if company_id is not None:
            current.last_company_id = company_id

        current.last_searches.append(
            {
                "query": query or tool_name,
                "module": module,
                "tool": tool_name,
                "filters": dict(filters or {}),
                "count": resolved_total,
                "at": datetime.now(UTC).isoformat(),
            }
        )
        if len(current.last_searches) > 10:
            current.last_searches = current.last_searches[-10:]

        focus = selected_record or (records[0] if len(records) == 1 else None)
        if focus is not None:
            current.selected_record = focus
            _populate_entity_pointers(current, module=module, record=focus)
        else:
            for item in records[:10]:
                if isinstance(item, dict):
                    _capture_reference(current, item)

        await self.save(current)
        return current

    async def update_preferences(
        self,
        conversation_id: str,
        preferences: dict[str, Any],
    ) -> AgentTurnMemory:
        current = await self.get(conversation_id)
        current.user_preferences.update(preferences)
        await self.save(current)
        return current

    async def clear(self) -> None:
        async with self._lock:
            self._store.clear()


def _extract_name(obj: Any) -> str | None:
    if isinstance(obj, dict):
        for k in ("entityName", "name", "companyName", "legalName", "title"):
            if obj.get(k):
                return str(obj[k])
    elif obj:
        return str(obj)
    return None


def _capture_reference(memory: AgentTurnMemory, record: dict[str, Any]) -> str | None:
    bt = record.get("businessTransaction")
    ref = (
        record.get("businessReference")
        or (bt.get("businessReference") if isinstance(bt, dict) else None)
        or record.get("shipmentNo")
        or record.get("contractNumber")
        or record.get("invoiceNumber")
        or record.get("packingListNo")
    )
    if ref:
        ref_str = str(ref)
        if ref_str not in memory.last_references:
            memory.last_references.append(ref_str)
            if len(memory.last_references) > 20:
                memory.last_references = memory.last_references[-20:]
        return ref_str
    return None


def _populate_entity_pointers(
    memory: AgentTurnMemory,
    *,
    module: str,
    record: dict[str, Any],
) -> None:
    ref = _capture_reference(memory, record)
    if ref:
        memory.last_ref = ref

    dest = (
        record.get("destination")
        or record.get("portOfDischarge")
        or record.get("destinationCountry")
    )
    if dest:
        memory.last_destination = str(dest)

    country = (
        record.get("country")
        or record.get("destinationCountry")
        or record.get("originCountry")
    )
    if country:
        memory.last_country = str(country)

    customer = (
        _extract_name(record.get("buyer"))
        or _extract_name(record.get("customer"))
        or _extract_name(record.get("buyerName"))
        or _extract_name(record.get("customerName"))
    )
    if customer:
        memory.last_customer = customer
    if isinstance(record.get("buyerId"), int):
        memory.last_customer_id = record["buyerId"]

    supplier = _extract_name(record.get("seller")) or _extract_name(record.get("supplierName"))
    if supplier:
        memory.last_supplier = supplier

    if module == "shipments":
        memory.last_shipment = record
        if isinstance(record.get("salesContract"), dict):
            memory.last_contract = record["salesContract"]
    elif module in {"sales_contracts", "purchase_contracts"}:
        prev_id = memory.last_contract.get("id") if isinstance(memory.last_contract, dict) else None
        memory.last_contract = record
        if prev_id != record.get("id"):
            if (
                isinstance(memory.last_shipment, dict)
                and memory.last_shipment.get("salesContractId") != record.get("id")
            ):
                memory.last_shipment = None
            memory.last_invoice = None
            memory.last_packing_list = None
    elif module == "invoices":
        memory.last_invoice = record
    elif module == "packing_lists":
        memory.last_packing_list = record
    elif module == "products":
        memory.last_product = record
    elif module == "customers":
        memory.last_customer = _extract_name(record) or memory.last_customer
        if isinstance(record.get("id"), int):
            memory.last_customer_id = record["id"]
    elif "warehouse" in module.lower():
        memory.last_warehouse = record
