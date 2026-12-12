"""Comprehensive tests for Phase 9A — ERP First Agent (Zero Hallucination & All Scenarios)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from app.config.settings import Settings
from app.llm.base import BaseLLMProvider
from app.llm.models import LLMGenerationResponse, LLMRequest, LLMStreamChunk
from app.llm.router import LLMRouter
from app.main import create_app
from app.models.schemas.chat import TokenUsage
from app.models.schemas.common import DependencyCheckResult
from httpx import ASGITransport, AsyncClient

TEST_HEADERS = {"X-API-Key": "test-api-key-123"}


class _RecordingGroundedLLM(BaseLLMProvider):
    """Mock LLM verifying prompts ONLY format live ERP payloads and count calls strictly."""

    name = "gemini"
    display_name = "Google Gemini (Mock)"
    default_model = "gemini-2.5-flash"
    supported_models = ("gemini-2.5-flash",)

    def __init__(self) -> None:
        self.prompts_seen: list[str] = []

    @property
    def is_configured(self) -> bool:
        return True

    def supports_tools(self) -> bool:
        return True

    def supports_vision(self) -> bool:
        return True

    def supports_json(self) -> bool:
        return True

    def supports_reasoning(self) -> bool:
        return True

    async def generate(self, request: LLMRequest) -> LLMGenerationResponse:
        user_prompt = request.messages[-1].content
        self.prompts_seen.append(user_prompt)

        # Strictly extract live JSON from LIVE_ERP_DATA block without inventing anything
        if "LIVE_ERP_DATA" in user_prompt:
            marker = user_prompt.split("LIVE_ERP_DATA", 1)[1]
            json_part = marker.split(":\n", 1)[1].strip()
            parsed = json.loads(json_part)
            recs = parsed.get("records") or []
            refs = [
                str(
                    r.get("businessReference")
                    or r.get("contractNumber")
                    or r.get("invoiceNumber")
                    or r.get("name")
                    or r.get("entityName")
                    or r.get("quoteNumber")
                    or r.get("packingListNumber")
                    or r.get("shipmentNo")
                    or r.get("id")
                )
                for r in recs
            ]
            summary_lines = [f"LIVE_FORMATTED ({parsed.get('module')}): {', '.join(refs)}"]
            if recs:
                summary_lines.append(json.dumps(recs[0], default=str))
            text = "\n".join(summary_lines)
        else:
            text = f"GENERAL_CHAT: {user_prompt}"

        return LLMGenerationResponse(
            text=text,
            provider=self.name,
            model=self.default_model,
            usage=TokenUsage(prompt_tokens=30, response_tokens=20, total_tokens=50),
            latency_ms=5.0,
        )

    async def stream(self, request: LLMRequest) -> AsyncIterator[LLMStreamChunk]:
        res = await self.generate(request)
        yield LLMStreamChunk(
            text=res.text,
            provider=self.name,
            model=self.default_model,
            usage=res.usage,
        )

    async def count_tokens(self, request: LLMRequest) -> int:
        return len(request.messages[-1].content)

    async def health(self) -> DependencyCheckResult:
        return DependencyCheckResult(status="up", latency_ms=2.0, detail="Mock OK")


def _build_live_erp_dataset() -> dict[str, Any]:
    today = datetime.now(UTC).date().isoformat()
    yesterday = (datetime.now(UTC).date() - timedelta(days=1)).isoformat()

    shipments = []
    for i in range(1, 11):
        ref_num = f"REF-0000{20 + i}"
        ship_id = 20 + i
        dest = "Dubai" if i in {1, 2, 5} else ("Singapore" if i in {3, 4} else "Mundra")
        created = f"{today}T09:00:00Z" if i in {1, 5} else f"{yesterday}T10:00:00Z"
        status = "Delayed" if i == 5 else "Pending"
        shipments.append(
            {
                "id": ship_id,
                "businessReference": ref_num,
                "shipmentNo": f"SHIP-000{20 + i}",
                "status": status,
                "buyerId": 101 if i == 5 else 102,
                "buyer": {
                    "id": 101 if i == 5 else 102,
                    "entityName": "Atlas Foods LLC" if i == 5 else "Gulf Traders",
                },
                "destination": dest,
                "origin": "Vancouver",
                "quantity": 100.0,
                "createdAt": created,
                "containers": [{"containerNumber": f"MSCU100000{i}", "containerSize": "40HC"}],
            }
        )

    completed_shipment = {
        "id": 99,
        "businessReference": "REF-000099",
        "shipmentNo": "SHIP-00099",
        "status": "Completed",
        "buyerId": 103,
        "buyer": {"id": 103, "entityName": "ABC Ltd"},
        "destination": "Jebel Ali",
        "quantity": 250.0,
        "createdAt": f"{yesterday}T12:00:00Z",
    }

    customers = [
        {"id": 101, "entityName": "Atlas Foods LLC", "country": "UAE"},
        {"id": 103, "entityName": "ABC Ltd", "country": "UAE"},
    ]

    sales_contracts = [
        {
            "id": 52,
            "businessReference": "SC-00052",
            "contractNumber": "SC-00052",
            "status": "Active",
            "buyerId": 103,
            "buyer": {"id": 103, "entityName": "ABC Ltd"},
            "totalQuantity": 500,
        },
        {
            "id": 53,
            "businessReference": "SC-00053",
            "contractNumber": "SC-00053",
            "status": "Active",
            "buyerId": 101,
            "buyer": {"id": 101, "entityName": "Atlas Foods LLC"},
            "totalQuantity": 300,
        },
    ]

    invoices = [
        {
            "id": 45,
            "businessReference": "INV-00045",
            "invoiceNumber": "INV-00045",
            "status": "Pending",
            "totalAmount": 65000,
            "currency": "USD",
            "buyer": {"entityName": "Atlas Foods LLC"},
        }
    ]

    products = [
        {"id": 7, "name": "Canadian Hard Red Wheat", "hsCode": "100199", "country": "Canada"}
    ]

    freight_quotes = [
        {
            "id": 301,
            "shipmentId": 25,
            "businessReference": "REF-000025",
            "quoteNumber": "FQ-2026-01",
            "origin": "Vancouver",
            "destination": "Dubai",
            "freightAmount": 1850,
            "currency": "USD",
        }
    ]

    packing_lists = [{"id": 12, "packingListNumber": "PL-00012", "shipmentId": 25}]
    enquiries = [{"id": 88, "enquiryNumber": "ENQ-00088", "product": "Wheat", "status": "Open"}]

    return {
        "shipments": shipments,
        "completed_shipment": completed_shipment,
        "all_shipments": [*shipments, completed_shipment],
        "customers": customers,
        "sales_contracts": sales_contracts,
        "invoices": invoices,
        "products": products,
        "freight_quotes": freight_quotes,
        "packing_lists": packing_lists,
        "enquiries": enquiries,
    }


def _attach_live_erp_backend(app: Any) -> tuple[_RecordingGroundedLLM, list[tuple[str, Any]]]:
    dataset = _build_live_erp_dataset()
    erp_calls: list[tuple[str, Any]] = []
    mock_llm = _RecordingGroundedLLM()

    settings = app.state.container.settings
    router = LLMRouter(settings=settings, providers=[mock_llm])
    app.state.container.llm_router = router
    app.state.container.chat_service._router = router
    app.state.container.erp_agent._router = router

    async def _fake_nestjs_get(path: str, *, params: dict[str, Any] | None = None, **_: Any) -> Any:
        erp_calls.append((path, params or {}))
        p = params or {}

        if path == "/masters/partner-roles/options":
            return {"data": [{"id": 2, "name": "Customer / Buyer"}]}

        if path == "/masters/partners":
            q = str(p.get("search") or "").lower()
            items = [c for c in dataset["customers"] if not q or q in c["entityName"].lower()]
            return {"data": items, "total": len(items)}

        if path.startswith("/masters/partners/"):
            pid = int(path.rsplit("/", 1)[-1])
            for c in dataset["customers"]:
                if c["id"] == pid:
                    return {"data": c}
            return {"data": {}}

        if path == "/shipments":
            items = list(dataset["all_shipments"])
            if p.get("businessReference"):
                br = str(p["businessReference"]).upper()
                items = [s for s in items if s["businessReference"].upper() == br]
            if p.get("status"):
                st = str(p["status"]).lower()
                if st == "pending":
                    items = [s for s in dataset["shipments"]]
                else:
                    items = [s for s in items if s["status"].lower() == st]
            if p.get("search"):
                q = str(p["search"]).lower()
                items = [
                    s
                    for s in items
                    if q in s["destination"].lower()
                    or q in s["shipmentNo"].lower()
                    or q in s["businessReference"].lower()
                ]
            return {"data": items, "total": len(items)}

        if path.startswith("/shipments/"):
            sid = int(path.rsplit("/", 1)[-1])
            for s in dataset["all_shipments"]:
                if s["id"] == sid:
                    return {"data": s}
            return {"data": {}}

        if path == "/sales-contracts":
            items = list(dataset["sales_contracts"])
            if p.get("status"):
                st = str(p["status"]).lower()
                items = [c for c in items if c["status"].lower() == st]
            if p.get("buyerId") or p.get("partnerId"):
                bid = int(p.get("buyerId") or p.get("partnerId"))
                items = [
                    c
                    for c in items
                    if c.get("buyerId") == bid
                    or c.get("sellerId") == bid
                    or c.get("brokerId") == bid
                ]
            if p.get("search"):
                q = str(p["search"]).lower()
                items = [c for c in items if q in c["contractNumber"].lower()]
            if p.get("businessReference"):
                br = str(p["businessReference"]).upper()
                items = [c for c in items if c["businessReference"].upper() == br]
            return {"data": items, "total": len(items)}

        if path.startswith("/sales-contracts/"):
            cid = int(path.rsplit("/", 1)[-1])
            for c in dataset["sales_contracts"]:
                if c["id"] == cid:
                    return {"data": c}
            return {"data": {}}

        if path == "/export-invoices":
            items = list(dataset["invoices"])
            if p.get("status"):
                items = [inv for inv in items if inv["status"].lower() == str(p["status"]).lower()]
            if p.get("search"):
                q = str(p["search"]).lower()
                items = [inv for inv in items if q in inv["invoiceNumber"].lower()]
            return {"data": items, "total": len(items)}

        if path.startswith("/export-invoices/"):
            iid = int(path.rsplit("/", 1)[-1])
            for inv in dataset["invoices"]:
                if inv["id"] == iid:
                    return {"data": inv}
            return {"data": {}}

        if path == "/masters/products":
            q = str(p.get("search") or "").lower()
            items = [pr for pr in dataset["products"] if not q or q in pr["name"].lower()]
            return {"data": items, "total": len(items)}

        if path == "/logistics/quotes":
            items = list(dataset["freight_quotes"])
            if p.get("businessReference"):
                br = str(p["businessReference"]).upper()
                items = [fq for fq in items if fq["businessReference"].upper() == br]
            return {"data": items, "total": len(items)}

        if path == "/packing-lists":
            return {"data": dataset["packing_lists"], "total": len(dataset["packing_lists"])}

        if path == "/enquiries":
            return {"data": dataset["enquiries"], "total": len(dataset["enquiries"])}

        if path == "/reports/sales/summary":
            return {"data": {"totalContracts": 2, "totalShipments": 11}}

        if path == "/reports/sales/orders":
            return {"data": dataset["sales_contracts"], "total": len(dataset["sales_contracts"])}

        return {"data": [], "total": 0}

    app.state.container.nestjs_client.get = _fake_nestjs_get
    return mock_llm, erp_calls


@pytest.mark.asyncio
async def test_erp_agent_shipment_memory_and_followup_scenarios(test_settings: Settings) -> None:
    app = create_app(test_settings)
    async with app.router.lifespan_context(app):
        mock_llm, erp_calls = _attach_live_erp_backend(app)
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            # 1. Show pending shipments -> fetches 10 live shipments
            r1 = await client.post(
                "/api/v1/chat",
                headers=TEST_HEADERS,
                json={"message": "Show pending shipments"},
            )
            assert r1.status_code == 200
            d1 = r1.json()
            conv_id = d1["conversation_id"]
            assert "search_shipments" in d1["erp_tools_used"]
            assert d1["erp_records_count"] == 10
            assert "REF-000025" in d1["response"]

            # 2. Give me only REF numbers -> uses memory, zero LLM calls!
            llm_calls_before = len(mock_llm.prompts_seen)
            r2 = await client.post(
                "/api/v1/chat",
                headers=TEST_HEADERS,
                json={"message": "Give me only REF numbers", "conversation_id": conv_id},
            )
            assert r2.status_code == 200
            assert len(mock_llm.prompts_seen) == llm_calls_before
            lines = [ln.strip() for ln in r2.json()["response"].splitlines() if ln.strip()]
            assert len(lines) == 10
            assert "REF-000021" in lines and "REF-000025" in lines

            # 3. Show only Dubai shipments -> filters stored shipment list!
            erp_calls_before = len(erp_calls)
            r3 = await client.post(
                "/api/v1/chat",
                headers=TEST_HEADERS,
                json={"message": "Show only Dubai shipments", "conversation_id": conv_id},
            )
            assert r3.status_code == 200
            assert len(erp_calls) == erp_calls_before  # Reused stored shipment list
            assert r3.json()["erp_records_count"] == 3

            # 4. Open first shipment -> resolves ordinal index 0 -> calls get_shipment()
            r4 = await client.post(
                "/api/v1/chat",
                headers=TEST_HEADERS,
                json={"message": "Open first shipment", "conversation_id": conv_id},
            )
            assert r4.status_code == 200
            assert "get_shipment" in r4.json()["erp_tools_used"]
            assert "REF-000021" in r4.json()["response"]

            # 5. What's the destination? & Who is the customer? -> reads active shipment
            r5 = await client.post(
                "/api/v1/chat",
                headers=TEST_HEADERS,
                json={"message": "What's the destination?", "conversation_id": conv_id},
            )
            assert "Dubai" in r5.json()["response"]

            r6 = await client.post(
                "/api/v1/chat",
                headers=TEST_HEADERS,
                json={"message": "Who is the customer?", "conversation_id": conv_id},
            )
            assert "Gulf Traders" in r6.json()["response"]

            # 6. Open REF-000025 -> checks REF -> Atlas Foods LLC customer
            r7 = await client.post(
                "/api/v1/chat",
                headers=TEST_HEADERS,
                json={"message": "Open REF-000025", "conversation_id": conv_id},
            )
            assert r7.status_code == 200
            assert "get_shipment" in r7.json()["erp_tools_used"]
            assert "Atlas Foods LLC" in r7.json()["response"]

            r8 = await client.post(
                "/api/v1/chat",
                headers=TEST_HEADERS,
                json={"message": "Who is the customer?", "conversation_id": conv_id},
            )
            assert "Atlas Foods LLC" in r8.json()["response"]

            # 7. What is the total quantity? & How many pending shipments do we have?
            r_cnt = await client.post(
                "/api/v1/chat",
                headers=TEST_HEADERS,
                json={"message": "How many pending shipments do we have?"},
            )
            assert "10" in r_cnt.json()["response"]

            r_qty = await client.post(
                "/api/v1/chat",
                headers=TEST_HEADERS,
                json={"message": "What is the total quantity?", "conversation_id": conv_id},
            )
            assert "100 MT" in r_qty.json()["response"]


@pytest.mark.asyncio
async def test_erp_agent_remaining_scenarios_and_no_hallucination(
    test_settings: Settings,
) -> None:
    app = create_app(test_settings)
    async with app.router.lifespan_context(app):
        mock_llm, _ = _attach_live_erp_backend(app)
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            # Bare reference detection without explanatory text
            for ref, expected_tool in [
                ("REF-000025", "get_shipment"),
                ("SC-00052", "get_sales_contract"),
                ("INV-00045", "get_invoice"),
                ("SHIP-00021", "get_shipment"),
            ]:
                resp = await client.post(
                    "/api/v1/chat", headers=TEST_HEADERS, json={"message": ref}
                )
                assert resp.status_code == 200
                assert expected_tool in resp.json()["erp_tools_used"]

            # Show active sales contracts & Open SC-00052
            r_sc = await client.post(
                "/api/v1/chat",
                headers=TEST_HEADERS,
                json={"message": "Show active sales contracts"},
            )
            assert "SC-00052" in r_sc.json()["response"]
            assert "SC-00053" in r_sc.json()["response"]

            # Show contracts for ABC Ltd
            r_abc = await client.post(
                "/api/v1/chat",
                headers=TEST_HEADERS,
                json={"message": "Show contracts for ABC Ltd"},
            )
            assert "search_customer" in r_abc.json()["erp_tools_used"]
            assert "search_sales_contract" in r_abc.json()["erp_tools_used"]
            assert "SC-00052" in r_abc.json()["response"]
            assert "SC-00053" not in r_abc.json()["response"]

            # Show pending invoices & Open INV-00045
            r_inv = await client.post(
                "/api/v1/chat", headers=TEST_HEADERS, json={"message": "Show pending invoices"}
            )
            assert "INV-00045" in r_inv.json()["response"]

            r_inv_open = await client.post(
                "/api/v1/chat", headers=TEST_HEADERS, json={"message": "Open INV-00045"}
            )
            assert "get_invoice" in r_inv_open.json()["erp_tools_used"]
            assert "65000" in r_inv_open.json()["response"]

            # Show Wheat products
            r_prod = await client.post(
                "/api/v1/chat", headers=TEST_HEADERS, json={"message": "Show Wheat products"}
            )
            assert "Canadian Hard Red Wheat" in r_prod.json()["response"]

            # Show shipments to Dubai / created today / only completed / delayed
            r_dubai = await client.post(
                "/api/v1/chat", headers=TEST_HEADERS, json={"message": "Show shipments to Dubai"}
            )
            assert r_dubai.json()["erp_records_count"] == 3

            r_today = await client.post(
                "/api/v1/chat",
                headers=TEST_HEADERS,
                json={"message": "Show shipments created today"},
            )
            assert r_today.json()["erp_records_count"] == 2

            r_comp = await client.post(
                "/api/v1/chat",
                headers=TEST_HEADERS,
                json={"message": "Show only completed shipments"},
            )
            assert "REF-000099" in r_comp.json()["response"]

            r_del = await client.post(
                "/api/v1/chat",
                headers=TEST_HEADERS,
                json={"message": "Which shipment is delayed?"},
            )
            assert "REF-000025" in r_del.json()["response"]

            # Show freight for shipment REF-000025
            r_fr = await client.post(
                "/api/v1/chat",
                headers=TEST_HEADERS,
                json={"message": "Show freight for shipment REF-000025"},
            )
            assert "FQ-2026-01" in r_fr.json()["response"]
            assert "1850" in r_fr.json()["response"]

            # Containers, Packing List, Enquiry, Dashboard Summary, Sales Report
            for query, expect in [
                ("Show containers", "MSCU1000001"),
                ("Show packing list", "PL-00012"),
                ("Show enquiry", "ENQ-00088"),
                ("Sales report", "SC-00052"),
            ]:
                rx = await client.post(
                    "/api/v1/chat", headers=TEST_HEADERS, json={"message": query}
                )
                assert rx.status_code == 200
                assert expect in rx.json()["response"]

            r_dash = await client.post(
                "/api/v1/chat",
                headers={**TEST_HEADERS, "X-User-Role": "manager"},
                json={"message": "Dashboard summary"},
            )
            assert r_dash.status_code == 200
            assert "totalShipments" in r_dash.json()["response"]

            # Zero Hallucination check: non-existent REF must NOT call LLM and must say not found
            prompts_before = len(mock_llm.prompts_seen)
            r_missing = await client.post(
                "/api/v1/chat", headers=TEST_HEADERS, json={"message": "Open REF-999999"}
            )
            assert r_missing.status_code == 200
            assert len(mock_llm.prompts_seen) == prompts_before
            assert r_missing.json()["erp_records_count"] == 0
            assert "no matching" in r_missing.json()["response"].lower()

            # SSE Stream check with ERP Agent
            r_sse = await client.post(
                "/api/v1/chat/stream",
                headers=TEST_HEADERS,
                json={"message": "Show pending shipments"},
            )
            assert r_sse.status_code == 200
            assert "REF-000025" in r_sse.text

            # Non-ERP general chat still routes normally to LLMRouter
            r_gen = await client.post(
                "/api/v1/chat",
                headers=TEST_HEADERS,
                json={"message": "Explain Incoterms CIF briefly"},
            )
            assert r_gen.json()["erp_tools_used"] == []
            assert "GENERAL_CHAT" in r_gen.json()["response"]


@pytest.mark.asyncio
async def test_auth_header_forwarding_and_five_step_live_chain(
    test_settings: Settings,
) -> None:
    """Verify Authorization Bearer + X-Company-ID forwarding & exact 5-step follow-up chain."""
    import httpx

    app = create_app(test_settings)
    recorded_nestjs_headers: list[dict[str, str]] = []
    recorded_paths: list[str] = []

    async def _nestjs_transport(request: httpx.Request) -> httpx.Response:
        recorded_nestjs_headers.append(dict(request.headers))
        recorded_paths.append(request.url.path)

        # Reject unauthenticated requests identically to NestJS JwtAuthGuard
        if request.headers.get("authorization") != "Bearer eyJ.valid.jwt":
            return httpx.Response(401, json={"message": "Unauthorized", "statusCode": 401})
        if request.headers.get("x-company-id") != "7":
            return httpx.Response(403, json={"message": "Invalid workspace"})

        if request.url.path == "/api/shipments":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": 21,
                            "businessReference": "REF-000025",
                            "status": "Pending",
                            "destination": "Dubai",
                            "buyer": {"id": 101, "entityName": "Atlas Foods LLC"},
                            "quantity": 120,
                        },
                        {
                            "id": 22,
                            "businessReference": "REF-000026",
                            "status": "Pending",
                            "destination": "Mundra",
                            "buyer": {"id": 102, "entityName": "Gulf Traders"},
                            "quantity": 80,
                        },
                    ],
                    "total": 2,
                },
            )
        if request.url.path == "/api/shipments/21":
            return httpx.Response(
                200,
                json={
                    "data": {
                        "id": 21,
                        "businessReference": "REF-000025",
                        "status": "Pending",
                        "destination": "Dubai",
                        "buyer": {"id": 101, "entityName": "Atlas Foods LLC"},
                        "quantity": 120,
                    }
                },
            )
        if request.url.path == "/api/export-invoices":
            assert request.url.params.get("shipmentId") == "21"
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": 501,
                            "invoiceNumber": "INV-00088",
                            "shipmentId": 21,
                            "totalAmount": 62400,
                            "currency": "USD",
                        }
                    ],
                    "total": 1,
                },
            )
        return httpx.Response(404, json={"message": "Not Found"})

    async with app.router.lifespan_context(app):
        mock_llm = _RecordingGroundedLLM()
        router = LLMRouter(settings=test_settings, providers=[mock_llm])
        app.state.container.llm_router = router
        app.state.container.chat_service._router = router
        app.state.container.erp_agent._router = router
        app.state.container.nestjs_client._client = httpx.AsyncClient(
            base_url="http://127.0.0.1:5000/api",
            transport=httpx.MockTransport(_nestjs_transport),
        )

        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            # Missing Authorization returns helpful 401 guidance
            no_auth = await client.post(
                "/api/v1/chat",
                headers=TEST_HEADERS,
                json={"message": "Show pending shipments"},
            )
            assert no_auth.status_code == 200
            assert "HTTP 401" in no_auth.json()["response"]

            auth_headers = {
                **TEST_HEADERS,
                "Authorization": "bearer eyJ.valid.jwt",  # tests lowercase normalization
                "X-Company-ID": "7",
                "X-User-ID": "42",
                "X-User-Role": "admin",
            }
            # Step 1: Show pending shipments
            s1 = await client.post(
                "/api/v1/chat",
                headers=auth_headers,
                json={"message": "Show pending shipments"},
            )
            assert s1.status_code == 200
            cid = s1.json()["conversation_id"]
            assert "REF-000025" in s1.json()["response"]

            # Verify all outbound headers reached NestJS cleanly
            hdrs = recorded_nestjs_headers[-1]
            assert hdrs["authorization"] == "Bearer eyJ.valid.jwt"
            assert hdrs["x-company-id"] == "7"
            assert hdrs["x-user-id"] == "42"
            assert hdrs["x-user-role"] == "admin"
            assert hdrs["x-internal-service-id"] == "agricom-ai-service"
            assert "x-internal-signature" in hdrs
            assert "x-internal-timestamp" in hdrs
            assert "x-correlation-id" in hdrs

            # Step 2: Only REF numbers
            s2 = await client.post(
                "/api/v1/chat",
                headers=auth_headers,
                json={"message": "Only REF numbers", "conversation_id": cid},
            )
            assert "REF-000025" in s2.json()["response"]
            assert "REF-000026" in s2.json()["response"]

            # Step 3: Open first one
            s3 = await client.post(
                "/api/v1/chat",
                headers=auth_headers,
                json={"message": "Open first one", "conversation_id": cid},
            )
            assert "get_shipment" in s3.json()["erp_tools_used"]
            assert "REF-000025" in s3.json()["response"]

            # Step 4: Customer?
            s4 = await client.post(
                "/api/v1/chat",
                headers=auth_headers,
                json={"message": "Customer?", "conversation_id": cid},
            )
            assert "Atlas Foods LLC" in s4.json()["response"]

            # Step 5: Invoice? -> automatically scopes to shipmentId=21
            s5 = await client.post(
                "/api/v1/chat",
                headers=auth_headers,
                json={"message": "Invoice?", "conversation_id": cid},
            )
            assert "INV-00088" in s5.json()["response"]
            assert "/api/export-invoices" in recorded_paths


@pytest.mark.asyncio
async def test_success_criteria_chain_with_linked_sales_contract(
    test_settings: Settings,
) -> None:
    """Verify exact Success Criteria 5-turn flow including linked Show sales contract."""
    app = create_app(test_settings)
    async with app.router.lifespan_context(app):
        mock_llm, _ = _attach_live_erp_backend(app)
        # Attach salesContractId onto shipment #21 so linked Show sales contract works
        orig_get = app.state.container.nestjs_client.get

        async def _linked_get(path: str, *, params: dict[str, Any] | None = None, **kw: Any) -> Any:
            res = await orig_get(path, params=params, **kw)
            if (
                path == "/shipments/21"
                and isinstance(res, dict)
                and isinstance(res.get("data"), dict)
            ):
                res["data"]["salesContractId"] = 52
            return res

        app.state.container.nestjs_client.get = _linked_get
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            r1 = await client.post(
                "/api/v1/chat", headers=TEST_HEADERS, json={"message": "Show pending shipments"}
            )
            cid = r1.json()["conversation_id"]
            assert "REF-000021" in r1.json()["response"]

            r2 = await client.post(
                "/api/v1/chat",
                headers=TEST_HEADERS,
                json={"message": "Give me REF numbers", "conversation_id": cid},
            )
            assert "REF-000021" in r2.json()["response"]

            r3 = await client.post(
                "/api/v1/chat",
                headers=TEST_HEADERS,
                json={"message": "Open first shipment", "conversation_id": cid},
            )
            assert "get_shipment" in r3.json()["erp_tools_used"]

            r4 = await client.post(
                "/api/v1/chat",
                headers=TEST_HEADERS,
                json={"message": "Who is the customer?", "conversation_id": cid},
            )
            assert "Gulf Traders" in r4.json()["response"]

            r5 = await client.post(
                "/api/v1/chat",
                headers=TEST_HEADERS,
                json={"message": "Show sales contract", "conversation_id": cid},
            )
            assert r5.status_code == 200
            assert "get_sales_contract" in r5.json()["erp_tools_used"]
            assert "SC-00052" in r5.json()["response"]
            _ = mock_llm

