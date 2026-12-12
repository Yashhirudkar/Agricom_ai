"""Live ERP Analytics & Chart Engine computed strictly from NestJS/PostgreSQL APIs."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Literal

from app.services.nestjs_client import NestJsClient
from app.tools.erp._shared import NestJsApiTool
from app.tools.permissions import ToolExecutionContext


@dataclass(slots=True)
class AnalyticsResult:
    """Computed live ERP analytics, KPIs, markdown summary, and optional Chart JSON."""

    markdown: str
    tools_executed: list[str]
    records_returned: int
    raw_records: list[dict[str, Any]]


def _chart_block(
    *,
    chart_type: Literal["pie", "bar", "line"],
    title: str,
    labels: list[str],
    values: list[float | int],
    unit: str = "",
    summary: str = "",
) -> str:
    total_sum = sum(float(v) for v in values)
    percentages = [
        round((float(v) / total_sum * 100.0), 2) if total_sum > 0 else 0.0 for v in values
    ]
    totals_val: float | int = (
        int(total_sum)
        if values and all(isinstance(v, int) for v in values)
        else round(total_sum, 2)
    )
    sum_text = (
        summary
        or f"{title} across {len(labels)} categories (Total: {_fmt_num(totals_val)})"
    )
    payload: dict[str, Any] = {
        "type": chart_type,
        "title": title,
        "labels": labels,
        "values": values,
        "datasets": [{"label": title, "data": values}],
        "percentages": percentages,
        "totals": totals_val,
        "summary": sum_text,
    }
    if unit:
        payload["unit"] = unit
    return f"```json\n{json.dumps(payload, indent=2)}\n```"


def _fmt_num(value: float | int) -> str:
    if isinstance(value, float) and not value.is_integer():
        return f"{value:,.2f}"
    return f"{int(value):,}"


class ERPAnalyticsEngine:
    """Computes live analytics, percentages, rankings, and charts from NestJS ERP endpoints."""

    def __init__(self, nestjs_client: NestJsClient) -> None:
        self._nestjs = nestjs_client

    async def _get(
        self,
        path: str,
        context: ToolExecutionContext,
        executed: list[str],
        params: dict[str, Any] | None = None,
    ) -> Any:
        executed.append(f"GET {path}")
        return await self._nestjs.get(
            path,
            params=params,
            request_id=context.correlation_id,
            correlation_id=context.correlation_id,
            company_id=context.company_id,
            user_id=context.user_id,
            user_role=context.role_name,
            bearer_token=context.bearer_token,
            ai_tool=f"analytics:{path}",
        )

    async def _fetch_all(
        self,
        path: str,
        context: ToolExecutionContext,
        executed: list[str],
        params: dict[str, Any] | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        items, total, pages = await NestJsApiTool.fetch_all_pages(
            self._nestjs,
            path,
            context,
            params=params,
            page_size=100,
            ai_tool=f"analytics:{path}",
        )
        executed.append(f"GET {path}" if pages <= 1 else f"GET {path} (pages={pages})")
        return items, total

    async def run(
        self,
        *,
        metric: str,
        chart_type: Literal["pie", "bar", "line"] | None,
        context: ToolExecutionContext,
        product_name: str | None = None,
        destination: str | None = None,
    ) -> AnalyticsResult:
        executed: list[str] = []

        if metric == "product_top_customers":
            return await self._product_top_customers(
                product_name, chart_type or "bar", context, executed
            )
        if metric == "yearly_trend":
            return await self._yearly_trend(
                product_name, chart_type or "line", context, executed
            )
        if metric == "predict_next_quarter":
            return await self._predict_next_quarter(
                product_name, chart_type or "line", context, executed
            )
        if metric == "export_decline_diagnostic":
            return await self._export_decline_diagnostic(
                destination, chart_type or "bar", context, executed
            )
        if metric == "sales_team":
            return await self._sales_team(chart_type or "pie", context, executed)
        if metric == "enquiry_conversion":
            return await self._enquiry_conversion(chart_type, context, executed)
        if metric == "shipment_status":
            return await self._shipment_status(chart_type or "pie", context, executed)
        if metric == "top_customers":
            return await self._top_customers(chart_type or "bar", context, executed)
        if metric == "top_suppliers":
            return await self._top_suppliers(chart_type or "bar", context, executed)
        if metric == "top_products":
            return await self._top_products(chart_type or "bar", context, executed)
        if metric == "top_countries":
            return await self._top_countries(chart_type or "bar", context, executed)
        if metric == "monthly_sales":
            return await self._monthly_sales(chart_type or "line", context, executed)
        if metric == "monthly_shipments":
            return await self._monthly_shipments(chart_type or "line", context, executed)
        if metric == "freight":
            return await self._freight_analysis(chart_type or "bar", context, executed)
        if metric == "containers":
            return await self._container_analysis(context, executed)
        if metric == "purchases":
            return await self._purchase_analysis(chart_type or "bar", context, executed)
        if metric == "invoices":
            return await self._invoice_analysis(context, executed)

        # Standalone chart or default dashboard fallback
        if chart_type == "pie":
            return await self._sales_team("pie", context, executed)
        if chart_type == "line":
            return await self._monthly_sales("line", context, executed)
        if chart_type == "bar":
            return await self._top_products("bar", context, executed)
        return await self._dashboard(context, executed)

    async def _sales_team(
        self,
        chart_type: Literal["pie", "bar", "line"],
        context: ToolExecutionContext,
        executed: list[str],
    ) -> AnalyticsResult:
        raw = await self._get("/reports/sales/executives", context, executed)
        rows = [r for r in (raw if isinstance(raw, list) else []) if isinstance(r, dict)]
        if not rows:
            return AnalyticsResult(
                markdown="No matching records found.",
                tools_executed=executed,
                records_returned=0,
                raw_records=[],
            )
        total_orders = sum(int(r.get("confirmedOrders") or 0) for r in rows)
        labels = [str(r.get("name") or "Unknown") for r in rows]
        values = [int(r.get("confirmedOrders") or 0) for r in rows]
        lines = [
            "### Sales Team Performance (Live ERP)",
            f"- **Total Sales Executives:** {len(rows)}",
            f"- **Total Confirmed Orders:** {total_orders}",
            "",
            "| Rank | Sales Executive | Confirmed Orders | Share (%) | Qty (MT) | Sales Value |",
            "| :--- | :--- | ---: | ---: | ---: | ---: |",
        ]
        for idx, r in enumerate(rows, start=1):
            orders = int(r.get("confirmedOrders") or 0)
            share = (orders / total_orders * 100.0) if total_orders > 0 else 0.0
            qty = float(r.get("totalQuantity") or 0)
            val = float(r.get("totalValue") or 0)
            lines.append(
                f"| {r.get('rank') or idx} | {r.get('name')} | {orders} | {share:.1f}% | "
                f"{_fmt_num(qty)} | ${_fmt_num(val)} |"
            )
        lines.append("")
        lines.append(
            _chart_block(
                chart_type=chart_type,
                title="Sales Team Performance (Confirmed Orders)",
                labels=labels,
                values=values,
                unit="orders",
            )
        )
        return AnalyticsResult(
            markdown="\n".join(lines),
            tools_executed=executed,
            records_returned=len(rows),
            raw_records=rows,
        )

    async def _enquiry_conversion(
        self,
        chart_type: Literal["pie", "bar", "line"] | None,
        context: ToolExecutionContext,
        executed: list[str],
    ) -> AnalyticsResult:
        items, _ = await self._fetch_all("/enquiries", context, executed)
        if not items:
            return AnalyticsResult(
                markdown="No matching records found.",
                tools_executed=executed,
                records_returned=0,
                raw_records=[],
            )
        counts: dict[str, int] = defaultdict(int)
        for item in items:
            st = str(item.get("status") or "UNKNOWN").upper()
            counts[st] += 1
        denom = len(items)
        confirmed = counts.get("CONFIRMED", 0) + counts.get("CONVERTED", 0)
        conv_pct = (confirmed / denom * 100.0) if denom > 0 else 0.0

        lines = [
            "### Enquiry Conversion Analysis (Live ERP)",
            f"- **Total Enquiries Analyzed:** {denom}",
            f"- **Confirmed / Converted Enquiries:** {confirmed}",
            f"- **Exact Enquiry Conversion Rate:** **{conv_pct:.2f}%** "
            f"(`{confirmed} / {denom} × 100`)",
            "",
            "| Enquiry Status | Count | Share (%) |",
            "| :--- | ---: | ---: |",
        ]
        labels: list[str] = []
        values: list[int] = []
        for status_name, cnt in sorted(counts.items(), key=lambda x: x[1], reverse=True):
            pct = (cnt / denom * 100.0) if denom > 0 else 0.0
            lines.append(f"| {status_name} | {cnt} | {pct:.1f}% |")
            labels.append(status_name)
            values.append(cnt)

        lines.append("")
        lines.append(
            _chart_block(
                chart_type=chart_type or "pie",
                title=f"Enquiry Conversion ({conv_pct:.2f}% Confirmed)",
                labels=labels,
                values=values,
                unit="enquiries",
            )
        )
        return AnalyticsResult(
            markdown="\n".join(lines),
            tools_executed=executed,
            records_returned=denom,
            raw_records=items,
        )

    async def _shipment_status(
        self,
        chart_type: Literal["pie", "bar", "line"],
        context: ToolExecutionContext,
        executed: list[str],
    ) -> AnalyticsResult:
        stats = await self._get("/shipments/stats", context, executed)
        if not isinstance(stats, dict) or not stats:
            return AnalyticsResult(
                markdown="No matching records found.",
                tools_executed=executed,
                records_returned=0,
                raw_records=[],
            )
        total = int(stats.get("total") or 0)
        pending = int(stats.get("pendingCount") or 0)
        executed_cnt = int(stats.get("executedCount") or 0)
        delayed = int(stats.get("delayed") or 0)
        in_transit = int(stats.get("inTransit") or 0)
        total_qty = float(stats.get("totalQuantity") or 0)
        pending_pct = (pending / total * 100.0) if total > 0 else 0.0
        exec_pct = (executed_cnt / total * 100.0) if total > 0 else 0.0

        lines = [
            "### Shipment Status Analysis (Live ERP)",
            f"- **Total Shipments:** {total}",
            f"- **Pending Shipments:** {pending} ({pending_pct:.1f}%)",
            f"- **Executed / Stuffed Shipments:** {executed_cnt} ({exec_pct:.1f}%)",
            f"- **Overdue / Delayed:** {delayed} | **In Transit:** {in_transit}",
            f"- **Total Containers:** {int(stats.get('totalContainers') or 0)} "
            f"| **Total Quantity:** {_fmt_num(total_qty)} MT",
            "",
            "| Category | Count | Share of Total (%) |",
            "| :--- | ---: | ---: |",
            f"| Pending | {pending} | {pending_pct:.1f}% |",
            f"| Executed / Stuffed | {executed_cnt} | {exec_pct:.1f}% |",
            "",
            _chart_block(
                chart_type=chart_type,
                title="Shipment Status Breakdown (Pending vs Executed)",
                labels=["Pending", "Executed / Stuffed"],
                values=[pending, executed_cnt],
                unit="shipments",
            ),
        ]
        return AnalyticsResult(
            markdown="\n".join(lines),
            tools_executed=executed,
            records_returned=total,
            raw_records=[stats],
        )

    async def _top_customers(
        self,
        chart_type: Literal["pie", "bar", "line"],
        context: ToolExecutionContext,
        executed: list[str],
    ) -> AnalyticsResult:
        raw = await self._get("/reports/sales/customers", context, executed)
        rows = [r for r in (raw if isinstance(raw, list) else []) if isinstance(r, dict)]
        if not rows:
            return AnalyticsResult(
                markdown="No matching records found.",
                tools_executed=executed,
                records_returned=0,
                raw_records=[],
            )
        rows_sorted = sorted(rows, key=lambda r: float(r.get("totalValue") or 0), reverse=True)
        top = rows_sorted[:10]
        total_val = sum(float(r.get("totalValue") or 0) for r in rows)
        lines = [
            "### Top Customers (Live ERP)",
            f"- **Total Active Buying Customers:** {len(rows)}",
            f"- **Cumulative Order Value:** ${_fmt_num(total_val)}",
            "",
            "| Rank | Customer | Orders | Quantity (MT) | Total Value | Last Order |",
            "| :--- | :--- | ---: | ---: | ---: | :--- |",
        ]
        labels: list[str] = []
        values: list[float] = []
        for idx, r in enumerate(top, start=1):
            name = str(r.get("name") or "Unknown")
            val = float(r.get("totalValue") or 0)
            qty = float(r.get("totalQuantity") or 0)
            lines.append(
                f"| {idx} | {name} | {int(r.get('ordersCount') or 0)} | "
                f"{_fmt_num(qty)} | ${_fmt_num(val)} | {r.get('lastOrderDate') or '—'} |"
            )
            labels.append(name[:24])
            values.append(round(val, 2))
        lines.append("")
        lines.append(
            _chart_block(
                chart_type=chart_type,
                title="Top Customers by Sales Value",
                labels=labels,
                values=values,
                unit="USD/EUR",
            )
        )
        return AnalyticsResult(
            markdown="\n".join(lines),
            tools_executed=executed,
            records_returned=len(rows),
            raw_records=rows,
        )

    async def _top_suppliers(
        self,
        chart_type: Literal["pie", "bar", "line"],
        context: ToolExecutionContext,
        executed: list[str],
    ) -> AnalyticsResult:
        items, _ = await self._fetch_all("/purchase-contracts", context, executed)
        if not items:
            return AnalyticsResult(
                markdown="No matching records found.",
                tools_executed=executed,
                records_returned=0,
                raw_records=[],
            )
        agg: dict[str, dict[str, Any]] = {}
        for pc in items:
            seller = pc.get("seller") if isinstance(pc.get("seller"), dict) else None
            name = (seller or {}).get("entityName") or pc.get("sellerName") or "Unassigned Supplier"
            entry = agg.setdefault(str(name), {"name": str(name), "contracts": 0, "quantity": 0.0})
            entry["contracts"] += 1
            qty = float(pc.get("quantity") or pc.get("totalQuantity") or 0)
            if qty == 0 and isinstance(pc.get("items"), list):
                qty = sum(
                    float(it.get("quantity") or 0) for it in pc["items"] if isinstance(it, dict)
                )
            entry["quantity"] += qty

        ranked = sorted(agg.values(), key=lambda x: (x["contracts"], x["quantity"]), reverse=True)
        lines = [
            "### Top Suppliers (Live Purchase Contracts)",
            f"- **Purchase Contracts Analyzed:** {len(items)}",
            f"- **Unique Suppliers:** {len(ranked)}",
            "",
            "| Rank | Supplier | Purchase Contracts | Total Quantity (MT) |",
            "| :--- | :--- | ---: | ---: |",
        ]
        labels: list[str] = []
        values: list[int] = []
        for idx, row in enumerate(ranked[:10], start=1):
            lines.append(
                f"| {idx} | {row['name']} | {row['contracts']} | {_fmt_num(row['quantity'])} |"
            )
            labels.append(row["name"][:24])
            values.append(int(row["contracts"]))
        lines.append("")
        lines.append(
            _chart_block(
                chart_type=chart_type,
                title="Top Suppliers by Purchase Contract Count",
                labels=labels,
                values=values,
                unit="contracts",
            )
        )
        return AnalyticsResult(
            markdown="\n".join(lines),
            tools_executed=executed,
            records_returned=len(items),
            raw_records=ranked,
        )

    async def _top_products(
        self,
        chart_type: Literal["pie", "bar", "line"],
        context: ToolExecutionContext,
        executed: list[str],
    ) -> AnalyticsResult:
        raw = await self._get("/reports/sales/products", context, executed)
        rows = [r for r in (raw if isinstance(raw, list) else []) if isinstance(r, dict)]
        if not rows:
            return AnalyticsResult(
                markdown="No matching records found.",
                tools_executed=executed,
                records_returned=0,
                raw_records=[],
            )
        rows_sorted = sorted(rows, key=lambda r: float(r.get("totalQuantity") or 0), reverse=True)
        total_qty = sum(float(r.get("totalQuantity") or 0) for r in rows)
        lines = [
            "### Commodity / Top Products Analysis (Live ERP)",
            f"- **Total Commodities Sold:** {len(rows)} "
            f"| **Total Quantity:** {_fmt_num(total_qty)} MT",
            "",
            "| Rank | Product / Commodity | Orders | Quantity (MT) | Share (%) | Total Value |",
            "| :--- | :--- | ---: | ---: | ---: | ---: |",
        ]
        labels: list[str] = []
        values: list[float] = []
        for idx, r in enumerate(rows_sorted[:10], start=1):
            name = str(r.get("name") or "Unknown")
            qty = float(r.get("totalQuantity") or 0)
            val = float(r.get("totalValue") or 0)
            share = (qty / total_qty * 100.0) if total_qty > 0 else 0.0
            lines.append(
                f"| {idx} | {name} | {int(r.get('ordersCount') or 0)} | "
                f"{_fmt_num(qty)} | {share:.1f}% | ${_fmt_num(val)} |"
            )
            labels.append(name[:24])
            values.append(round(qty, 2))
        lines.append("")
        lines.append(
            _chart_block(
                chart_type=chart_type,
                title="Top Products / Commodities (Quantity MT)",
                labels=labels,
                values=values,
                unit="MT",
            )
        )
        return AnalyticsResult(
            markdown="\n".join(lines),
            tools_executed=executed,
            records_returned=len(rows),
            raw_records=rows,
        )

    async def _top_countries(
        self,
        chart_type: Literal["pie", "bar", "line"],
        context: ToolExecutionContext,
        executed: list[str],
    ) -> AnalyticsResult:
        raw = await self._get("/reports/sales/countries", context, executed)
        rows = [r for r in (raw if isinstance(raw, list) else []) if isinstance(r, dict)]
        if not rows:
            return AnalyticsResult(
                markdown="No matching records found.",
                tools_executed=executed,
                records_returned=0,
                raw_records=[],
            )
        rows_sorted = sorted(rows, key=lambda r: float(r.get("totalQuantity") or 0), reverse=True)
        total_qty = sum(float(r.get("totalQuantity") or 0) for r in rows)
        lines = [
            "### Country / Destination Analysis (Live ERP)",
            f"- **Destinations Served:** {len(rows)} | **Total Volume:** {_fmt_num(total_qty)} MT",
            "",
            "| Rank | Country / Destination | Orders | Quantity (MT) | Share (%) | Total Value |",
            "| :--- | :--- | ---: | ---: | ---: | ---: |",
        ]
        labels: list[str] = []
        values: list[float] = []
        for idx, r in enumerate(rows_sorted[:10], start=1):
            name = str(r.get("country") or r.get("name") or "Unknown")
            qty = float(r.get("totalQuantity") or 0)
            val = float(r.get("totalValue") or 0)
            share = (qty / total_qty * 100.0) if total_qty > 0 else 0.0
            lines.append(
                f"| {idx} | {name} | {int(r.get('ordersCount') or 0)} | "
                f"{_fmt_num(qty)} | {share:.1f}% | ${_fmt_num(val)} |"
            )
            labels.append(name[:24])
            values.append(round(qty, 2))
        lines.append("")
        lines.append(
            _chart_block(
                chart_type=chart_type,
                title="Top Countries / Destinations (Quantity MT)",
                labels=labels,
                values=values,
                unit="MT",
            )
        )
        return AnalyticsResult(
            markdown="\n".join(lines),
            tools_executed=executed,
            records_returned=len(rows),
            raw_records=rows,
        )

    async def _monthly_sales(
        self,
        chart_type: Literal["pie", "bar", "line"],
        context: ToolExecutionContext,
        executed: list[str],
    ) -> AnalyticsResult:
        raw = await self._get("/reports/sales/monthly", context, executed)
        rows = [r for r in (raw if isinstance(raw, list) else []) if isinstance(r, dict)]
        if not rows:
            return AnalyticsResult(
                markdown="No matching records found.",
                tools_executed=executed,
                records_returned=0,
                raw_records=[],
            )
        labels = [str(r.get("month") or "") for r in rows]
        values = [round(float(r.get("totalValue") or 0), 2) for r in rows]
        total_val = sum(values)
        total_qty = sum(float(r.get("totalQuantity") or 0) for r in rows)
        lines = [
            "### Monthly Sales Trend (Live ERP)",
            f"- **Total Sales Value (YTD):** ${_fmt_num(total_val)} "
            f"| **Total Quantity:** {_fmt_num(total_qty)} MT",
            "",
            "| Month | Orders | Quantity (MT) | Sales Value |",
            "| :--- | ---: | ---: | ---: |",
        ]
        for r in rows:
            if int(r.get("ordersCount") or 0) > 0 or float(r.get("totalValue") or 0) > 0:
                lines.append(
                    f"| {r.get('month')} | {int(r.get('ordersCount') or 0)} | "
                    f"{_fmt_num(float(r.get('totalQuantity') or 0))} | "
                    f"${_fmt_num(float(r.get('totalValue') or 0))} |"
                )
        lines.append("")
        lines.append(
            _chart_block(
                chart_type=chart_type,
                title="Monthly Sales Revenue Trend",
                labels=labels,
                values=values,
                unit="USD/EUR",
            )
        )
        return AnalyticsResult(
            markdown="\n".join(lines),
            tools_executed=executed,
            records_returned=len(rows),
            raw_records=rows,
        )

    async def _monthly_shipments(
        self,
        chart_type: Literal["pie", "bar", "line"],
        context: ToolExecutionContext,
        executed: list[str],
    ) -> AnalyticsResult:
        items, total = await self._fetch_all(
            "/shipments", context, executed, params={"tab": "all"}
        )
        if not items:
            return AnalyticsResult(
                markdown="No matching records found.",
                tools_executed=executed,
                records_returned=0,
                raw_records=[],
            )
        by_month: dict[str, int] = defaultdict(int)
        for sh in items:
            dt = str(sh.get("shipmentDate") or sh.get("createdAt") or "")
            ym = dt[:7] if len(dt) >= 7 else "Unknown"
            by_month[ym] += 1
        months_sorted = sorted(by_month.keys())
        lines = [
            "### Monthly Shipments Trend (Live ERP)",
            f"- **Total Shipments Tracked:** {total}",
            "",
            "| Month | Shipments |",
            "| :--- | ---: |",
        ]
        for m in months_sorted:
            lines.append(f"| {m} | {by_month[m]} |")
        lines.append("")
        lines.append(
            _chart_block(
                chart_type=chart_type,
                title="Monthly Shipments Volume",
                labels=months_sorted,
                values=[by_month[m] for m in months_sorted],
                unit="shipments",
            )
        )
        return AnalyticsResult(
            markdown="\n".join(lines),
            tools_executed=executed,
            records_returned=len(items),
            raw_records=items,
        )

    async def _freight_analysis(
        self,
        chart_type: Literal["pie", "bar", "line"],
        context: ToolExecutionContext,
        executed: list[str],
    ) -> AnalyticsResult:
        items, total = await self._fetch_all("/logistics/quotes", context, executed)
        if not items:
            return AnalyticsResult(
                markdown="No matching records found.",
                tools_executed=executed,
                records_returned=0,
                raw_records=[],
            )
        by_status: dict[str, int] = defaultdict(int)
        for q in items:
            by_status[str(q.get("status") or "Unknown")] += 1
        lines = [
            "### Freight Quote Analysis (Live ERP)",
            f"- **Total Freight Quotes:** {total}",
            "",
            "| Status | Quotes |",
            "| :--- | ---: |",
        ]
        for k, v in sorted(by_status.items(), key=lambda x: x[1], reverse=True):
            lines.append(f"| {k} | {v} |")
        lines.append("")
        lines.append(
            _chart_block(
                chart_type=chart_type,
                title="Freight Quotes by Status",
                labels=list(by_status.keys()),
                values=list(by_status.values()),
                unit="quotes",
            )
        )
        return AnalyticsResult(
            markdown="\n".join(lines),
            tools_executed=executed,
            records_returned=len(items),
            raw_records=items,
        )

    async def _container_analysis(
        self,
        context: ToolExecutionContext,
        executed: list[str],
    ) -> AnalyticsResult:
        stats = await self._get("/shipments/stats", context, executed)
        if not isinstance(stats, dict) or not stats:
            return AnalyticsResult(
                markdown="No matching records found.",
                tools_executed=executed,
                records_returned=0,
                raw_records=[],
            )
        total_shipments = int(stats.get("total") or 0)
        total_containers = int(stats.get("totalContainers") or 0)
        pending = int(stats.get("pendingCount") or 0)
        executed_cnt = int(stats.get("executedCount") or 0)
        lines = [
            "### Container Utilization Summary (Live ERP)",
            f"- **Total Shipments:** {total_shipments}",
            f"- **Total Containers Allocated:** {total_containers}",
            f"- **Executed / Stuffed:** {executed_cnt} | **Pending:** {pending}",
            "",
            _chart_block(
                chart_type="pie",
                title="Container / Shipment Execution Split",
                labels=["Pending Shipments", "Executed Shipments"],
                values=[pending, executed_cnt],
                unit="shipments",
            ),
        ]
        return AnalyticsResult(
            markdown="\n".join(lines),
            tools_executed=executed,
            records_returned=total_shipments,
            raw_records=[stats],
        )

    async def _purchase_analysis(
        self,
        chart_type: Literal["pie", "bar", "line"],
        context: ToolExecutionContext,
        executed: list[str],
    ) -> AnalyticsResult:
        items, total = await self._fetch_all("/purchase-contracts", context, executed)
        if not items:
            return AnalyticsResult(
                markdown="No matching records found.",
                tools_executed=executed,
                records_returned=0,
                raw_records=[],
            )
        by_status: dict[str, int] = defaultdict(int)
        for pc in items:
            by_status[str(pc.get("status") or "Unknown")] += 1
        lines = [
            "### Purchase Contract Analysis (Live ERP)",
            f"- **Total Purchase Contracts:** {total}",
            "",
            "| Status | Count |",
            "| :--- | ---: |",
        ]
        for k, v in sorted(by_status.items(), key=lambda x: x[1], reverse=True):
            lines.append(f"| {k} | {v} |")
        lines.append("")
        lines.append(
            _chart_block(
                chart_type=chart_type,
                title="Purchase Contracts by Status",
                labels=list(by_status.keys()),
                values=list(by_status.values()),
                unit="contracts",
            )
        )
        return AnalyticsResult(
            markdown="\n".join(lines),
            tools_executed=executed,
            records_returned=len(items),
            raw_records=items,
        )

    async def _invoice_analysis(
        self,
        context: ToolExecutionContext,
        executed: list[str],
    ) -> AnalyticsResult:
        items, total = await self._fetch_all("/export-invoices", context, executed)
        if not items:
            return AnalyticsResult(
                markdown="No matching records found.",
                tools_executed=executed,
                records_returned=0,
                raw_records=[],
            )
        return AnalyticsResult(
            markdown=f"### Invoice Collection Analysis\n- **Total Export Invoices:** {total}",
            tools_executed=executed,
            records_returned=len(items),
            raw_records=items,
        )

    async def _dashboard(
        self,
        context: ToolExecutionContext,
        executed: list[str],
    ) -> AnalyticsResult:
        summary = await self._get("/reports/sales/summary", context, executed)
        stats = await self._get("/shipments/stats", context, executed)
        executives = await self._get("/reports/sales/executives", context, executed)
        enquiries_raw = await self._get("/enquiries", context, executed, params={"limit": 1})
        _, enq_total, _ = NestJsApiTool.normalize_list_response(enquiries_raw)

        s = summary if isinstance(summary, dict) else {}
        sh = stats if isinstance(stats, dict) else {}
        ex_list = [
            e for e in (executives if isinstance(executives, list) else []) if isinstance(e, dict)
        ]

        confirmed_orders = int(s.get("confirmedOrders") or 0)
        total_qty = float(s.get("totalQuantity") or sh.get("totalQuantity") or 0)
        total_val = float(s.get("totalValue") or 0)
        total_ships = int(sh.get("total") or 0)
        pending_ships = int(sh.get("pendingCount") or 0)
        exec_ships = int(sh.get("executedCount") or 0)
        conv_pct = (confirmed_orders / enq_total * 100.0) if enq_total > 0 else 0.0

        lines = [
            "### Agricom ERP Live Executive Dashboard",
            "",
            "| KPI | Live Value |",
            "| :--- | :--- |",
            f"| Total Enquiries | {enq_total} |",
            f"| Confirmed Sales Contracts | {confirmed_orders} ({conv_pct:.2f}% conversion) |",
            f"| Total Contracted Quantity | {_fmt_num(total_qty)} MT |",
            f"| Total Sales Value | ${_fmt_num(total_val)} |",
            f"| Total Shipments | {total_ships} "
            f"(Pending: {pending_ships}, Executed: {exec_ships}) |",
            f"| Active Sales Executives | {len(ex_list)} |",
        ]
        if ex_list:
            lines.extend(
                [
                    "",
                    "| Sales Executive | Confirmed Orders | Quantity (MT) | Sales Value |",
                    "| :--- | ---: | ---: | ---: |",
                ]
            )
            for ex in ex_list[:10]:
                lines.append(
                    f"| {ex.get('name')} | {int(ex.get('confirmedOrders') or 0)} | "
                    f"{_fmt_num(float(ex.get('totalQuantity') or 0))} | "
                    f"${_fmt_num(float(ex.get('totalValue') or 0))} |"
                )
            lines.append("")
            lines.append(
                _chart_block(
                    chart_type="bar",
                    title="Executive Dashboard — Confirmed Orders by Sales Executive",
                    labels=[str(e.get("name") or "Unknown") for e in ex_list[:10]],
                    values=[int(e.get("confirmedOrders") or 0) for e in ex_list[:10]],
                    unit="orders",
                )
            )
        return AnalyticsResult(
            markdown="\n".join(lines),
            tools_executed=executed,
            records_returned=confirmed_orders + total_ships,
            raw_records=[{"summary": s, "shipments": sh, "executives": ex_list}],
        )

    @staticmethod
    def _contract_product_qty_value(
        sc: dict[str, Any], product_filter: str | None
    ) -> tuple[bool, float, float]:
        """Extract quantity and value for a sales contract, optionally product-filtered."""
        pf = product_filter.strip().lower() if product_filter else None
        items_list = sc.get("items") if isinstance(sc.get("items"), list) else []
        matched = False
        qty = 0.0
        val = 0.0
        if items_list:
            for it in items_list:
                if not isinstance(it, dict):
                    continue
                prod = it.get("product") if isinstance(it.get("product"), dict) else {}
                pname = str(
                    prod.get("name") or it.get("productName") or it.get("commodity") or ""
                ).lower()
                if pf is None or pf in pname:
                    matched = True
                    q = float(it.get("quantity") or 0)
                    p = float(it.get("price") or it.get("unitPrice") or 0)
                    v = float(it.get("totalValue") or it.get("amount") or (q * p))
                    qty += q
                    val += v
        if not items_list or (pf is not None and not matched):
            top_prod = sc.get("product") if isinstance(sc.get("product"), dict) else {}
            pname = str(
                top_prod.get("name") or sc.get("productName") or sc.get("commodity") or ""
            ).lower()
            if pf is None or pf in pname:
                matched = True
                qty = float(sc.get("quantity") or sc.get("totalQuantity") or 0)
                val = float(sc.get("totalValue") or sc.get("totalAmount") or 0)
        return matched, qty, val

    @staticmethod
    def _contract_buyer_name(sc: dict[str, Any]) -> str:
        buyer = sc.get("buyer") if isinstance(sc.get("buyer"), dict) else {}
        return str(
            buyer.get("entityName")
            or buyer.get("name")
            or sc.get("buyerName")
            or sc.get("customerName")
            or "Unknown Customer"
        )

    async def _product_top_customers(
        self,
        product_name: str | None,
        chart_type: Literal["pie", "bar", "line"],
        context: ToolExecutionContext,
        executed: list[str],
    ) -> AnalyticsResult:
        items, _ = await self._fetch_all("/sales-contracts", context, executed)
        if not items:
            return AnalyticsResult(
                markdown="No matching records found.",
                tools_executed=executed,
                records_returned=0,
                raw_records=[],
            )
        by_cust: dict[str, dict[str, Any]] = {}
        matched_records: list[dict[str, Any]] = []
        for sc in items:
            matched, qty, val = self._contract_product_qty_value(sc, product_name)
            if not matched:
                continue
            matched_records.append(sc)
            buyer = self._contract_buyer_name(sc)
            bucket = by_cust.setdefault(
                buyer, {"name": buyer, "contracts": 0, "quantity": 0.0, "value": 0.0}
            )
            bucket["contracts"] += 1
            bucket["quantity"] += qty
            bucket["value"] += val

        if not by_cust:
            if product_name:
                return AnalyticsResult(
                    markdown=f"No live sales contracts found for **{product_name}**.",
                    tools_executed=executed,
                    records_returned=0,
                    raw_records=[],
                )
            return await self._top_customers(chart_type, context, executed)

        ranked = sorted(
            by_cust.values(),
            key=lambda r: (r["quantity"], r["value"], r["contracts"]),
            reverse=True,
        )
        prod_label = f" for {product_name}" if product_name else ""
        top_cust = ranked[0]
        lines = [
            f"### Top Customer Ranking{prod_label} (Live ERP Sales Contracts)",
            f"- **Top Buyer{prod_label}:** **{top_cust['name']}** "
            f"({_fmt_num(top_cust['quantity'])} MT across {top_cust['contracts']} contract(s))",
            f"- **Contracts Matched:** {len(matched_records)}",
            "",
            "| Rank | Customer | Contracts | Quantity (MT) | Value |",
            "| :--- | :--- | ---: | ---: | ---: |",
        ]
        for idx, r in enumerate(ranked[:10], start=1):
            lines.append(
                f"| {idx} | {r['name']} | {r['contracts']} | "
                f"{_fmt_num(r['quantity'])} | ${_fmt_num(r['value'])} |"
            )
        lines.append("")
        lines.append(
            _chart_block(
                chart_type=chart_type,
                title=f"Customer Purchases{prod_label} (MT)",
                labels=[r["name"][:24] for r in ranked[:10]],
                values=[round(r["quantity"], 2) for r in ranked[:10]],
                unit="MT",
            )
        )
        return AnalyticsResult(
            markdown="\n".join(lines),
            tools_executed=executed,
            records_returned=len(matched_records),
            raw_records=matched_records,
        )

    async def _yearly_trend(
        self,
        product_name: str | None,
        chart_type: Literal["pie", "bar", "line"],
        context: ToolExecutionContext,
        executed: list[str],
    ) -> AnalyticsResult:
        items, _ = await self._fetch_all("/sales-contracts", context, executed)
        if not items:
            return AnalyticsResult(
                markdown="No matching records found.",
                tools_executed=executed,
                records_returned=0,
                raw_records=[],
            )
        by_period: dict[str, dict[str, Any]] = {}
        matched_records: list[dict[str, Any]] = []
        for sc in items:
            matched, qty, val = self._contract_product_qty_value(sc, product_name)
            if not matched:
                continue
            matched_records.append(sc)
            dt = str(sc.get("contractDate") or sc.get("createdAt") or "")
            if len(dt) >= 7:
                try:
                    yr = dt[:4]
                    mo = int(dt[5:7])
                    qtr = (mo - 1) // 3 + 1
                    period = f"{yr}-Q{qtr}"
                except ValueError:
                    period = dt[:4]
            else:
                period = "Unknown"
            b = by_period.setdefault(
                period, {"period": period, "contracts": 0, "quantity": 0.0, "value": 0.0}
            )
            b["contracts"] += 1
            b["quantity"] += qty
            b["value"] += val

        if not by_period:
            return AnalyticsResult(
                markdown="No live historical records found to build yearly trend.",
                tools_executed=executed,
                records_returned=0,
                raw_records=[],
            )

        periods = sorted(by_period.keys())
        prod_label = f" — {product_name}" if product_name else ""
        lines = [
            f"### Yearly / Quarterly Sales Trend{prod_label} (Live ERP)",
            f"- **Periods Analyzed:** {len(periods)} | **Total Contracts:** {len(matched_records)}",
            "",
            "| Period | Contracts | Quantity (MT) | Value |",
            "| :--- | ---: | ---: | ---: |",
        ]
        for p in periods:
            b = by_period[p]
            lines.append(
                f"| {p} | {b['contracts']} | {_fmt_num(b['quantity'])} | ${_fmt_num(b['value'])} |"
            )
        lines.append("")
        lines.append(
            _chart_block(
                chart_type=chart_type,
                title=f"Yearly / Quarterly Quantity Trend{prod_label}",
                labels=periods,
                values=[round(by_period[p]["quantity"], 2) for p in periods],
                unit="MT",
            )
        )
        return AnalyticsResult(
            markdown="\n".join(lines),
            tools_executed=executed,
            records_returned=len(matched_records),
            raw_records=matched_records,
        )

    async def _predict_next_quarter(
        self,
        product_name: str | None,
        chart_type: Literal["pie", "bar", "line"],
        context: ToolExecutionContext,
        executed: list[str],
    ) -> AnalyticsResult:
        items, _ = await self._fetch_all("/sales-contracts", context, executed)
        by_qtr: dict[str, float] = defaultdict(float)
        by_qtr_val: dict[str, float] = defaultdict(float)
        matched_records: list[dict[str, Any]] = []
        for sc in items:
            matched, qty, val = self._contract_product_qty_value(sc, product_name)
            if not matched:
                continue
            matched_records.append(sc)
            dt = str(sc.get("contractDate") or sc.get("createdAt") or "")
            if len(dt) >= 7:
                try:
                    yr = int(dt[:4])
                    mo = int(dt[5:7])
                    qtr = (mo - 1) // 3 + 1
                    key = f"{yr}-Q{qtr}"
                except ValueError:
                    continue
                by_qtr[key] += qty
                by_qtr_val[key] += val

        if not by_qtr:
            return AnalyticsResult(
                markdown="Not enough dated live ERP contracts to compute next-quarter forecast.",
                tools_executed=executed,
                records_returned=0,
                raw_records=[],
            )

        q_keys = sorted(by_qtr.keys())
        series = [by_qtr[k] for k in q_keys]
        n = len(series)
        if n == 1:
            proj_qty = series[0]
            slope = 0.0
            method = "Single-period baseline carry-forward"
        else:
            xs = list(range(n))
            mean_x = sum(xs) / n
            mean_y = sum(series) / n
            denom = sum((x - mean_x) ** 2 for x in xs)
            slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, series, strict=True)) / (
                denom or 1.0
            )
            intercept = mean_y - slope * mean_x
            proj_qty = max(0.0, intercept + slope * n)
            method = f"Ordinary Least Squares linear trend across {n} live historical quarters"

        # Determine next quarter label cleanly
        last_yr_s, last_q_s = q_keys[-1].split("-Q")
        next_q = int(last_q_s) + 1
        next_yr = int(last_yr_s)
        if next_q > 4:
            next_q = 1
            next_yr += 1
        next_label = f"{next_yr}-Q{next_q} (Projected)"
        prod_label = f" ({product_name})" if product_name else ""

        lines = [
            f"### Next-Quarter Demand Forecast{prod_label} (Grounded in Live ERP History)",
            f"- **Projection Method:** {method}",
            f"- **Projected {next_label}:** **{_fmt_num(proj_qty)} MT** "
            f"(Trend slope: `{slope:+.2f} MT/quarter`)",
            "",
            "| Quarter | Quantity (MT) | Value |",
            "| :--- | ---: | ---: |",
        ]
        for k in q_keys:
            lines.append(
                f"| {k} | {_fmt_num(by_qtr[k])} | ${_fmt_num(by_qtr_val[k])} |"
            )
        lines.append(f"| {next_label} | {_fmt_num(proj_qty)} | Projected |")
        lines.append("")
        lines.append(
            _chart_block(
                chart_type=chart_type,
                title=f"Historical & Projected Quarterly Volume{prod_label}",
                labels=[*q_keys, next_label],
                values=[*[round(v, 2) for v in series], round(proj_qty, 2)],
                unit="MT",
            )
        )
        return AnalyticsResult(
            markdown="\n".join(lines),
            tools_executed=executed,
            records_returned=len(matched_records),
            raw_records=matched_records,
        )

    async def _export_decline_diagnostic(
        self,
        destination: str | None,
        chart_type: Literal["pie", "bar", "line"],
        context: ToolExecutionContext,
        executed: list[str],
    ) -> AnalyticsResult:
        shipments, _ = await self._fetch_all(
            "/shipments", context, executed, params={"tab": "all"}
        )
        contracts, _ = await self._fetch_all("/sales-contracts", context, executed)
        needle = (destination or "").strip().lower()

        def _matches_dest(rec: dict[str, Any]) -> bool:
            if not needle:
                return True
            hay = " ".join(
                str(rec.get(k) or "")
                for k in (
                    "destination",
                    "portOfDischarge",
                    "destinationCountry",
                    "country",
                    "deliveryPlace",
                )
            ).lower()
            sc = rec.get("salesContract") if isinstance(rec.get("salesContract"), dict) else {}
            if sc:
                hay += " " + " ".join(
                    str(sc.get(k) or "")
                    for k in ("destination", "portOfDischarge", "destinationCountry", "country")
                ).lower()
            return needle in hay

        rel_ships = [s for s in shipments if _matches_dest(s)]
        rel_contracts = [c for c in contracts if _matches_dest(c)]
        all_matched = rel_ships or rel_contracts
        if not all_matched:
            dest_lbl = destination or "the specified destination"
            return AnalyticsResult(
                markdown=f"No live export shipments or contracts matched **{dest_lbl}**.",
                tools_executed=executed,
                records_returned=0,
                raw_records=[],
            )

        by_month: dict[str, dict[str, Any]] = {}
        delayed_count = 0
        pending_count = 0
        cancelled_count = 0
        for s in rel_ships:
            st = str(s.get("status") or "").lower()
            tl = str(s.get("timelineStatus") or "").lower()
            if "delay" in st or "overdue" in tl or "delay" in tl:
                delayed_count += 1
            if "cancel" in st:
                cancelled_count += 1
            if "pending" in st:
                pending_count += 1
            dt = str(s.get("shipmentDate") or s.get("createdAt") or "")
            ym = dt[:7] if len(dt) >= 7 else "Unknown"
            b = by_month.setdefault(ym, {"shipments": 0, "quantity": 0.0})
            b["shipments"] += 1
            b["quantity"] += float(s.get("quantity") or s.get("totalQuantity") or 0)

        for c in rel_contracts:
            if not rel_ships:
                dt = str(c.get("contractDate") or c.get("createdAt") or "")
                ym = dt[:7] if len(dt) >= 7 else "Unknown"
                b = by_month.setdefault(ym, {"shipments": 0, "quantity": 0.0})
                b["shipments"] += 1
                b["quantity"] += float(c.get("quantity") or c.get("totalQuantity") or 0)

        months = sorted(by_month.keys())
        dest_title = destination or "Target Destination"
        trend_note = "Insufficient multi-month data to compute MoM delta."
        if len(months) >= 2 and months[-2] != "Unknown":
            prev_q = by_month[months[-2]]["quantity"] or by_month[months[-2]]["shipments"]
            curr_q = by_month[months[-1]]["quantity"] or by_month[months[-1]]["shipments"]
            delta_pct = ((curr_q - prev_q) / prev_q * 100.0) if prev_q > 0 else 0.0
            trend_note = (
                f"Latest period `{months[-1]}` vs `{months[-2]}` changed by **{delta_pct:+.1f}%**."
            )

        lines = [
            f"### Export Performance Diagnostic: {dest_title} (Live ERP)",
            f"- **Matching Shipments:** {len(rel_ships)} | **Contracts:** {len(rel_contracts)}",
            f"- **Operational Factors:** Pending={pending_count}, Delayed/Overdue={delayed_count}, "
            f"Cancelled={cancelled_count}",
            f"- **Period Comparison:** {trend_note}",
            "",
            "| Month | Records | Quantity (MT) |",
            "| :--- | ---: | ---: |",
        ]
        for m in months:
            lines.append(
                f"| {m} | {by_month[m]['shipments']} | {_fmt_num(by_month[m]['quantity'])} |"
            )
        lines.append("")
        lines.append(
            _chart_block(
                chart_type=chart_type,
                title=f"Monthly Exports to {dest_title}",
                labels=months,
                values=[
                    round(by_month[m]["quantity"] or by_month[m]["shipments"], 2)
                    for m in months
                ],
                unit="MT" if any(by_month[m]["quantity"] > 0 for m in months) else "records",
            )
        )
        return AnalyticsResult(
            markdown="\n".join(lines),
            tools_executed=executed,
            records_returned=len(all_matched),
            raw_records=all_matched[:50],
        )
