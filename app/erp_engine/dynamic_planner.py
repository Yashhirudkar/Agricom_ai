"""Module-agnostic Dynamic ERP Intelligence Engine powered by live NestJS metadata."""

from __future__ import annotations

import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Literal

from app.agent.analytics import _chart_block, _fmt_num
from app.core.logging import get_logger
from app.erp_engine.fuzzy_resolver import (
    UniversalEntityResolver,
    extract_display_label,
)
from app.erp_engine.metadata_client import ErpMetadataRegistry
from app.erp_engine.models import (
    ErpEndpointMetadata,
    ErpEntityMetadata,
    ExplainabilityTrace,
    ResolvedEntityHit,
)
from app.erp_engine.validator import ErpResponseValidator
from app.services.nestjs_client import NestJsClient
from app.tools.erp._shared import NestJsApiTool
from app.tools.permissions import ToolExecutionContext

logger = get_logger("agricom.ai.dynamic_engine")

_PERSON_STOPWORDS = {
    "all",
    "every",
    "any",
    "active",
    "pending",
    "approved",
    "rejected",
    "completed",
    "executed",
    "stuffed",
    "overdue",
    "delayed",
    "today",
    "company",
    "total",
    "count",
    "status",
    "list",
    "show",
    "get",
    "find",
    "check",
    "what",
    "which",
    "our",
    "my",
    "the",
    "this",
    "erp",
}


@dataclass(slots=True)
class DynamicExecutionOutcome:
    handled: bool
    response_text: str
    records: list[dict[str, Any]] = field(default_factory=list)
    total: int = 0
    module_name: str = "dynamic_erp"
    trace: ExplainabilityTrace | None = None


def _extract_person_or_entity_subject(message: str) -> str | None:
    """Extract subject name from 'Find Pallvi', 'Pallavi's attendance', 'tasks of Pallvi', etc."""
    cleaned = message.strip()
    m_pos = re.search(
        r"\b([A-Za-z][A-Za-z0-9\s.'-]{1,40}?)['’]s\s+[A-Za-z]",
        cleaned,
        re.IGNORECASE,
    )
    if m_pos:
        cand = m_pos.group(1).strip()
        words = [w for w in cand.split() if w.lower() not in _PERSON_STOPWORDS]
        if words:
            return " ".join(words)

    m_prep = re.search(
        r"\b(?:for|of|by|assigned\s+to)\s+([A-Za-z][A-Za-z0-9\s.'-]{1,40}?)(?=[?.!,]|$)",
        cleaned,
        re.IGNORECASE,
    )
    if m_prep:
        cand = m_prep.group(1).strip()
        if cand.lower() not in _PERSON_STOPWORDS and not re.match(
            r"^(?:this|last|today|all|company)\b", cand, re.I
        ):
            return cand

    m_find = re.match(
        r"^\s*(?:find|who\s+is|search|lookup|about|profile\s+of)\s+([A-Za-z][A-Za-z0-9\s.'-]{1,40}?)\s*[?.!]*$",
        cleaned,
        re.IGNORECASE,
    )
    if m_find:
        cand = m_find.group(1).strip()
        if cand.lower() not in _PERSON_STOPWORDS:
            return cand
    return None


def _extract_chart_preference(lower: str) -> Literal["pie", "bar", "line"] | None:
    if "pie chart" in lower or re.search(r"\bpie\b", lower):
        return "pie"
    if "line chart" in lower or "trend" in lower or "timeline" in lower:
        return "line"
    if "bar chart" in lower or "chart" in lower or "graph" in lower or "distribution" in lower:
        return "bar"
    return None


def _record_matches_fk(
    record: dict[str, Any],
    candidate_ids: set[Any],
    fk_columns: set[str],
    subject_label: str,
) -> bool:
    for col in fk_columns:
        val = record.get(col)
        if val is not None and val in candidate_ids:
            return True
    # Check nested association dicts (employee, user, partner, buyer, seller, createdByUser)
    subject_l = subject_label.lower()
    for val in record.values():
        if isinstance(val, dict):
            if val.get("id") in candidate_ids:
                return True
            lbl = extract_display_label(val).lower()
            if lbl and len(subject_l) >= 3 and subject_l in lbl:
                return True
    return False


class DynamicErpIntelligenceEngine:
    """Zero-hardcoded-module planner executing over live NestJS metadata + relationship graph."""

    def __init__(
        self,
        *,
        nestjs_client: NestJsClient,
        registry: ErpMetadataRegistry,
        validator: ErpResponseValidator | None = None,
    ) -> None:
        self._nestjs = nestjs_client
        self._registry = registry
        self._resolver = UniversalEntityResolver(nestjs_client, registry)
        self._validator = validator or ErpResponseValidator()
        self._default_company_id: int | None = None

    async def _get_with_company_fallback(
        self,
        path: str,
        context: ToolExecutionContext,
        *,
        params: dict[str, Any] | None = None,
        page_all: bool = False,
        apis_called: list[str] | None = None,
    ) -> tuple[list[dict[str, Any]], int, int, dict[str, Any] | None]:
        """Call NestJS endpoint and auto-resolve companyId if an endpoint requires it."""
        effective_ctx = context
        try:
            return await self._exec_get_or_pages(
                path, effective_ctx, params=params, page_all=page_all, apis_called=apis_called
            )
        except Exception as exc:
            msg = str(exc)
            if (
                context.company_id is None
                and ("Company" in msg or "companyId" in msg or "400" in msg)
            ):
                cid = await self._resolve_default_company_id(context, apis_called=apis_called)
                if cid is not None:
                    retry_ctx = context.model_copy(update={"company_id": cid})
                    return await self._exec_get_or_pages(
                        path,
                        retry_ctx,
                        params=params,
                        page_all=page_all,
                        apis_called=apis_called,
                    )
            raise

    async def _exec_get_or_pages(
        self,
        path: str,
        context: ToolExecutionContext,
        *,
        params: dict[str, Any] | None,
        page_all: bool,
        apis_called: list[str] | None,
    ) -> tuple[list[dict[str, Any]], int, int, dict[str, Any] | None]:
        if page_all:
            items, total, pages = await NestJsApiTool.fetch_all_pages(
                self._nestjs,
                path,
                context,
                params=params,
                page_size=100,
                ai_tool=f"dynamic:{path}",
            )
            if apis_called is not None:
                apis_called.append(f"GET {path}" + (f" (pages={pages})" if pages > 1 else ""))
            return items, total, pages, None

        if apis_called is not None:
            apis_called.append(f"GET {path}")
        raw = await self._nestjs.get(
            path,
            params=params,
            request_id=context.correlation_id,
            correlation_id=context.correlation_id,
            company_id=context.company_id,
            user_id=context.user_id,
            user_role=context.role_name,
            bearer_token=context.bearer_token,
            ai_tool=f"dynamic:{path}",
        )
        items, total, _ = NestJsApiTool.normalize_list_response(raw)
        if not items and isinstance(raw, dict):
            return [raw], 1, 1, raw
        return items, total or len(items), 1, raw if isinstance(raw, dict) else None

    async def _resolve_default_company_id(
        self,
        context: ToolExecutionContext,
        *,
        apis_called: list[str] | None = None,
    ) -> int | None:
        if self._default_company_id is not None:
            return self._default_company_id
        try:
            if apis_called is not None:
                apis_called.append("GET /companies")
            raw = await self._nestjs.get(
                "/companies",
                params={"limit": 10},
                request_id=context.correlation_id,
                company_id=None,
                user_id=context.user_id,
                user_role=context.role_name,
                bearer_token=context.bearer_token,
                ai_tool="dynamic:/companies",
            )
            items, _, _ = NestJsApiTool.normalize_list_response(raw)
            for item in items:
                if isinstance(item.get("id"), int):
                    self._default_company_id = int(item["id"])
                    return self._default_company_id
        except Exception:
            return None
        return None

    async def try_execute(
        self,
        *,
        message: str,
        conversation_id: str,
        context: ToolExecutionContext,
    ) -> DynamicExecutionOutcome | None:
        """Attempt dynamic metadata-driven execution for ANY ERP query or discovered module."""
        started = time.perf_counter()
        await self._registry.ensure_loaded(context)
        if not self._registry.is_loaded:
            return None

        lower = message.lower().strip()
        trace = ExplainabilityTrace(
            conversation_id=conversation_id,
            query=message,
            intent="dynamic_metadata_erp",
            metadata_version=self._registry.graph.version[:12],
        )

        # 1. Check for matched ERP entity from live NestJS Sequelize/Controller metadata
        matched_entities = self._registry.match_entities_from_text(message)
        subject_name = _extract_person_or_entity_subject(message)

        # Case A: Person / Entity directory lookup ("Find Pallvi") with no target module
        if not matched_entities and subject_name:
            hits = await self._resolver.resolve(
                subject_name, context=context, apis_called=trace.apis_called
            )
            if hits:
                trace.entities_used = sorted({h.entity_name for h in hits})
                trace.records_returned = len(hits)
                trace.execution_time_ms = (time.perf_counter() - started) * 1000.0
                records = [h.record for h in hits[:10]]
                rendered = self._format_entity_hits(subject_name, hits[:10])
                report = self._validator.validate(
                    response_text=rendered,
                    raw_records=records,
                    reported_total=len(hits),
                    trace=trace,
                    deterministic_fallback_text=rendered,
                )
                ErpResponseValidator.emit_trace_audit(
                    trace,
                    company_id=context.company_id,
                    authenticated_user=str(context.user_id or "system-ai"),
                )
                return DynamicExecutionOutcome(
                    handled=True,
                    response_text=report.final_text,
                    records=records,
                    total=len(hits),
                    module_name=hits[0].entity_name,
                    trace=trace,
                )

        if not matched_entities:
            return None

        primary_entity = matched_entities[0]
        trace.entities_used.append(primary_entity.name)

        # Case B: CRUD / Permission / Capabilities awareness
        if re.search(
            r"\b(?:what\s+actions?|crud|capabilit|"
            r"can\s+i\s+(?:create|update|delete|approve|reject|export|print|email))\b",
            lower,
        ):
            eps = self._registry.get_endpoints_for_entity(primary_entity.name)
            trace.records_returned = len(eps)
            trace.calculation_method = "metadata_crud_inspection"
            trace.execution_time_ms = (time.perf_counter() - started) * 1000.0
            lines = [
                f"### ERP Capabilities for `{primary_entity.name}` "
                f"(Table: `{primary_entity.table_name}`)",
                "- **Supported CRUD / Workflow Actions:** "
                f"{', '.join(primary_entity.crud_capabilities) or 'None discovered'}",
                "- **Foreign Keys:** "
                + (
                    ", ".join(
                        f"`{fk['column']} -> {fk['targetTable']}`"
                        for fk in primary_entity.foreign_keys
                    )
                    or "None"
                ),
            ]
            if eps:
                lines.extend(
                    [
                        "",
                        "| Method | Path | Action | Permissions |",
                        "| :--- | :--- | :--- | :--- |",
                    ]
                )
                for ep in eps[:20]:
                    perms = ", ".join(ep.permissions) if ep.permissions else "Authenticated"
                    lines.append(f"| `{ep.method}` | `{ep.path}` | {ep.crud_action} | {perms} |")
            ErpResponseValidator.emit_trace_audit(
                trace,
                company_id=context.company_id,
                authenticated_user=str(context.user_id or "system-ai"),
            )
            return DynamicExecutionOutcome(
                handled=True,
                response_text="\n".join(lines),
                records=[
                    {
                        "entity": primary_entity.name,
                        "capabilities": primary_entity.crud_capabilities,
                    }
                ],
                total=len(eps),
                module_name=primary_entity.table_name,
                trace=trace,
            )

        # Case C: Dynamic execution against live NestJS endpoints for target entity
        list_ep = self._registry.select_list_endpoint(primary_entity.name)
        stats_ep = self._registry.select_stats_endpoint(primary_entity.name)

        is_count_req = bool(re.search(r"\b(?:how\s+many|count|total\s+number)\b", lower))
        chart_pref = _extract_chart_preference(lower)
        is_analytics_req = bool(
            chart_pref
            or re.search(
                r"\b(?:analytics|statistics|stats|distribution|breakdown|trend|summary|report)\b",
                lower,
            )
        )

        # Infer enum / status filter dynamically from metadata
        query_params: dict[str, Any] = {}
        inferred_enum_filter: tuple[str, str] | None = None
        for col_name, enum_vals in primary_entity.enums.items():
            for ev in enum_vals:
                if re.search(rf"\b{re.escape(ev.lower())}\b", lower):
                    query_params[col_name] = ev
                    inferred_enum_filter = (col_name, ev)
                    trace.filters_applied[col_name] = ev
                    break
        if "today" in lower:
            from datetime import UTC, datetime

            today_str = datetime.now(UTC).date().isoformat()
            query_params["date"] = today_str
            trace.filters_applied["date"] = today_str

        # Resolve optional subject entity + relationship graph edges
        subject_hits: list[ResolvedEntityHit] = []
        fk_cols: set[str] = set()
        candidate_ids: set[Any] = set()
        if subject_name and subject_name.lower() != primary_entity.name.lower():
            subject_hits = await self._resolver.resolve(
                subject_name, context=context, apis_called=trace.apis_called
            )
            if subject_hits:
                top_hit = subject_hits[0]
                trace.entities_used.append(top_hit.entity_name)
                candidate_ids.add(top_hit.record_id)
                candidate_ids.update(top_hit.extra_ids.values())
                paths = self._registry.find_relationship_paths(
                    top_hit.entity_name, primary_entity.name, max_hops=3
                )
                for p in paths:
                    if p:
                        desc = " -> ".join(
                            f"{e.source_entity}.{e.foreign_key}->{e.target_entity}" for e in p
                        )
                        trace.relationships_traversed.append(desc)
                        for edge in p:
                            if edge.foreign_key:
                                fk_cols.add(edge.foreign_key)
                fk_cols.update(primary_entity.owner_fields)
                # Pass direct FK param if NestJS DTO accepts common owner keys cleanly
                if "employeeId" in fk_cols and (
                    top_hit.entity_name == "Employee" or "employeeId" in top_hit.extra_ids
                ):
                    emp_id_val = (
                        top_hit.record_id
                        if top_hit.entity_name == "Employee"
                        else top_hit.extra_ids["employeeId"]
                    )
                    query_params["employeeId"] = emp_id_val
                    trace.filters_applied["employeeId"] = emp_id_val
                elif "userId" in fk_cols and "userId" in top_hit.extra_ids:
                    query_params["userId"] = top_hit.extra_ids["userId"]
                    trace.filters_applied["userId"] = top_hit.extra_ids["userId"]
                elif "partnerId" in fk_cols and top_hit.entity_name == "Partner":
                    query_params["partnerId"] = top_hit.record_id
                    trace.filters_applied["partnerId"] = top_hit.record_id

        # If count/stats only and NO relationship/enum filter, probe stats endpoint if available
        if (
            (is_count_req or is_analytics_req)
            and stats_ep
            and not query_params
            and not subject_hits
        ):
            try:
                rows, _, _, raw_dict = await self._get_with_company_fallback(
                    stats_ep.path,
                    context,
                    page_all=False,
                    apis_called=trace.apis_called,
                )
                if raw_dict and not chart_pref:
                    trace.records_returned = len(rows)
                    trace.calculation_method = "live_stats_endpoint"
                    trace.execution_time_ms = (time.perf_counter() - started) * 1000.0
                    summary_lines = [f"### {primary_entity.name} Statistics (Live ERP)"]
                    for k, v in raw_dict.items():
                        if not isinstance(v, (dict, list)):
                            summary_lines.append(f"- **{k}**: {v}")
                    rendered = "\n".join(summary_lines)
                    report = self._validator.validate(
                        response_text=rendered,
                        raw_records=[raw_dict],
                        reported_total=1,
                        trace=trace,
                        deterministic_fallback_text=rendered,
                        allow_summary_count=True,
                    )
                    ErpResponseValidator.emit_trace_audit(
                        trace,
                        company_id=context.company_id,
                        authenticated_user=str(context.user_id or "system-ai"),
                    )
                    return DynamicExecutionOutcome(
                        handled=True,
                        response_text=report.final_text,
                        records=[raw_dict],
                        total=1,
                        module_name=primary_entity.table_name,
                        trace=trace,
                    )
            except Exception:
                pass

        if list_ep is None:
            return None

        # Fetch complete dataset automatically (multi-page pagination!)
        try:
            items, total, pages, _ = await self._get_with_company_fallback(
                list_ep.path,
                context,
                params=query_params or None,
                page_all=True,
                apis_called=trace.apis_called,
            )
        except Exception as exc:
            # Try admin/logs alternate list endpoint if user-scoped endpoint requires userId
            alt_eps = [
                ep
                for ep in self._registry.get_endpoints_for_entity(primary_entity.name)
                if ep.method == "GET"
                and len(ep.path_params) == 0
                and ep.path != list_ep.path
                and (
                    "logs" in ep.path.lower()
                    or "admin" in ep.path.lower()
                    or "all" in ep.path.lower()
                )
            ]
            recovered = False
            items, total, pages = [], 0, 0
            for alt_ep in alt_eps[:2]:
                try:
                    items, total, pages, _ = await self._get_with_company_fallback(
                        alt_ep.path,
                        context,
                        params=query_params or None,
                        page_all=True,
                        apis_called=trace.apis_called,
                    )
                    list_ep = alt_ep
                    recovered = True
                    break
                except Exception:
                    continue
            if not recovered:
                logger.warning(
                    "erp_dynamic_endpoint_failed",
                    entity=primary_entity.name,
                    path=list_ep.path,
                    error=str(exc),
                )
                return DynamicExecutionOutcome(
                    handled=True,
                    response_text=(
                        f"Unable to retrieve live {primary_entity.name} records from "
                        f"`GET {list_ep.path}`: {exc}"
                    ),
                    records=[],
                    total=0,
                    module_name=primary_entity.table_name,
                    trace=trace,
                )
        trace.pagination_pages = pages

        # Apply exact in-memory enum/subject relationship filtering over full dataset
        filtered = list(items)
        if inferred_enum_filter:
            col_n, col_v = inferred_enum_filter
            enum_matched = [
                r for r in filtered if str(r.get(col_n) or "").upper() == col_v.upper()
            ]
            if enum_matched:
                filtered = enum_matched

        if subject_hits and candidate_ids:
            rel_matched = [
                r
                for r in filtered
                if _record_matches_fk(r, candidate_ids, fk_cols, subject_hits[0].display_name)
            ]
            trace.records_discarded = max(0, len(filtered) - len(rel_matched))
            filtered = rel_matched

        effective_total = (
            len(filtered)
            if (inferred_enum_filter or subject_hits)
            else (total or len(filtered))
        )
        trace.records_returned = len(filtered)
        trace.execution_time_ms = (time.perf_counter() - started) * 1000.0

        if not filtered and effective_total == 0:
            empty_msg = f"No live ERP {primary_entity.name} records were found."
            ErpResponseValidator.emit_trace_audit(
                trace,
                company_id=context.company_id,
                authenticated_user=str(context.user_id or "system-ai"),
            )
            return DynamicExecutionOutcome(
                handled=True,
                response_text=empty_msg,
                records=[],
                total=0,
                module_name=primary_entity.table_name,
                trace=trace,
            )

        if is_count_req and not chart_pref:
            trace.calculation_method = "full_dataset_count"
            rendered = (
                f"There are **{effective_total}** live **{primary_entity.name}** record(s) in ERP"
                + (
                    f" matching **{subject_hits[0].display_name}**"
                    if subject_hits
                    else ""
                )
                + "."
            )
        elif is_analytics_req or chart_pref:
            trace.calculation_method = "dynamic_group_aggregation"
            rendered = self._build_dynamic_analytics(
                entity=primary_entity,
                records=filtered,
                total=effective_total,
                chart_type=chart_pref or "bar",
            )
        else:
            rendered = self._format_entity_records(
                entity=primary_entity,
                records=filtered,
                total=effective_total,
                endpoint=list_ep,
                subject=subject_hits[0].display_name if subject_hits else None,
            )

        report = self._validator.validate(
            response_text=rendered,
            raw_records=filtered,
            reported_total=effective_total,
            trace=trace,
            deterministic_fallback_text=rendered,
        )
        ErpResponseValidator.emit_trace_audit(
            trace,
            company_id=context.company_id,
            authenticated_user=context.user_id or "system-ai",
        )
        return DynamicExecutionOutcome(
            handled=True,
            response_text=report.final_text,
            records=filtered,
            total=effective_total,
            module_name=primary_entity.table_name,
            trace=trace,
        )

    def _build_dynamic_analytics(
        self,
        *,
        entity: ErpEntityMetadata,
        records: list[dict[str, Any]],
        total: int,
        chart_type: Literal["pie", "bar", "line"],
    ) -> str:
        # Choose best grouping column automatically from discovered metadata
        group_col: str | None = None
        for col in entity.status_fields + list(entity.enums.keys()):
            if any(rec.get(col) is not None for rec in records):
                group_col = col
                break
        if group_col is None and records:
            for candidate in ("category", "type", "department", "country", "month"):
                if candidate in records[0]:
                    group_col = candidate
                    break

        buckets: dict[str, int] = defaultdict(int)
        for rec in records:
            if group_col:
                raw_val = rec.get(group_col)
                if isinstance(raw_val, dict):
                    label = extract_display_label(raw_val)
                else:
                    label = str(raw_val) if raw_val not in (None, "") else "Unspecified"
            else:
                dt = str(rec.get("createdAt") or rec.get("date") or "")
                label = dt[:7] if len(dt) >= 7 else "All"
            buckets[label] += 1

        ranked = sorted(buckets.items(), key=lambda x: x[1], reverse=True)[:12]
        denom = len(records) or 1
        labels = [k for k, _ in ranked]
        values = [v for _, v in ranked]
        group_label = group_col or "Period"

        lines = [
            f"### {entity.name} Live Analytics (Grouped by `{group_label}`)",
            f"- **Total Records Analyzed:** {_fmt_num(total)}",
            "",
            f"| {group_label} | Count | Share (%) |",
            "| :--- | ---: | ---: |",
        ]
        for k, v in ranked:
            pct = (v / denom) * 100.0
            lines.append(f"| {k} | {v} | {pct:.1f}% |")
        lines.append("")
        lines.append(
            _chart_block(
                chart_type=chart_type,
                title=f"{entity.name} Breakdown by {group_label}",
                labels=labels,
                values=values,
                unit="records",
                summary=(
                    f"Analyzed {total} live {entity.name} records "
                    f"across {len(labels)} {group_label} groups"
                ),
            )
        )
        return "\n".join(lines)

    def _format_entity_hits(self, query: str, hits: list[ResolvedEntityHit]) -> str:
        lines = [f"Found **{len(hits)}** fuzzy/live ERP match(es) for **{query}**:"]
        for idx, hit in enumerate(hits, start=1):
            rec = hit.record
            parts = [
                f"{idx}. **[{hit.entity_name}] {hit.display_name}** (match: {hit.score:.0%})"
            ]
            for extra in ("email", "status", "employeeCode", "country"):
                if rec.get(extra):
                    parts.append(f"{extra}: {rec[extra]}")
            if isinstance(rec.get("department"), dict) and rec["department"].get("name"):
                parts.append(f"Dept: {rec['department']['name']}")
            if isinstance(rec.get("designation"), dict) and rec["designation"].get("name"):
                parts.append(f"Designation: {rec['designation']['name']}")
            lines.append(" | ".join(parts))
        return "\n".join(lines)

    def _format_entity_records(
        self,
        *,
        entity: ErpEntityMetadata,
        records: list[dict[str, Any]],
        total: int,
        endpoint: ErpEndpointMetadata,
        subject: str | None = None,
    ) -> str:
        header = (
            f"### {entity.name} — Live ERP Records (Total: {total})"
            + (f" for **{subject}**" if subject else "")
        )
        lines = [header, f"- **Source API:** `GET {endpoint.path}`", ""]

        # Pick up to 5 informative columns dynamically from record + entity metadata
        first = records[0]
        candidate_cols: list[str] = []
        for k in (
            entity.display_fields
            + entity.status_fields
            + ["id", "date", "fromDate", "toDate", "createdAt", "country", "email"]
        ):
            if k in first and k not in candidate_cols and not k.lower().endswith("password"):
                candidate_cols.append(k)
            if len(candidate_cols) >= 6:
                break
        if not candidate_cols:
            candidate_cols = [
                k for k in list(first.keys())[:6] if not isinstance(first.get(k), list)
            ]

        lines.append("| " + " | ".join(candidate_cols) + " |")
        lines.append("| " + " | ".join(":---" for _ in candidate_cols) + " |")
        for rec in records[:25]:
            row_cells: list[str] = []
            for col in candidate_cols:
                val = rec.get(col)
                if isinstance(val, dict):
                    cell = extract_display_label(val)
                elif val is None or val == "":
                    cell = "—"
                else:
                    cell = str(val).replace("|", "/")[:60]
                row_cells.append(cell)
            lines.append("| " + " | ".join(row_cells) + " |")

        if len(records) > 25:
            lines.append(f"\n_Showing first 25 of {total} total live records._")
        return "\n".join(lines)
