"""Phase 5 — Intelligent Tool Selector: LLM planning, ranking, validation, chaining & retries."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from app.core.logging import get_logger, log_ai_event
from app.llm.models import LLMMessage, LLMRequest
from app.llm.router import LLMRouter
from app.tools.manager import ToolManager
from app.tools.models import ToolMetadata, ToolResponse, ToolResultStatus
from app.tools.permissions import PermissionLevel, ToolExecutionContext

if TYPE_CHECKING:
    from app.erp_engine.metadata_client import ErpMetadataRegistry

logger = get_logger("agricom.ai.tools.selector")


@dataclass(slots=True)
class ToolCandidateScore:
    """Ranked candidate tool or discovered ERP endpoint with confidence score."""

    tool_name: str
    source: str  # "gateway_tool" | "metadata_api"
    confidence: float
    reason: str
    arguments: dict[str, Any] = field(default_factory=dict)
    fallback_tool: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "source": self.source,
            "confidence": round(self.confidence, 3),
            "reason": self.reason,
            "fallback_tool": self.fallback_tool,
        }


@dataclass(slots=True)
class PlannedToolCall:
    """Validated tool invocation node supporting DAG deps, arg chaining, and fallback."""

    tool_name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.85
    fallback_tool: str | None = None
    fallback_arguments: dict[str, Any] = field(default_factory=dict)
    chain_output_key: str | None = None
    max_retries: int = 2
    reason: str = ""
    step_id: str = ""
    depends_on: list[str] = field(default_factory=list)
    arg_mappings: dict[str, str] = field(default_factory=dict)
    condition: str = "always"  # always | if_non_empty | if_parent_ok
    parallel_group: str | None = None
    timeout_seconds: float = 12.0
    requires_approval: bool = False


@dataclass(slots=True)
class ToolExecutionRecord:
    """Execution telemetry + retry/fallback/cache/confidence provenance for observability."""

    tool_name: str
    arguments: dict[str, Any]
    status: str
    attempts: int
    used_fallback: bool
    fallback_from: str | None
    latency_ms: float
    response: ToolResponse
    step_id: str = ""
    source: str = "gateway_tool"
    record_count: int = 0
    confidence: float = 0.0
    cache_hit: bool = False
    error_message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "tool_name": self.tool_name,
            "source": "cache" if self.cache_hit else self.source,
            "status": self.status,
            "confidence": round(self.confidence, 3),
            "record_count": self.record_count,
            "attempts": self.attempts,
            "used_fallback": self.used_fallback,
            "fallback_from": self.fallback_from,
            "cache_hit": self.cache_hit,
            "latency_ms": self.latency_ms,
            "error": self.error_message,
        }


@dataclass(slots=True)
class ToolConfidenceSummary:
    """Aggregate tool execution evidence & confidence before LLM generation."""

    overall_confidence: float
    has_sufficient_evidence: bool
    total_calls: int
    succeeded_calls: int
    failed_calls: int
    total_records: int
    cache_hits: int
    total_latency_ms: float
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall_confidence": round(self.overall_confidence, 3),
            "has_sufficient_evidence": self.has_sufficient_evidence,
            "total_calls": self.total_calls,
            "succeeded_calls": self.succeeded_calls,
            "failed_calls": self.failed_calls,
            "total_records": self.total_records,
            "cache_hits": self.cache_hits,
            "total_latency_ms": round(self.total_latency_ms, 2),
            "errors": list(self.errors),
        }


_FALLBACK_TOOL_MAP: dict[str, str] = {
    "get_shipment": "search_shipments",
    "get_sales_contract": "search_sales_contract",
    "get_purchase_contract": "search_purchase_contract",
    "get_invoice": "search_invoice",
    "get_customer": "search_customer",
    "get_supplier": "search_supplier",
    "get_product": "search_product",
}


class IntelligentToolSelector:
    """Ranks, selects, validates, chains, retries, and falls back across live ERP tools."""

    def __init__(
        self,
        *,
        tool_manager: ToolManager,
        llm_router: LLMRouter | None = None,
        metadata_registry: ErpMetadataRegistry | None = None,
        cache_ttl_seconds: float = 20.0,
    ) -> None:
        self._tools = tool_manager
        self._router = llm_router
        self._registry = metadata_registry
        self._cache_ttl_seconds = cache_ttl_seconds
        self._result_cache: dict[str, tuple[float, ToolResponse]] = {}

    def rank_tools(
        self,
        query: str,
        *,
        extracted_args: dict[str, Any] | None = None,
        limit: int = 5,
        intent: str | None = None,
        memory_module: str | None = None,
        entity_confidence: float = 1.0,
    ) -> list[ToolCandidateScore]:
        """Rank BaseTools + discovered endpoints by intent, confidence, deps, memory & cost."""
        q_lower = query.lower()
        q_tokens = {tok for tok in re.split(r"[^a-z0-9]+", q_lower) if len(tok) >= 3}
        base_args = dict(extracted_args or {})
        asks_forecast_or_analytics = bool(
            re.search(
                r"\b(?:forecast|predict|projection|trend|chart|pie|bar|line|analytics|dashboard|kpi)\b",
                q_lower,
            )
        )
        scored: list[ToolCandidateScore] = []

        for meta in self._tools.list_metadata():
            if meta.is_mock:
                continue
            score, matched_terms = self._score_gateway_tool(meta, q_lower, q_tokens)
            # Suppress forecast/analytics/report tools on operational queries unless asked
            is_report_tool = (
                "forecast" in meta.name
                or "predict" in meta.name
                or "report" in meta.category
                or meta.name == "dashboard_summary"
            )
            if is_report_tool and not asks_forecast_or_analytics:
                score -= 0.45
            # Intent + Memory module affinity + bespoke-tool cost preference
            if intent and intent.replace("_", " ").split()[0] in meta.name:
                score += 0.10
            if memory_module and memory_module.rstrip("s") in meta.category:
                score += 0.08
            if meta.source == "metadata_api":
                score -= 0.12  # Prefer curated low-cost gateway tools when confidence ties
            score = round(min(0.99, score * max(0.7, min(1.0, entity_confidence))), 3)
            if score > 0.15:
                inferred = self._filter_args_for_schema(meta, base_args, query)
                scored.append(
                    ToolCandidateScore(
                        tool_name=meta.name,
                        source=meta.source,
                        confidence=score,
                        reason=f"Matched {', '.join(matched_terms) or meta.category}",
                        arguments=inferred,
                        fallback_tool=_FALLBACK_TOOL_MAP.get(meta.name),
                    )
                )

        if self._registry is not None and self._registry.is_loaded:
            existing_names = {s.tool_name for s in scored}
            for ent in self._registry.match_entities_from_text(query):
                ep = self._registry.select_list_endpoint(ent.name)
                if ep is not None:
                    dyn_key = f"nestjs:{ep.path}"
                    if dyn_key not in existing_names:
                        scored.append(
                            ToolCandidateScore(
                                tool_name=dyn_key,
                                source="metadata_api",
                                confidence=0.78,
                                reason=f"Auto-discovered entity {ent.name} -> GET {ep.path}",
                                arguments={},
                            )
                        )

        scored.sort(key=lambda item: item.confidence, reverse=True)
        return scored[: max(1, limit)]

    def _score_gateway_tool(
        self,
        meta: ToolMetadata,
        q_lower: str,
        q_tokens: set[str],
    ) -> tuple[float, list[str]]:
        name_tokens = {
            tok for tok in re.split(r"[^a-z0-9]+", meta.name.lower()) if len(tok) >= 3
        }
        cat_tokens = {
            tok for tok in re.split(r"[^a-z0-9]+", meta.category.lower()) if len(tok) >= 3
        }
        desc_tokens = {
            tok for tok in re.split(r"[^a-z0-9]+", meta.description.lower()) if len(tok) >= 3
        }
        hits: list[str] = []
        score = 0.0

        cat_overlap = q_tokens & cat_tokens
        if cat_overlap:
            score += 0.45
            hits.extend(sorted(cat_overlap))
        # Reward exact multi-token overlap against tool name + stem matching
        name_stems = {nt.rstrip("s") for nt in name_tokens}
        stem_hits = 0
        for qt in q_tokens:
            stem = qt.rstrip("s")
            if len(stem) >= 4 and any(stem in nt or stem in meta.category for nt in name_tokens):
                stem_hits += 1
                if qt not in hits:
                    hits.append(qt)
        if stem_hits:
            score += min(0.45, 0.25 + 0.12 * (stem_hits - 1))

        # Penalize conflicting domain subtype ("sales" vs "purchase")
        if "sales" in q_tokens and "purchase" in name_stems and "purchase" not in q_tokens:
            score -= 0.25
        if "purchase" in q_tokens and "sales" in name_stems and "sales" not in q_tokens:
            score -= 0.25

        desc_overlap = q_tokens & desc_tokens
        if desc_overlap:
            score += min(0.25, 0.08 * len(desc_overlap))

        # Action preference ("open REF/ID" -> get_*, "show/find/list" -> search_*)
        if meta.name.startswith("get_") and re.search(
            r"\b(?:open|get|detail|details|profile)\b|\b(?:ref|sc|pc|inv)-\d+", q_lower
        ):
            score += 0.15
        elif meta.name.startswith("search_") and re.search(
            r"\b(?:show|search|find|list|filter|all|pending|executed|active)\b", q_lower
        ):
            score += 0.12
        elif meta.name == "dashboard_summary" and "dashboard" in q_lower:
            score += 0.55

        return min(0.99, round(score, 3)), hits

    def _filter_args_for_schema(
        self,
        meta: ToolMetadata,
        candidate_args: dict[str, Any],
        query: str,
    ) -> dict[str, Any]:
        props = set((meta.input_schema or {}).get("properties", {}).keys())
        filtered: dict[str, Any] = {
            k: v for k, v in candidate_args.items() if k in props and v is not None
        }
        if "query" in props and "query" not in filtered and not filtered:
            # Extract quoted or keyword search text if applicable
            m = re.search(r'"([^"]{2,60})"', query)
            if m:
                filtered["query"] = m.group(1)
        return filtered

    def validate_arguments(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> tuple[bool, dict[str, Any], str | None]:
        """Validate tool input parameters eagerly using the tool's Pydantic input schema."""
        if not self._tools.registry.has(tool_name):
            return False, {}, f"Tool '{tool_name}' is not registered."
        tool = self._tools.registry.get(tool_name)
        try:
            validated = tool.validate_input(arguments)
            return True, validated.model_dump(exclude_none=True), None
        except ValidationError as exc:
            return False, {}, str(exc)

    async def plan_chain_with_llm(
        self,
        query: str,
        *,
        extracted_args: dict[str, Any] | None = None,
        allow_llm: bool = True,
    ) -> tuple[list[PlannedToolCall], list[ToolCandidateScore]]:
        """Plan single or chained tool calls using metadata ranking + optional LLM JSON planner."""
        ranked = self.rank_tools(query, extracted_args=extracted_args, limit=6)
        top_gateway = [c for c in ranked if c.source == "gateway_tool"]

        if allow_llm and self._router is not None and top_gateway:
            try:
                catalog_brief = [
                    {
                        "name": c.tool_name,
                        "args": list(
                            (
                                self._tools.registry.get(c.tool_name)
                                .get_metadata()
                                .input_schema
                                or {}
                            )
                            .get("properties", {})
                            .keys()
                        ),
                    }
                    for c in top_gateway[:5]
                ]
                prompt = (
                    "Select optimal ERP tool chain from TOOL_CATALOG as strict JSON array.\n"
                    'Format: [{"tool_name": str, "arguments": {}, "confidence": 0.9, '
                    '"fallback_tool": str|null, "reason": str}]\n'
                    f"TOOL_CATALOG: {json.dumps(catalog_brief)}\n"
                    f"USER_QUERY: {query}\n"
                    f"EXTRACTED_HINTS: {json.dumps(extracted_args or {}, default=str)}"
                )
                req = LLMRequest(
                    messages=[LLMMessage(role="user", content=prompt)],
                    task="reasoning",
                    temperature=0.0,
                    max_tokens=400,
                    json_mode=True,
                )
                gen = await asyncio.wait_for(self._router.generate(req), timeout=6.0)
                parsed_calls = self._parse_llm_tool_plan(gen.text)
                if parsed_calls:
                    log_ai_event(
                        event_name="tools.llm_plan.selected",
                        category="tool_selector",
                        status="ok",
                        metadata={
                            "query": query[:120],
                            "planned_tools": [p.tool_name for p in parsed_calls],
                        },
                    )
                    return parsed_calls, ranked
            except Exception as exc:
                logger.debug("llm_tool_plan_fallback", error=type(exc).__name__)

        planned: list[PlannedToolCall] = []
        if top_gateway:
            best = top_gateway[0]
            ok, valid_args, _ = self.validate_arguments(best.tool_name, best.arguments)
            planned.append(
                PlannedToolCall(
                    tool_name=best.tool_name,
                    arguments=valid_args if ok else {},
                    confidence=best.confidence,
                    fallback_tool=best.fallback_tool,
                    reason=best.reason,
                )
            )
        return planned, ranked

    def _parse_llm_tool_plan(self, raw_text: str) -> list[PlannedToolCall]:
        cleaned = raw_text.strip()
        fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
        if fence:
            cleaned = fence.group(1).strip()
        data = json.loads(cleaned)
        if isinstance(data, dict) and isinstance(data.get("steps"), list):
            data = data["steps"]
        if not isinstance(data, list):
            return []

        calls: list[PlannedToolCall] = []
        for idx, entry in enumerate(data[:6], start=1):
            if not isinstance(entry, dict):
                continue
            name = str(entry.get("tool_name") or "").strip()
            if not name or not self._tools.registry.has(name):
                continue
            args = entry.get("arguments") if isinstance(entry.get("arguments"), dict) else {}
            ok, valid_args, _ = self.validate_arguments(name, args)
            if not ok and not entry.get("arg_mappings"):
                continue
            tool_obj = self._tools.registry.get(name)
            fb_raw = entry.get("fallback_tool")
            fb = str(fb_raw).strip() if fb_raw and self._tools.registry.has(str(fb_raw)) else None
            deps = entry.get("depends_on") if isinstance(entry.get("depends_on"), list) else []
            arg_maps = (
                entry.get("arg_mappings") if isinstance(entry.get("arg_mappings"), dict) else {}
            )
            calls.append(
                PlannedToolCall(
                    step_id=str(entry.get("step_id") or f"step_{idx}"),
                    tool_name=name,
                    arguments=valid_args if ok else dict(args),
                    confidence=float(entry.get("confidence") or 0.8),
                    fallback_tool=fb or _FALLBACK_TOOL_MAP.get(name),
                    reason=str(entry.get("reason") or "LLM tool planner"),
                    depends_on=[str(d) for d in deps],
                    arg_mappings={str(k): str(v) for k, v in arg_maps.items()},
                    condition=str(entry.get("condition") or "always"),
                    parallel_group=(
                        str(entry["parallel_group"]) if entry.get("parallel_group") else None
                    ),
                    requires_approval=bool(getattr(tool_obj, "requires_approval", False)),
                )
            )
        return calls

    def _is_read_cacheable(self, tool_name: str) -> bool:
        if not self._tools.registry.has(tool_name):
            return False
        tool = self._tools.registry.get(tool_name)
        return tool.permission_level == PermissionLevel.READ

    @staticmethod
    def _build_cache_key(
        tool_name: str, arguments: dict[str, Any], context: ToolExecutionContext
    ) -> str:
        payload = {
            "tool": tool_name,
            "args": arguments,
            "company_id": context.company_id,
            "role": context.role_name,
        }
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()
        return digest

    def clear_cache(self) -> None:
        self._result_cache.clear()

    @staticmethod
    def _count_records(resp: ToolResponse) -> int:
        if resp.status != ToolResultStatus.SUCCESS or resp.data is None:
            return 0
        if isinstance(resp.data, dict):
            if isinstance(resp.data.get("items"), list):
                return len(resp.data["items"])
            if "total" in resp.data and isinstance(resp.data["total"], int):
                return resp.data["total"]
            return 1 if resp.data else 0
        if isinstance(resp.data, list):
            return len(resp.data)
        return 1

    def _record_source(self, tool_name: str) -> str:
        if self._tools.registry.has(tool_name):
            meta = self._tools.registry.get(tool_name).get_metadata()
            return meta.source
        return "gateway_tool"

    async def execute_with_retry_and_fallback(
        self,
        call: PlannedToolCall,
        *,
        context: ToolExecutionContext,
        use_cache: bool = True,
    ) -> ToolExecutionRecord:
        """Execute a validated tool call with short-TTL cache, timeout, retries & fallback."""
        started = time.perf_counter()

        # Check short-TTL read cache to avoid duplicate ERP round-trips
        if use_cache and self._cache_ttl_seconds > 0 and self._is_read_cacheable(call.tool_name):
            ckey = self._build_cache_key(call.tool_name, call.arguments, context)
            cached = self._result_cache.get(ckey)
            if cached is not None and (time.monotonic() - cached[0]) <= self._cache_ttl_seconds:
                ms = round((time.perf_counter() - started) * 1000, 2)
                cached_resp = cached[1]
                return ToolExecutionRecord(
                    step_id=call.step_id,
                    tool_name=call.tool_name,
                    arguments=call.arguments,
                    status=cached_resp.status.value,
                    attempts=0,
                    used_fallback=False,
                    fallback_from=None,
                    latency_ms=ms,
                    response=cached_resp,
                    source="cache",
                    record_count=self._count_records(cached_resp),
                    confidence=call.confidence,
                    cache_hit=True,
                )

        attempts = 0
        last_resp: ToolResponse | None = None

        for attempt in range(max(1, call.max_retries)):
            attempts += 1
            try:
                resp = await asyncio.wait_for(
                    self._tools.execute_tool(
                        call.tool_name,
                        call.arguments,
                        context=context,
                    ),
                    timeout=call.timeout_seconds,
                )
            except TimeoutError:
                resp = ToolResponse.timeout_error(
                    tool_name=call.tool_name,
                    message=f"Tool '{call.tool_name}' exceeded {call.timeout_seconds}s timeout.",
                    correlation_id=context.correlation_id,
                )
            last_resp = resp
            if resp.status == ToolResultStatus.SUCCESS:
                ms = round((time.perf_counter() - started) * 1000, 2)
                rec_cnt = self._count_records(resp)
                if (
                    use_cache
                    and self._cache_ttl_seconds > 0
                    and self._is_read_cacheable(call.tool_name)
                ):
                    ckey = self._build_cache_key(call.tool_name, call.arguments, context)
                    self._result_cache[ckey] = (time.monotonic(), resp)
                return ToolExecutionRecord(
                    step_id=call.step_id,
                    tool_name=call.tool_name,
                    arguments=call.arguments,
                    status=resp.status.value,
                    attempts=attempts,
                    used_fallback=False,
                    fallback_from=None,
                    latency_ms=ms,
                    response=resp,
                    source=self._record_source(call.tool_name),
                    record_count=rec_cnt,
                    confidence=call.confidence if rec_cnt > 0 else round(call.confidence * 0.7, 3),
                )
            if resp.status in {
                ToolResultStatus.AUTHORIZATION_ERROR,
                ToolResultStatus.VALIDATION_ERROR,
            }:
                break
            if attempt + 1 < call.max_retries:
                await asyncio.sleep(0.05 * (attempt + 1))

        # Automatic fallback tool execution when primary fails or is unavailable
        if call.fallback_tool and self._tools.registry.has(call.fallback_tool):
            attempts += 1
            fb_args = call.fallback_arguments or call.arguments
            ok_fb, valid_fb_args, _ = self.validate_arguments(call.fallback_tool, fb_args)
            try:
                fb_resp = await asyncio.wait_for(
                    self._tools.execute_tool(
                        call.fallback_tool,
                        valid_fb_args if ok_fb else {},
                        context=context,
                    ),
                    timeout=call.timeout_seconds,
                )
            except TimeoutError:
                fb_resp = ToolResponse.timeout_error(
                    tool_name=call.fallback_tool,
                    message=f"Fallback tool '{call.fallback_tool}' timed out.",
                    correlation_id=context.correlation_id,
                )
            ms = round((time.perf_counter() - started) * 1000, 2)
            log_ai_event(
                event_name="tools.fallback.triggered",
                category="tool_selector",
                status="ok" if fb_resp.status == ToolResultStatus.SUCCESS else "error",
                duration_ms=ms,
                metadata={
                    "primary_tool": call.tool_name,
                    "fallback_tool": call.fallback_tool,
                    "attempts": attempts,
                },
            )
            fb_cnt = self._count_records(fb_resp)
            err_msg = fb_resp.error.message if fb_resp.error else None
            return ToolExecutionRecord(
                step_id=call.step_id,
                tool_name=call.fallback_tool,
                arguments=valid_fb_args if ok_fb else {},
                status=fb_resp.status.value,
                attempts=attempts,
                used_fallback=True,
                fallback_from=call.tool_name,
                latency_ms=ms,
                response=fb_resp,
                source=self._record_source(call.fallback_tool),
                record_count=fb_cnt,
                confidence=round(call.confidence * 0.85, 3)
                if fb_resp.status == ToolResultStatus.SUCCESS
                else 0.0,
                error_message=err_msg,
            )

        assert last_resp is not None
        ms = round((time.perf_counter() - started) * 1000, 2)
        err_msg = last_resp.error.message if last_resp.error else None
        return ToolExecutionRecord(
            step_id=call.step_id,
            tool_name=call.tool_name,
            arguments=call.arguments,
            status=last_resp.status.value,
            attempts=attempts,
            used_fallback=False,
            fallback_from=None,
            latency_ms=ms,
            response=last_resp,
            source=self._record_source(call.tool_name),
            record_count=0,
            confidence=0.0,
            error_message=err_msg,
        )

    async def execute_parallel(
        self,
        calls: list[PlannedToolCall],
        *,
        context: ToolExecutionContext,
        use_cache: bool = True,
    ) -> list[ToolExecutionRecord]:
        """Run independent tool calls concurrently via asyncio.gather."""
        if not calls:
            return []
        tasks = [
            self.execute_with_retry_and_fallback(c, context=context, use_cache=use_cache)
            for c in calls
        ]
        return list(await asyncio.gather(*tasks))

    @staticmethod
    def _extract_path_value(payload: Any, dotted_path: str) -> Any:
        """Resolve dotted or indexed JSON paths like 'items[0].salesContractId'."""
        curr = payload
        for part in dotted_path.split("."):
            if curr is None:
                return None
            m_idx = re.match(r"^([a-zA-Z0-9_]+)\[(\d+)\]$", part)
            if m_idx:
                key, idx = m_idx.group(1), int(m_idx.group(2))
                if isinstance(curr, dict):
                    seq = curr.get(key)
                    curr = seq[idx] if isinstance(seq, list) and idx < len(seq) else None
                else:
                    return None
            elif isinstance(curr, dict):
                curr = curr.get(part)
            elif isinstance(curr, list) and part.isdigit() and int(part) < len(curr):
                curr = curr[int(part)]
            else:
                return None
        return curr

    @classmethod
    def _resolve_arg_mappings(
        cls,
        call: PlannedToolCall,
        completed_by_step: dict[str, ToolExecutionRecord],
    ) -> tuple[PlannedToolCall, bool]:
        """Inject upstream step output fields into dependent child tool arguments."""
        if call.condition in {"if_parent_ok", "if_non_empty"} and call.depends_on:
            for dep_id in call.depends_on:
                dep_rec = completed_by_step.get(dep_id)
                if dep_rec is None or dep_rec.status != ToolResultStatus.SUCCESS.value:
                    return call, False
                if call.condition == "if_non_empty" and dep_rec.record_count == 0:
                    return call, False

        if not call.arg_mappings:
            return call, True

        resolved_args = dict(call.arguments)
        for target_arg, expr in call.arg_mappings.items():
            raw_expr = expr.strip()
            if raw_expr.startswith("{{") and raw_expr.endswith("}}"):
                raw_expr = raw_expr[2:-2].strip()
            elif raw_expr.startswith("$"):
                raw_expr = raw_expr[1:].strip()

            if "." not in raw_expr:
                continue
            step_key, field_path = raw_expr.split(".", 1)
            upstream = completed_by_step.get(step_key)
            if upstream is None or upstream.response.data is None:
                return call, False
            val = cls._extract_path_value(upstream.response.data, field_path)
            if val is None and isinstance(upstream.response.data, dict):
                # Convenience fallback: if single record is nested under 'shipment'/'contract'/etc.
                for sub in upstream.response.data.values():
                    if isinstance(sub, (dict, list)):
                        val = cls._extract_path_value(sub, field_path)
                        if val is not None:
                            break
            if val is None:
                return call, False
            resolved_args[target_arg] = val

        updated = PlannedToolCall(
            step_id=call.step_id,
            tool_name=call.tool_name,
            arguments=resolved_args,
            confidence=call.confidence,
            fallback_tool=call.fallback_tool,
            fallback_arguments=call.fallback_arguments,
            chain_output_key=call.chain_output_key,
            max_retries=call.max_retries,
            reason=call.reason,
            depends_on=list(call.depends_on),
            arg_mappings={},
            condition=call.condition,
            parallel_group=call.parallel_group,
            timeout_seconds=call.timeout_seconds,
            requires_approval=call.requires_approval,
        )
        return updated, True

    @staticmethod
    def summarize_confidence(records: list[ToolExecutionRecord]) -> ToolConfidenceSummary:
        if not records:
            return ToolConfidenceSummary(
                overall_confidence=0.0,
                has_sufficient_evidence=False,
                total_calls=0,
                succeeded_calls=0,
                failed_calls=0,
                total_records=0,
                cache_hits=0,
                total_latency_ms=0.0,
                errors=[],
            )
        succeeded = [r for r in records if r.status == ToolResultStatus.SUCCESS.value]
        errors = [
            f"{r.tool_name}: {r.error_message}"
            for r in records
            if r.status != ToolResultStatus.SUCCESS.value and r.error_message
        ]
        total_rec = sum(r.record_count for r in succeeded)
        avg_conf = sum(r.confidence for r in succeeded) / len(records)
        cache_hits = sum(1 for r in records if r.cache_hit)
        total_ms = sum(r.latency_ms for r in records)
        return ToolConfidenceSummary(
            overall_confidence=round(avg_conf, 3),
            has_sufficient_evidence=bool(succeeded and (total_rec > 0 or avg_conf >= 0.6)),
            total_calls=len(records),
            succeeded_calls=len(succeeded),
            failed_calls=len(records) - len(succeeded),
            total_records=total_rec,
            cache_hits=cache_hits,
            total_latency_ms=round(total_ms, 2),
            errors=errors,
        )

    async def execute_plan_dag(
        self,
        calls: list[PlannedToolCall],
        *,
        context: ToolExecutionContext,
        use_cache: bool = True,
    ) -> tuple[list[ToolExecutionRecord], ToolConfidenceSummary]:
        """Execute a DAG of sequential, parallel fan-out, dependent & conditional tools."""
        if not calls:
            return [], self.summarize_confidence([])

        pending: dict[str, PlannedToolCall] = {}
        for idx, c in enumerate(calls, start=1):
            sid = c.step_id or f"step_{idx}"
            if not c.step_id:
                c = PlannedToolCall(
                    step_id=sid,
                    tool_name=c.tool_name,
                    arguments=c.arguments,
                    confidence=c.confidence,
                    fallback_tool=c.fallback_tool,
                    fallback_arguments=c.fallback_arguments,
                    chain_output_key=c.chain_output_key,
                    max_retries=c.max_retries,
                    reason=c.reason,
                    depends_on=list(c.depends_on),
                    arg_mappings=dict(c.arg_mappings),
                    condition=c.condition,
                    parallel_group=c.parallel_group,
                    timeout_seconds=c.timeout_seconds,
                    requires_approval=c.requires_approval,
                )
            pending[sid] = c

        completed: dict[str, ToolExecutionRecord] = {}
        ordered_results: list[ToolExecutionRecord] = []
        max_waves = len(pending) + 2

        for _wave in range(max_waves):
            if not pending:
                break
            ready_ids = [
                sid
                for sid, call in pending.items()
                if all(dep in completed for dep in call.depends_on)
            ]
            if not ready_ids:
                # Cycle or unresolved dependency safety valve
                logger.warning("tool_dag_unresolved_dependencies", remaining=list(pending.keys()))
                break

            runnable: list[PlannedToolCall] = []
            for sid in ready_ids:
                raw_call = pending.pop(sid)
                resolved_call, should_run = self._resolve_arg_mappings(raw_call, completed)
                if should_run:
                    runnable.append(resolved_call)
                else:
                    skipped_resp = ToolResponse.fail(
                        tool_name=raw_call.tool_name,
                        code="DEPENDENCY_CONDITION_NOT_MET",
                        message=(
                            f"Skipped '{raw_call.tool_name}' because parent data was unavailable."
                        ),
                        correlation_id=context.correlation_id,
                    )
                    skipped_rec = ToolExecutionRecord(
                        step_id=sid,
                        tool_name=raw_call.tool_name,
                        arguments=raw_call.arguments,
                        status=skipped_resp.status.value,
                        attempts=0,
                        used_fallback=False,
                        fallback_from=None,
                        latency_ms=0.0,
                        response=skipped_resp,
                        source=self._record_source(raw_call.tool_name),
                        record_count=0,
                        confidence=0.0,
                        error_message=skipped_resp.error.message if skipped_resp.error else None,
                    )
                    completed[sid] = skipped_rec
                    ordered_results.append(skipped_rec)

            if runnable:
                wave_records = await self.execute_parallel(
                    runnable, context=context, use_cache=use_cache
                )
                for rec in wave_records:
                    completed[rec.step_id] = rec
                    ordered_results.append(rec)

        return ordered_results, self.summarize_confidence(ordered_results)

    def build_dynamic_dag_plan(
        self,
        query: str,
        *,
        extracted_args: dict[str, Any] | None = None,
        limit: int = 5,
    ) -> list[PlannedToolCall]:
        """Synthesize parallel/dependent tool plans from ToolRegistry + Metadata Graph."""
        ranked = self.rank_tools(query, extracted_args=extracted_args, limit=limit)
        if not ranked:
            return []

        plan: list[PlannedToolCall] = []
        callable_candidates = [
            c for c in ranked if self._tools.registry.has(c.tool_name)
        ]
        if not callable_candidates:
            return []

        primary = callable_candidates[0]
        ok_p, valid_p, _ = self.validate_arguments(primary.tool_name, primary.arguments)
        primary_tool = self._tools.registry.get(primary.tool_name)
        root_call = PlannedToolCall(
            step_id="step_1",
            tool_name=primary.tool_name,
            arguments=valid_p if ok_p else primary.arguments,
            confidence=primary.confidence,
            fallback_tool=primary.fallback_tool,
            reason=primary.reason,
            requires_approval=bool(getattr(primary_tool, "requires_approval", False)),
        )
        plan.append(root_call)

        # If query references multiple distinct ERP categories/actions (fan-out or dependent hop)
        q_lower = query.lower()
        seen_cats = {primary_tool.category}
        if re.search(r"\b(?:and|compare|vs|with|linked|related|overview|dashboard)\b", q_lower):
            step_num = 2
            for cand in callable_candidates[1:4]:
                if cand.confidence < 0.35:
                    continue
                t_obj = self._tools.registry.get(cand.tool_name)
                if t_obj.category in seen_cats:
                    continue
                seen_cats.add(t_obj.category)
                ok_c, valid_c, _ = self.validate_arguments(cand.tool_name, cand.arguments)
                plan.append(
                    PlannedToolCall(
                        step_id=f"step_{step_num}",
                        tool_name=cand.tool_name,
                        arguments=valid_c if ok_c else cand.arguments,
                        confidence=cand.confidence,
                        fallback_tool=cand.fallback_tool,
                        parallel_group="fan_out_related",
                        reason=cand.reason,
                        requires_approval=bool(getattr(t_obj, "requires_approval", False)),
                    )
                )
                step_num += 1
        return plan

    @staticmethod
    def build_grounded_context_bundle(
        *,
        query: str,
        memory: Any | None = None,
        rag_context: str = "",
        rag_citations: list[dict[str, Any]] | None = None,
        entities_used: list[str] | None = None,
        relationships_traversed: list[str] | None = None,
        tool_records: list[ToolExecutionRecord] | None = None,
        confidence_summary: ToolConfidenceSummary | None = None,
        live_records: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Assemble unified context before any Reasoning/LLM call (no manual prompt stringing)."""
        memory_ctx: dict[str, Any] = {}
        if memory is not None:
            memory_ctx = {
                "last_module": getattr(memory, "last_module", None),
                "last_ref": getattr(memory, "last_ref", None),
                "last_customer": getattr(memory, "last_customer", None),
                "last_supplier": getattr(memory, "last_supplier", None),
                "last_destination": getattr(memory, "last_destination", None),
                "last_filters": getattr(memory, "last_filters", {}),
                "recent_searches_count": len(getattr(memory, "last_searches", []) or []),
            }
            memory_ctx = {k: v for k, v in memory_ctx.items() if v}

        return {
            "query": query,
            "memory_context": memory_ctx,
            "entities_used": list(entities_used or []),
            "relationships_traversed": list(relationships_traversed or []),
            "rag_context": rag_context,
            "rag_citations": list(rag_citations or []),
            "tool_executions": [r.to_dict() for r in (tool_records or [])],
            "confidence": confidence_summary.to_dict() if confidence_summary else None,
            "live_records_count": len(live_records or []),
            "live_records_preview": list((live_records or [])[:25]),
        }
