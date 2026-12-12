"""Shared NestJS-backed BaseTool helpers and response normalizers (no direct DB access)."""

from __future__ import annotations

from abc import ABC
from typing import Any

from pydantic import BaseModel

from app.services.nestjs_client import NestJsClient
from app.tools.base import BaseTool
from app.tools.permissions import ToolExecutionContext


class NestJsApiTool[InputT: BaseModel, OutputT: BaseModel](BaseTool[InputT, OutputT], ABC):
    """Base helper injecting NestJsClient and forwarding correlation/tenant headers."""

    is_mock: bool = False

    def __init__(
        self,
        *,
        nestjs_client: NestJsClient,
        timeout_seconds: float = 15.0,
    ) -> None:
        super().__init__(timeout_seconds=timeout_seconds)
        self._nestjs = nestjs_client

    async def _erp_get(
        self,
        path: str,
        context: ToolExecutionContext,
        *,
        params: dict[str, Any] | None = None,
    ) -> Any:
        return await self._nestjs.get(
            path,
            params=params,
            request_id=context.correlation_id,
            correlation_id=context.correlation_id,
            company_id=context.company_id,
            user_id=context.user_id,
            user_role=context.role_name,
            bearer_token=context.bearer_token,
            ai_tool=self.name,
            timeout_seconds=self.timeout_seconds,
        )

    @staticmethod
    def normalize_list_response(raw: Any) -> tuple[list[dict[str, Any]], int, dict[str, Any]]:
        """Normalize NestJS list envelopes ({data/items/rows, total/count, page, limit})."""
        if isinstance(raw, list):
            items = [item for item in raw if isinstance(item, dict)]
            return items, len(items), {}
        if not isinstance(raw, dict):
            return [], 0, {}

        candidates = raw.get("data")
        if not isinstance(candidates, list):
            candidates = raw.get("items")
        if not isinstance(candidates, list):
            candidates = raw.get("rows")
        if not isinstance(candidates, list):
            candidates = raw.get("records")
        items = [item for item in (candidates or []) if isinstance(item, dict)]

        pagination = raw.get("pagination") if isinstance(raw.get("pagination"), dict) else {}
        meta_obj = raw.get("meta") if isinstance(raw.get("meta"), dict) else {}
        total_raw = (
            raw.get("total")
            if raw.get("total") is not None
            else raw.get("count")
            if raw.get("count") is not None
            else pagination.get("total")
            if pagination.get("total") is not None
            else meta_obj.get("total")
        )
        total = int(total_raw) if isinstance(total_raw, (int, float)) else len(items)
        meta: dict[str, Any] = {}
        for key in ("page", "limit", "totalPages"):
            if key in raw:
                meta[key] = raw[key]
            elif key in pagination:
                meta[key] = pagination[key]
        return items, total, meta

    @staticmethod
    def normalize_single_response(raw: Any) -> dict[str, Any]:
        """Normalize single-record NestJS responses ({data: {...}} or direct dict)."""
        if isinstance(raw, dict):
            if isinstance(raw.get("data"), dict) and len(raw) <= 3:
                return raw["data"]
            return raw
        return {"raw": raw}

    @staticmethod
    async def fetch_all_pages(
        nestjs: NestJsClient,
        path: str,
        context: ToolExecutionContext,
        *,
        params: dict[str, Any] | None = None,
        page_size: int = 100,
        max_pages: int = 50,
        ai_tool: str = "full_fetch",
    ) -> tuple[list[dict[str, Any]], int, int]:
        """Retrieve complete dataset across paginated NestJS endpoints until total is reached."""
        base_params = dict(params or {})
        base_params.setdefault("limit", page_size)
        all_items: list[dict[str, Any]] = []
        reported_total = 0
        pages_fetched = 0

        for page in range(1, max_pages + 1):
            req_params = {**base_params, "page": page}
            raw = await nestjs.get(
                path,
                params=req_params,
                request_id=context.correlation_id,
                correlation_id=context.correlation_id,
                company_id=context.company_id,
                user_id=context.user_id,
                user_role=context.role_name,
                bearer_token=context.bearer_token,
                ai_tool=ai_tool,
            )
            pages_fetched += 1
            items, total, _ = NestJsApiTool.normalize_list_response(raw)
            if total > reported_total:
                reported_total = total
            if not items:
                break
            all_items.extend(items)
            effective_total = reported_total or len(all_items)
            if len(all_items) >= effective_total or len(items) < int(req_params["limit"]):
                break

        return all_items, (reported_total or len(all_items)), pages_fetched
