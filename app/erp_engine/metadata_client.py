"""Dynamic ERP Metadata Registry & Relationship Graph powered by NestJS discovery."""

from __future__ import annotations

import re
import time
from collections import defaultdict, deque
from typing import Any

from app.core.logging import get_logger
from app.erp_engine.models import (
    ErpColumn,
    ErpEndpointMetadata,
    ErpEntityMetadata,
    ErpMetadataGraph,
    ErpRelationship,
)
from app.services.nestjs_client import NestJsClient
from app.tools.permissions import ToolExecutionContext

logger = get_logger("agricom.ai.erp_metadata")


def _norm_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _singularize(word: str) -> str:
    w = word.lower().strip()
    if w.endswith("ies") and len(w) > 4:
        return f"{w[:-3]}y"
    if w.endswith("ses") and len(w) > 4:
        return w[:-2]
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        return w[:-1]
    return w


def _split_camel_snake(name: str) -> list[str]:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name).replace("_", " ").replace("-", " ")
    return [tok.lower() for tok in spaced.split() if tok]


class ErpMetadataRegistry:
    """Fetches, caches, auto-refreshes, and indexes the live NestJS ERP knowledge graph."""

    def __init__(
        self,
        nestjs_client: NestJsClient,
        *,
        refresh_ttl_seconds: float = 60.0,
    ) -> None:
        self._nestjs = nestjs_client
        self._ttl = refresh_ttl_seconds
        self._graph = ErpMetadataGraph()
        self._last_checked_monotonic: float = 0.0
        self._failure_backoff_until: float = 0.0
        self._entities_by_token: dict[str, list[str]] = defaultdict(list)
        self._endpoints_by_entity: dict[str, list[ErpEndpointMetadata]] = defaultdict(list)
        self._adjacency: dict[str, list[tuple[str, ErpRelationship]]] = defaultdict(list)
        self._refresh_hooks: list[Any] = []

    def register_refresh_hook(self, callback: Any) -> None:
        """Register callback invoked automatically after metadata snapshot reloads."""
        if callback not in self._refresh_hooks:
            self._refresh_hooks.append(callback)

    @property
    def graph(self) -> ErpMetadataGraph:
        return self._graph

    @property
    def is_loaded(self) -> bool:
        return bool(self._graph.entities or self._graph.endpoints)

    def get_entity(self, name: str | None) -> ErpEntityMetadata | None:
        if not name:
            return None
        if name in self._graph.entities:
            return self._graph.entities[name]
        mapped_list = self._entities_by_token.get(_norm_key(name))
        if mapped_list:
            return self._graph.entities.get(mapped_list[0])
        return None

    async def ensure_loaded(
        self,
        context: ToolExecutionContext | None = None,
        *,
        force: bool = False,
    ) -> ErpMetadataGraph:
        if force or not self.is_loaded:
            await self.refresh(context=context, force_backend=force)
        else:
            await self.refresh_if_stale(context=context)
        return self._graph

    async def refresh_if_stale(self, context: ToolExecutionContext | None = None) -> bool:
        now = time.monotonic()
        if now < self._failure_backoff_until:
            return False
        if self.is_loaded and (now - self._last_checked_monotonic) < self._ttl:
            return False
        self._last_checked_monotonic = now

        try:
            ver_raw = await self._nestjs.get(
                "/internal/ai/metadata/version",
                request_id=context.correlation_id if context else None,
                company_id=context.company_id if context else None,
                user_id=context.user_id if context else None,
                user_role=context.role_name if context else "super_admin",
                bearer_token=context.bearer_token if context else None,
                ai_tool="metadata:version",
                timeout_seconds=2.5,
            )
            remote_ver = (
                str(ver_raw.get("version") or "") if isinstance(ver_raw, dict) else ""
            )
            if remote_ver and remote_ver == self._graph.version and self.is_loaded:
                return False
        except Exception as exc:
            self._failure_backoff_until = now + 30.0
            logger.debug("metadata_version_probe_skipped", error=type(exc).__name__)
            if self.is_loaded:
                return False

        return await self.refresh(context=context, force_backend=False)

    async def refresh(
        self,
        *,
        context: ToolExecutionContext | None = None,
        force_backend: bool = False,
    ) -> bool:
        now = time.monotonic()
        if not force_backend and now < self._failure_backoff_until:
            return False
        try:
            raw = await self._nestjs.get(
                "/internal/ai/metadata",
                params={"refresh": "true"} if force_backend else None,
                request_id=context.correlation_id if context else None,
                company_id=context.company_id if context else None,
                user_id=context.user_id if context else None,
                user_role=context.role_name if context else "super_admin",
                bearer_token=context.bearer_token if context else None,
                ai_tool="metadata:snapshot",
                timeout_seconds=3.0,
            )
            if isinstance(raw, dict) and ("entities" in raw or "endpoints" in raw):
                self.load_from_snapshot_dict(raw)
                self._last_checked_monotonic = time.monotonic()
                self._failure_backoff_until = 0.0
                logger.info(
                    "erp_metadata_loaded",
                    version=self._graph.version[:12],
                    entities=len(self._graph.entities),
                    endpoints=len(self._graph.endpoints),
                    relationships=len(self._graph.relationships),
                )
                return True
        except Exception as exc:
            self._failure_backoff_until = time.monotonic() + 30.0
            logger.warning("erp_metadata_load_failed", error=str(exc))
        return False

    def load_from_snapshot_dict(self, raw: dict[str, Any]) -> None:
        entities: dict[str, ErpEntityMetadata] = {}
        self._entities_by_token.clear()
        self._endpoints_by_entity.clear()
        self._adjacency.clear()

        for ent in raw.get("entities") or []:
            if not isinstance(ent, dict) or not ent.get("name"):
                continue
            cols = [
                ErpColumn(
                    name=str(c.get("name") or ""),
                    field=str(c.get("field") or c.get("name") or ""),
                    type=str(c.get("type") or "UNKNOWN"),
                    primary_key=bool(c.get("primaryKey")),
                    unique=bool(c.get("unique")),
                    allow_null=c.get("allowNull", True) is not False,
                    enum_values=[str(v) for v in (c.get("enumValues") or [])],
                    references=c.get("references")
                    if isinstance(c.get("references"), dict)
                    else None,
                )
                for c in (ent.get("columns") or [])
                if isinstance(c, dict)
            ]
            meta = ErpEntityMetadata(
                name=str(ent["name"]),
                table_name=str(ent.get("tableName") or ent["name"]),
                primary_keys=[str(x) for x in (ent.get("primaryKeys") or [])],
                unique_keys=[str(x) for x in (ent.get("uniqueKeys") or [])],
                display_fields=[str(x) for x in (ent.get("displayFields") or [])],
                search_fields=[str(x) for x in (ent.get("searchFields") or [])],
                status_fields=[str(x) for x in (ent.get("statusFields") or [])],
                owner_fields=[str(x) for x in (ent.get("ownerFields") or [])],
                foreign_keys=[
                    fk for fk in (ent.get("foreignKeys") or []) if isinstance(fk, dict)
                ],
                enums={
                    str(k): [str(x) for x in v]
                    for k, v in (ent.get("enums") or {}).items()
                    if isinstance(v, list)
                },
                columns=cols,
                crud_capabilities=[str(x) for x in (ent.get("crudCapabilities") or [])],
            )
            entities[meta.name] = meta
            self._register_entity_tokens(meta)

        relationships: list[ErpRelationship] = []
        for rel in raw.get("relationships") or []:
            if not isinstance(rel, dict):
                continue
            src = str(rel.get("sourceEntity") or "")
            dst = str(rel.get("targetEntity") or "")
            if not src or not dst:
                continue
            edge = ErpRelationship(
                source_entity=src,
                target_entity=dst,
                association_type=str(rel.get("associationType") or "Association"),
                foreign_key=str(rel.get("foreignKey") or ""),
                target_key=str(rel["targetKey"]) if rel.get("targetKey") else None,
                alias=str(rel.get("alias") or ""),
            )
            relationships.append(edge)
            self._adjacency[src].append((dst, edge))
            self._adjacency[dst].append((src, edge))

        endpoints: list[ErpEndpointMetadata] = []
        for ep in raw.get("endpoints") or []:
            if not isinstance(ep, dict) or not ep.get("path"):
                continue
            item = ErpEndpointMetadata(
                method=str(ep.get("method") or "GET").upper(),
                path=str(ep["path"]),
                controller=str(ep.get("controller") or ""),
                module_name=str(ep.get("moduleName") or ""),
                handler=str(ep.get("handler") or ""),
                permissions=[str(p) for p in (ep.get("permissions") or [])],
                crud_action=str(ep.get("crudAction") or "READ").upper(),
                is_collection_get=bool(ep.get("isCollectionGet")),
                path_params=[str(p) for p in (ep.get("pathParams") or [])],
                entity_name=str(ep["entityName"]) if ep.get("entityName") else None,
            )
            endpoints.append(item)
            if item.entity_name:
                self._endpoints_by_entity[item.entity_name].append(item)

        self._graph = ErpMetadataGraph(
            version=str(raw.get("version") or ""),
            generated_at=str(raw.get("generatedAt") or ""),
            entities=entities,
            relationships=relationships,
            endpoints=endpoints,
        )
        for hook in self._refresh_hooks:
            try:
                hook(self)
            except Exception as exc:
                logger.warning("metadata_refresh_hook_failed", error=str(exc))

    def _register_entity_tokens(self, meta: ErpEntityMetadata) -> None:
        raw_variants = {
            meta.name,
            meta.table_name,
            _singularize(meta.name),
            _singularize(meta.table_name),
        }
        tokens = _split_camel_snake(meta.name)
        if len(tokens) >= 2 and tokens[-1] in {"record", "request", "order", "quote", "log"}:
            raw_variants.add(tokens[0])
        for v in raw_variants:
            k = _norm_key(v)
            if len(k) >= 3 and meta.name not in self._entities_by_token[k]:
                # Exact match / Record / Request ranked ahead of Log / Exception
                if _norm_key(meta.name) == k or meta.name.endswith(("Record", "Request", "Order")):
                    self._entities_by_token[k].insert(0, meta.name)
                else:
                    self._entities_by_token[k].append(meta.name)

    def match_entities_from_text(self, query: str) -> list[ErpEntityMetadata]:
        """Dynamically match mentioned ERP entities from natural-language text."""
        words = [w for w in re.split(r"[^a-zA-Z0-9]+", query.lower()) if len(w) >= 3]
        if not words:
            return []

        phrases: list[str] = []
        # Prefer longer multi-word matches first ("leave request", "sales contract")
        for n in (3, 2, 1):
            for idx in range(len(words) - n + 1):
                chunk = "".join(words[idx : idx + n])
                phrases.append(chunk)
                phrases.append(_norm_key(_singularize(" ".join(words[idx : idx + n]))))

        matched: list[ErpEntityMetadata] = []
        seen: set[str] = set()
        for ph in phrases:
            for ent_name in self._entities_by_token.get(ph, []):
                if ent_name not in seen:
                    seen.add(ent_name)
                    if ent := self._graph.entities.get(ent_name):
                        matched.append(ent)

        # Fallback: match against endpoint paths when controller lacks matching model name
        if not matched:
            for ep in self._graph.endpoints:
                if not ep.is_collection_get:
                    continue
                seg = ep.path.strip("/").split("/")[0]
                seg_norm = _norm_key(_singularize(seg))
                if (
                    any(_norm_key(_singularize(w)) == seg_norm for w in words)
                    and ep.entity_name
                    and ep.entity_name not in seen
                ):
                    seen.add(ep.entity_name)
                    if ent := self._graph.entities.get(ep.entity_name):
                        matched.append(ent)

        return matched

    def select_list_endpoint(self, entity_name: str) -> ErpEndpointMetadata | None:
        """Select the best main collection GET endpoint for an entity without hardcoding."""
        eps = [
            ep
            for ep in self._endpoints_by_entity.get(entity_name, [])
            if ep.method == "GET" and len(ep.path_params) == 0
        ]
        if not eps:
            # Check by path similarity or entity stem if entityName link wasn't inferred
            target_norm = _norm_key(_singularize(entity_name))
            camel_tokens = _split_camel_snake(entity_name)
            stem_norm = _norm_key(camel_tokens[0]) if len(camel_tokens) >= 2 else target_norm
            eps = [
                ep
                for ep in self._graph.endpoints
                if ep.method == "GET"
                and len(ep.path_params) == 0
                and (
                    target_norm in _norm_key(ep.path)
                    or (len(stem_norm) >= 4 and stem_norm in _norm_key(ep.path))
                )
            ]
        if not eps:
            return None

        def _score(ep: ErpEndpointMetadata) -> int:
            score = 0
            p = ep.path.lower()
            h = ep.handler.lower()
            segs = [s for s in p.split("/") if s]
            if ep.is_collection_get:
                score += 40
            if len(segs) == 1:
                score += 30
            if "company" in p or "all" in h or "findall" in h or "getcompany" in h:
                score += 25
            for bad in (
                "options",
                "dropdown",
                "policy",
                "config",
                "/my",
                "my-",
                "stats",
                "summary",
                "count",
                "paginated",
                "next-number",
                "export",
                "template",
                "unread",
                "health",
                "timeline",
                "calendar",
                "summary",
            ):
                if bad in p:
                    score -= 35
            return score

        eps_sorted = sorted(eps, key=_score, reverse=True)
        return eps_sorted[0]

    def select_stats_endpoint(self, entity_name: str) -> ErpEndpointMetadata | None:
        eps = [
            ep
            for ep in self._endpoints_by_entity.get(entity_name, [])
            if ep.method == "GET"
            and len(ep.path_params) == 0
            and ep.crud_action == "STATS"
        ]
        if not eps:
            return None
        eps.sort(key=lambda e: len(e.path))
        return eps[0]

    def get_endpoints_for_entity(self, entity_name: str) -> list[ErpEndpointMetadata]:
        return list(self._endpoints_by_entity.get(entity_name, []))

    def find_relationship_paths(
        self,
        source_entity: str,
        target_entity: str,
        *,
        max_hops: int = 4,
    ) -> list[list[ErpRelationship]]:
        """BFS shortest paths across live Sequelize entity relationship graph."""
        if source_entity == target_entity:
            return [[]]
        queue: deque[tuple[str, list[ErpRelationship]]] = deque([(source_entity, [])])
        visited: set[str] = {source_entity}
        results: list[list[ErpRelationship]] = []

        while queue:
            curr, path = queue.popleft()
            if len(path) >= max_hops:
                continue
            for nxt, edge in self._adjacency.get(curr, []):
                new_path = [*path, edge]
                if nxt == target_entity:
                    results.append(new_path)
                    continue
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append((nxt, new_path))
        return results
