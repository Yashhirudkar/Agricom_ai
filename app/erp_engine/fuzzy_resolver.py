"""Enterprise Fuzzy, Phonetic & Partial Entity Resolution across ERP modules."""

from __future__ import annotations

import asyncio
import re
import unicodedata
from typing import Any

from app.erp_engine.metadata_client import ErpMetadataRegistry
from app.erp_engine.models import ResolvedEntityHit
from app.services.nestjs_client import NestJsClient
from app.tools.erp._shared import NestJsApiTool
from app.tools.permissions import ToolExecutionContext


def _normalize_text(text: str) -> str:
    ascii_text = (
        unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    )
    cleaned = re.sub(r"[^a-z0-9\s]", " ", ascii_text.lower())
    return " ".join(cleaned.split())


def soundex(word: str) -> str:
    """Compute US Census Soundex phonetic code for typo/phonetic matching."""
    cleaned = re.sub(r"[^A-Z]", "", word.upper())
    if not cleaned:
        return ""
    first = cleaned[0]
    mapping = {
        "BFPV": "1",
        "CGJKQSXZ": "2",
        "DT": "3",
        "L": "4",
        "MN": "5",
        "R": "6",
    }
    char_to_code = {ch: code for group, code in mapping.items() for ch in group}
    digits: list[str] = []
    prev = char_to_code.get(first, "")
    for ch in cleaned[1:]:
        code = char_to_code.get(ch, "")
        if code and code != prev:
            digits.append(code)
        if ch not in {"H", "W"}:
            prev = code
        if len(digits) == 3:
            break
    return (first + "".join(digits) + "000")[:4]


def levenshtein_distance(a: str, b: str) -> int:
    """Compute edit distance cleanly in O(min(m, n)) space."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ch_a in enumerate(a, start=1):
        curr = [i]
        for j, ch_b in enumerate(b, start=1):
            cost = 0 if ch_a == ch_b else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


_LEGAL_SUFFIX_RE = re.compile(
    r"\b(?:pvt|private|ltd|limited|co|company|corp|corporation|inc|incorporated|llc|llp|gmbh)\b",
    re.IGNORECASE,
)


def _strip_legal_suffix(text: str) -> str:
    return " ".join(_LEGAL_SUFFIX_RE.sub(" ", text).split())


def _trigram_similarity(a: str, b: str) -> float:
    sa = f"  {a} "
    sb = f"  {b} "
    if len(sa) < 3 or len(sb) < 3:
        return 0.0
    t_a = {sa[i : i + 3] for i in range(len(sa) - 2)}
    t_b = {sb[i : i + 3] for i in range(len(sb) - 2)}
    union = len(t_a | t_b)
    return (len(t_a & t_b) / union) if union else 0.0


def _abbreviation_score(q_norm: str, c_norm: str) -> float:
    words = [w for w in c_norm.split() if w not in {"and", "the", "of", "for"}]
    if len(words) < 2 or " " in q_norm or not (2 <= len(q_norm) <= 6):
        return 0.0
    initials = "".join(w[0] for w in words)
    if initials == q_norm or initials.startswith(q_norm):
        return 0.88
    return 0.0


def fuzzy_match_score(query: str, candidate: str) -> float:
    """Score similarity [0.0..1.0] via exact, prefix, trigram, abbr, alias, typo & phonetic."""
    q_norm = _normalize_text(query)
    c_norm = _normalize_text(candidate)
    if not q_norm or not c_norm:
        return 0.0
    if q_norm == c_norm:
        return 1.0
    if c_norm.startswith(q_norm):
        return 0.96
    if q_norm in c_norm:
        return 0.92

    q_alias = _strip_legal_suffix(q_norm)
    c_alias = _strip_legal_suffix(c_norm)
    if q_alias and c_alias:
        if q_alias == c_alias:
            return 0.98
        if c_alias.startswith(q_alias):
            return 0.95
        if q_alias in c_alias:
            return 0.90

    abbr = _abbreviation_score(q_norm, c_alias or c_norm)
    if abbr > 0:
        return abbr

    q_tokens = q_norm.split()
    c_tokens = c_norm.split()
    if not q_tokens or not c_tokens:
        return 0.0

    token_scores: list[float] = []
    for qt in q_tokens:
        best_t = 0.0
        q_sdx = soundex(qt)
        for ct in c_tokens:
            if qt == ct:
                best_t = 1.0
                break
            if ct.startswith(qt) or (len(qt) >= 3 and qt in ct):
                best_t = max(best_t, 0.92)
                continue
            max_len = max(len(qt), len(ct))
            dist = levenshtein_distance(qt, ct)
            edit_sim = max(0.0, 1.0 - (dist / max_len))
            tri_sim = _trigram_similarity(qt, ct)
            best_t = max(best_t, edit_sim, tri_sim)
            if soundex(ct) == q_sdx and len(qt) >= 3 and len(ct) >= 3:
                best_t = max(best_t, 0.80)
        token_scores.append(best_t)

    avg_token = sum(token_scores) / len(token_scores)
    full_dist = levenshtein_distance(q_norm, c_norm)
    full_sim = max(0.0, 1.0 - (full_dist / max(len(q_norm), len(c_norm))))
    full_tri = _trigram_similarity(q_norm, c_alias or c_norm)
    return round(max(avg_token, full_sim, full_tri), 4)


def extract_display_label(record: dict[str, Any], display_fields: list[str] | None = None) -> str:
    """Extract best human-readable label from an ERP record dynamically."""
    first = record.get("firstName")
    last = record.get("lastName")
    if first or last:
        full = f"{first or ''} {last or ''}".strip()
        if full:
            return full

    ordered_keys = list(display_fields or []) + [
        "fullName",
        "entityName",
        "name",
        "title",
        "businessReference",
        "contractNumber",
        "invoiceNumber",
        "exportInvoiceNo",
        "packingListNumber",
        "enquiryNumber",
        "email",
        "code",
    ]
    seen: set[str] = set()
    for key in ordered_keys:
        if key in seen:
            continue
        seen.add(key)
        val = record.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    if record.get("id") is not None:
        return f"#{record['id']}"
    return "Record"


class UniversalEntityResolver:
    """Resolves entity names/typos dynamically across NestJS directory & discovered endpoints."""

    # Ordered core directory targets complemented by discovered searchable entities
    _CORE_SEARCH_ENDPOINTS: tuple[tuple[str, str], ...] = (
        ("Employee", "/employees"),
        ("User", "/GetUsers"),
        ("Partner", "/masters/partners"),
        ("Company", "/companies"),
        ("Product", "/masters/products"),
    )

    _EXTENDED_SEARCH_ENDPOINTS: tuple[tuple[str, str], ...] = (
        ("Shipment", "/shipments"),
        ("SalesContract", "/sales-contracts"),
        ("PurchaseContract", "/purchase-contracts"),
        ("ExportInvoice", "/export-invoices"),
        ("PackingList", "/packing-lists"),
        ("FreightQuote", "/logistics/quotes"),
        ("Port", "/masters/ports"),
        ("Country", "/masters/countries"),
        ("Warehouse", "/warehouses"),
    )

    def __init__(
        self,
        nestjs_client: NestJsClient,
        registry: ErpMetadataRegistry,
    ) -> None:
        self._nestjs = nestjs_client
        self._registry = registry

    async def resolve(
        self,
        query: str,
        *,
        context: ToolExecutionContext,
        target_entities: list[str] | None = None,
        apis_called: list[str] | None = None,
        min_score: float = 0.72,
        include_extended: bool = False,
    ) -> list[ResolvedEntityHit]:
        cleaned = " ".join(query.strip().split())
        if len(cleaned) < 2:
            return []

        hits: list[ResolvedEntityHit] = []
        seen_keys: set[tuple[str, str]] = set()
        candidates: list[tuple[str, str]] = list(self._CORE_SEARCH_ENDPOINTS)
        if include_extended:
            for item in self._EXTENDED_SEARCH_ENDPOINTS:
                if item not in candidates:
                    candidates.append(item)

        if target_entities:
            allowed_lower = {t.lower() for t in target_entities}
            all_known = [*self._CORE_SEARCH_ENDPOINTS, *self._EXTENDED_SEARCH_ENDPOINTS]
            candidates = [c for c in all_known if c[0].lower() in allowed_lower]
            for ent_name in target_entities:
                ep = self._registry.select_list_endpoint(ent_name)
                if ep and not any(c[1] == ep.path for c in candidates):
                    candidates.append((ent_name, ep.path))
        elif include_extended and self._registry.is_loaded:
            for ent_name in self._registry.graph.entities:
                ep = self._registry.select_list_endpoint(ent_name)
                if ep and not any(c[1] == ep.path for c in candidates):
                    candidates.append((ent_name, ep.path))

        for allow_scan in (False, True):
            if allow_scan and hits:
                break
            batches = await asyncio.gather(
                *(
                    self._search_or_scan_endpoint(
                        path=path,
                        query=cleaned,
                        context=context,
                        apis_called=apis_called,
                        allow_scan=allow_scan,
                    )
                    for _, path in candidates
                ),
                return_exceptions=True,
            )
            for (entity_name, _path), items in zip(candidates, batches, strict=True):
                if isinstance(items, BaseException):
                    continue
                meta = self._registry.get_entity(entity_name)
                display_fields = meta.display_fields if meta else []
                for rec in items:
                    rec_id = rec.get("id")
                    if rec_id is None:
                        continue
                    label = extract_display_label(rec, display_fields)
                    candidate_strings = [label]
                    for extra_k in (
                        "email",
                        "employeeCode",
                        "shortName",
                        "legalName",
                        "code",
                        "alias",
                        "businessReference",
                        "shipmentRef",
                        "contractNumber",
                        "invoiceNumber",
                        "containerNumber",
                        "country",
                        "portName",
                    ):
                        if isinstance(rec.get(extra_k), str) and rec[extra_k].strip():
                            candidate_strings.append(rec[extra_k].strip())
                    score = max(fuzzy_match_score(cleaned, s) for s in candidate_strings)
                    if score >= min_score:
                        key = (entity_name, str(rec_id))
                        if key in seen_keys:
                            continue
                        seen_keys.add(key)
                        extra_ids: dict[str, Any] = {}
                        for rel_k in (
                            "userId",
                            "employeeId",
                            "companyId",
                            "departmentId",
                            "partnerId",
                            "buyerId",
                            "sellerId",
                            "salesContractId",
                            "shipmentId",
                        ):
                            if rec.get(rel_k) is not None:
                                extra_ids[rel_k] = rec[rel_k]
                        user_nested = rec.get("user")
                        if isinstance(user_nested, dict) and user_nested.get("id") is not None:
                            extra_ids["userId"] = user_nested["id"]
                        hits.append(
                            ResolvedEntityHit(
                                entity_name=entity_name,
                                record_id=rec_id,
                                display_name=label,
                                score=score,
                                record=rec,
                                extra_ids=extra_ids,
                            )
                        )

        hits.sort(key=lambda h: h.score, reverse=True)
        return hits

    async def _search_or_scan_endpoint(
        self,
        *,
        path: str,
        query: str,
        context: ToolExecutionContext,
        apis_called: list[str] | None,
        allow_scan: bool = False,
    ) -> list[dict[str, Any]]:
        if not allow_scan:
            try:
                if apis_called is not None:
                    apis_called.append(f"GET {path}")
                raw = await self._nestjs.get(
                    path,
                    params={"search": query, "limit": 25},
                    request_id=context.correlation_id,
                    correlation_id=context.correlation_id,
                    company_id=context.company_id,
                    user_id=context.user_id,
                    user_role=context.role_name,
                    bearer_token=context.bearer_token,
                    ai_tool=f"fuzzy:{path}",
                )
                items, _, _ = NestJsApiTool.normalize_list_response(raw)
                if not items and isinstance(raw, dict) and isinstance(raw.get("users"), list):
                    items = [u for u in raw["users"] if isinstance(u, dict)]
                return items
            except Exception:
                return []

        # Typo/Phonetic fallback: backend LIKE missed typo ("Pallvi") -> scan bounded pages
        try:
            items, _, _ = await NestJsApiTool.fetch_all_pages(
                self._nestjs,
                path,
                context,
                page_size=100,
                max_pages=5,
                ai_tool=f"fuzzy_scan:{path}",
            )
            return items
        except Exception:
            return []
