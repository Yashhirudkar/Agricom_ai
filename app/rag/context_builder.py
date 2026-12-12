"""Context Builder: merges, deduplicates, ranks, and compresses retrieved chunks."""

from __future__ import annotations

import hashlib
import re

from app.config.settings import Settings
from app.models.schemas.knowledge import (
    ContextCitation,
    KnowledgeSearchHit,
    RetrieveContextResponse,
)

_NORM_RE = re.compile(r"\W+")


def _fingerprint(text: str) -> str:
    normalized = _NORM_RE.sub(" ", text.lower()).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _token_set(text: str) -> set[str]:
    return {w for w in _NORM_RE.sub(" ", text.lower()).split() if len(w) > 2}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    union = len(a | b)
    if union == 0:
        return 0.0
    return len(a & b) / union


class ContextBuilder:
    """Prepares deduplicated, token-budgeted, citation-indexed prompt context from RAG hits."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def build(
        self,
        *,
        query: str,
        hits: list[KnowledgeSearchHit],
        retrieval_latency_ms: float = 0.0,
        max_context_tokens: int | None = None,
    ) -> RetrieveContextResponse:
        budget = max_context_tokens or self._settings.rag_max_context_tokens
        ranked = sorted(
            hits,
            key=lambda h: (-h.combined_score, -h.similarity_score, h.chunk_index),
        )

        seen_ids: set[str] = set()
        seen_hashes: set[str] = set()
        accepted_token_sets: list[set[str]] = []
        unique_candidates: list[KnowledgeSearchHit] = []
        duplicates_removed = 0

        for hit in ranked:
            cid = str(hit.chunk_id)
            fp = _fingerprint(hit.chunk_text)
            if cid in seen_ids or fp in seen_hashes:
                duplicates_removed += 1
                continue

            words = _token_set(hit.chunk_text)
            if any(_jaccard(words, prev) >= 0.90 for prev in accepted_token_sets):
                duplicates_removed += 1
                continue

            seen_ids.add(cid)
            seen_hashes.add(fp)
            accepted_token_sets.append(words)
            unique_candidates.append(hit)

        # Maximal Marginal Relevance (MMR) diversification over unique candidates
        mmr_lambda = getattr(self._settings, "rag_mmr_lambda", 0.72)
        deduped: list[KnowledgeSearchHit] = []
        selected_tokens: list[set[str]] = []
        remaining = list(unique_candidates)
        while remaining:
            if not selected_tokens:
                chosen = remaining.pop(0)
            else:
                best_idx = 0
                best_mmr = -1e9
                for idx_c, cand in enumerate(remaining):
                    cand_tok = _token_set(cand.chunk_text)
                    max_sim = max(
                        (_jaccard(cand_tok, sel_tok) for sel_tok in selected_tokens),
                        default=0.0,
                    )
                    mmr_score = mmr_lambda * cand.combined_score - (1.0 - mmr_lambda) * max_sim
                    if mmr_score > best_mmr:
                        best_mmr = mmr_score
                        best_idx = idx_c
                chosen = remaining.pop(best_idx)
            deduped.append(chosen)
            selected_tokens.append(_token_set(chosen.chunk_text))

        sections: list[str] = []
        citations: list[ContextCitation] = []
        used_tokens = 0

        for hit in deduped:
            idx = len(citations) + 1
            header = (
                f"[{idx}] {hit.title} ({hit.module}/{hit.entity_type} #{hit.entity_id}, "
                f"score={hit.combined_score:.2f})"
            )
            block = f"{header}\n{hit.chunk_text.strip()}"
            block_tokens = max(1, (len(block) + 3) // 4)

            if used_tokens + block_tokens > budget:
                remaining_tokens = budget - used_tokens
                if idx == 1 and remaining_tokens >= 40:
                    max_chars = remaining_tokens * 4
                    trimmed = block[:max_chars].rsplit(" ", 1)[0].strip() + "..."
                    sections.append(trimmed)
                    citations.append(
                        ContextCitation(
                            index=idx,
                            document_id=hit.document_id,
                            chunk_id=hit.chunk_id,
                            module=hit.module,
                            entity_type=hit.entity_type,
                            entity_id=hit.entity_id,
                            title=hit.title,
                            score=hit.combined_score,
                        )
                    )
                    used_tokens = budget
                break

            sections.append(block)
            citations.append(
                ContextCitation(
                    index=idx,
                    document_id=hit.document_id,
                    chunk_id=hit.chunk_id,
                    module=hit.module,
                    entity_type=hit.entity_type,
                    entity_id=hit.entity_id,
                    title=hit.title,
                    score=hit.combined_score,
                )
            )
            used_tokens += block_tokens

        context_text = "\n\n---\n\n".join(sections)
        return RetrieveContextResponse(
            query=query,
            context_text=context_text,
            total_chunks_considered=len(hits),
            chunks_included=len(citations),
            duplicates_removed=duplicates_removed,
            estimated_tokens=used_tokens,
            retrieval_latency_ms=retrieval_latency_ms,
            citations=citations,
        )
