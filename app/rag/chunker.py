"""Recursive character/structural text chunker with metadata inheritance and parent links."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

DEFAULT_SEPARATORS: tuple[str, ...] = ("\n## ", "\n### ", "\n\n", "\n", ". ", " ")


@dataclass(slots=True)
class ChunkPiece:
    chunk_index: int
    chunk_text: str
    chunk_hash: str
    token_count: int
    char_count: int
    metadata: dict[str, Any]


class RecursiveTextChunker:
    """Deterministic recursive text splitter inheriting parent document metadata & hashes."""

    def __init__(
        self,
        *,
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
        separators: tuple[str, ...] = DEFAULT_SEPARATORS,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be > 0.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size.")
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._separators = separators

    def _split_recursive(self, text: str, sep_index: int = 0) -> list[str]:
        cleaned = text.strip()
        if not cleaned:
            return []
        if len(cleaned) <= self._chunk_size:
            return [cleaned]

        if sep_index >= len(self._separators):
            # Hard window split guaranteed to make progress
            pieces: list[str] = []
            step = max(1, self._chunk_size - self._chunk_overlap)
            pos = 0
            while pos < len(cleaned):
                end = min(len(cleaned), pos + self._chunk_size)
                pieces.append(cleaned[pos:end].strip())
                if end >= len(cleaned):
                    break
                pos += step
            return [p for p in pieces if p]

        separator = self._separators[sep_index]
        if separator not in cleaned:
            return self._split_recursive(cleaned, sep_index + 1)

        raw_parts = cleaned.split(separator)
        segments: list[str] = []
        current = ""

        for idx, part in enumerate(raw_parts):
            if idx == 0:
                piece = part
            elif separator.startswith("\n"):
                piece = f"{separator.lstrip()}{part}"
            else:
                piece = f"{separator}{part}"
            if len(piece) > self._chunk_size:
                if current.strip():
                    segments.append(current.strip())
                    current = ""
                segments.extend(self._split_recursive(piece, sep_index + 1))
                continue

            candidate = f"{current}{piece}" if current else piece
            if len(candidate) <= self._chunk_size:
                current = candidate
            else:
                if current.strip():
                    segments.append(current.strip())
                if self._chunk_overlap > 0 and current:
                    tail = current[-self._chunk_overlap :].strip()
                    joined = f"{tail} {piece}".strip()
                    current = joined if len(joined) <= self._chunk_size else piece
                else:
                    current = piece

        if current.strip():
            segments.append(current.strip())
        return segments

    def chunk(
        self,
        *,
        text: str,
        parent_document_id: str,
        parent_title: str,
        module: str,
        entity_type: str,
        entity_id: str,
        company_id: int | None,
        tags: list[str] | None = None,
        parent_metadata: dict[str, Any] | None = None,
    ) -> list[ChunkPiece]:
        """Split cleaned document text into contextual chunks inheriting parent metadata."""
        raw_segments = self._split_recursive(text)
        total = len(raw_segments)
        pieces: list[ChunkPiece] = []
        base_meta = dict(parent_metadata or {})
        tag_list = list(tags or [])

        for idx, body in enumerate(raw_segments):
            breadcrumb = f"[{module.upper()} | {parent_title}]"
            contextual_text = body if body.startswith(breadcrumb) else f"{breadcrumb}\n{body}"
            chunk_hash = hashlib.sha256(contextual_text.encode("utf-8")).hexdigest()
            chunk_meta: dict[str, Any] = {
                **base_meta,
                "parent_document_id": parent_document_id,
                "parent_title": parent_title,
                "module": module,
                "entity_type": entity_type,
                "entity_id": entity_id,
                "company_id": company_id,
                "tags": tag_list,
                "chunk_index": idx,
                "total_chunks": total,
            }
            pieces.append(
                ChunkPiece(
                    chunk_index=idx,
                    chunk_text=contextual_text,
                    chunk_hash=chunk_hash,
                    token_count=max(1, len(contextual_text) // 4),
                    char_count=len(contextual_text),
                    metadata=chunk_meta,
                )
            )
        return pieces
