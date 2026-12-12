"""Document cleaning, HTML stripping, Markdown normalization, hashing, and duplicate detection."""

from __future__ import annotations

import hashlib
import html
import json
import re
import unicodedata
from dataclasses import dataclass
from typing import Any

_SCRIPT_STYLE_RE = re.compile(r"<(script|style)\b[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_BLOCK_BREAK_RE = re.compile(r"</?(?:p|div|section|article|br|hr|tr|h[1-6]|li)\b[^>]*>", re.I)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_CTRL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


@dataclass(slots=True)
class ProcessedDocument:
    raw_text: str
    cleaned_text: str
    content_hash: str
    char_count: int
    estimated_tokens: int


class DocumentProcessor:
    """Cleans HTML/control noise, preserves Markdown, and computes deduplication hashes."""

    def strip_html(self, text: str) -> str:
        without_scripts = _SCRIPT_STYLE_RE.sub(" ", text)
        with_breaks = _BLOCK_BREAK_RE.sub("\n", without_scripts)
        stripped = _HTML_TAG_RE.sub(" ", with_breaks)
        return html.unescape(stripped)

    def normalize_text(self, text: str) -> str:
        nfkc = unicodedata.normalize("NFKC", text)
        no_ctrl = _CTRL_CHARS_RE.sub("", nfkc)
        unhtml = self.strip_html(no_ctrl)
        lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in unhtml.splitlines()]
        collapsed = _MULTI_NEWLINE_RE.sub("\n\n", "\n".join(lines)).strip()
        return collapsed

    def compute_content_hash(
        self,
        *,
        title: str,
        cleaned_text: str,
        metadata: dict[str, Any] | None = None,
        tags: list[str] | None = None,
    ) -> str:
        canonical_payload = json.dumps(
            {
                "title": title.strip(),
                "text": cleaned_text,
                "metadata": metadata or {},
                "tags": sorted(set(tags or [])),
            },
            sort_keys=True,
            ensure_ascii=False,
            default=str,
        )
        return hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()

    def process(
        self,
        *,
        title: str,
        raw_text: str,
        metadata: dict[str, Any] | None = None,
        tags: list[str] | None = None,
    ) -> ProcessedDocument:
        cleaned = self.normalize_text(raw_text)
        content_hash = self.compute_content_hash(
            title=title,
            cleaned_text=cleaned,
            metadata=metadata,
            tags=tags,
        )
        est_tokens = max(1, len(cleaned) // 4) if cleaned else 0
        return ProcessedDocument(
            raw_text=raw_text,
            cleaned_text=cleaned,
            content_hash=content_hash,
            char_count=len(cleaned),
            estimated_tokens=est_tokens,
        )
