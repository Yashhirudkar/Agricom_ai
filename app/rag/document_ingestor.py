"""Multi-format Document Ingestion Pipeline (PDF, DOCX, XLSX, TXT, MD, CSV, EML, HTML, OCR)."""

from __future__ import annotations

import base64
import contextlib
import csv
import email
import io
import json
import xml.etree.ElementTree as ET
import zipfile
from email import policy as email_policy
from pathlib import Path
from typing import Any

from app.core.exceptions import ValidationAppError
from app.core.logging import get_logger
from app.models.schemas.knowledge import (
    DocumentIngestRequest,
    KnowledgeDocumentCreate,
    KnowledgeDocumentResponse,
)
from app.rag.processor import DocumentProcessor
from app.vector.indexer import KnowledgeIndexer

logger = get_logger("agricom.ai.ingestor")


def _extract_docx_text(raw_bytes: bytes) -> str:
    """Extract paragraph text from .docx using stdlib zipfile + XML (zero external deps)."""
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        if "word/document.xml" not in zf.namelist():
            return ""
        xml_bytes = zf.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    paragraphs: list[str] = []
    for p_el in root.iter():
        if p_el.tag.endswith("}p") or p_el.tag == "p":
            texts = [
                t_el.text
                for t_el in p_el.iter()
                if (t_el.tag.endswith("}t") or t_el.tag == "t") and t_el.text
            ]
            if texts:
                paragraphs.append("".join(texts))
    return "\n".join(paragraphs)


def _extract_xlsx_text(raw_bytes: bytes) -> str:
    """Extract spreadsheet rows from .xlsx using stdlib zipfile + XML."""
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            sroot = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in sroot.iter():
                if si.tag.endswith("}si") or si.tag == "si":
                    parts = [
                        t.text
                        for t in si.iter()
                        if (t.tag.endswith("}t") or t.tag == "t") and t.text
                    ]
                    shared_strings.append("".join(parts))

        lines: list[str] = []
        sheet_names = sorted(
            n
            for n in zf.namelist()
            if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")
        )
        for sname in sheet_names:
            lines.append(f"## Sheet: {Path(sname).stem}")
            root = ET.fromstring(zf.read(sname))
            for row in root.iter():
                if not (row.tag.endswith("}row") or row.tag == "row"):
                    continue
                vals: list[str] = []
                for cell in row:
                    c_type = cell.attrib.get("t", "")
                    if c_type == "inlineStr":
                        inline_parts = [
                            t.text
                            for t in cell.iter()
                            if (t.tag.endswith("}t") or t.tag == "t") and t.text
                        ]
                        if inline_parts:
                            vals.append("".join(inline_parts))
                        continue
                    v_el = next((ch for ch in cell if ch.tag.endswith("}v") or ch.tag == "v"), None)
                    if v_el is None or v_el.text is None:
                        continue
                    if c_type == "s":
                        idx = int(v_el.text)
                        vals.append(shared_strings[idx] if idx < len(shared_strings) else v_el.text)
                    else:
                        vals.append(v_el.text)
                if vals:
                    lines.append(" | ".join(vals))
    return "\n".join(lines)


def _extract_csv_text(raw_bytes: bytes) -> str:
    decoded = raw_bytes.decode("utf-8", errors="replace")
    reader = csv.reader(io.StringIO(decoded))
    return "\n".join(" | ".join(cell.strip() for cell in row) for row in reader if any(row))


def _extract_eml_text(raw_bytes: bytes) -> tuple[str, dict[str, Any]]:
    msg = email.message_from_bytes(raw_bytes, policy=email_policy.default)
    meta = {
        "email_subject": str(msg.get("subject") or ""),
        "email_from": str(msg.get("from") or ""),
        "email_to": str(msg.get("to") or ""),
        "email_date": str(msg.get("date") or ""),
    }
    body_parts: list[str] = [
        f"Subject: {meta['email_subject']}",
        f"From: {meta['email_from']}",
        f"To: {meta['email_to']}",
        f"Date: {meta['email_date']}",
        "",
    ]
    if msg.is_multipart():
        for part in msg.walk():
            ctype = part.get_content_type()
            if ctype in {"text/plain", "text/html"}:
                with contextlib.suppress(Exception):
                    body_parts.append(part.get_content())
    else:
        with contextlib.suppress(Exception):
            body_parts.append(msg.get_content())
    return "\n".join(str(p) for p in body_parts if p is not None), meta


def _extract_pdf_text(raw_bytes: bytes) -> str:
    try:
        import pypdf  # type: ignore[import-not-found]

        reader = pypdf.PdfReader(io.BytesIO(raw_bytes))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    except ImportError:
        # Lightweight UTF-8/latin fallback for text-encoded PDFs when pypdf isn't installed
        text = raw_bytes.decode("latin-1", errors="ignore")
        import re

        chunks = re.findall(r"\(([^()]{3,400})\)", text)
        return "\n".join(chunks) if chunks else ""


def _extract_image_ocr(raw_bytes: bytes) -> str:
    try:
        import pytesseract  # type: ignore[import-not-found]
        from PIL import Image  # type: ignore[import-not-found]

        img = Image.open(io.BytesIO(raw_bytes))
        return str(pytesseract.image_to_string(img) or "")
    except ImportError:
        return ""


class DocumentIngestor:
    """Parses PDF/DOCX/XLSX/CSV/TXT/MD/EML/HTML/JSON/OCR into indexed RAG vectors."""

    def __init__(
        self,
        *,
        indexer: KnowledgeIndexer,
        processor: DocumentProcessor | None = None,
    ) -> None:
        self._indexer = indexer
        self._processor = processor or DocumentProcessor()

    def extract_text_and_metadata(
        self,
        *,
        filename: str,
        raw_bytes: bytes | None = None,
        text_content: str | None = None,
    ) -> tuple[str, str, dict[str, Any]]:
        ext = Path(filename).suffix.lower().lstrip(".") or "txt"
        extra_meta: dict[str, Any] = {"document_type": ext, "filename": filename}

        if text_content is not None and text_content.strip():
            extracted = text_content.strip()
        elif raw_bytes is None or not raw_bytes:
            raise ValidationAppError(
                "Either text_content or content_base64 must be non-empty.",
                error_code="EMPTY_DOCUMENT_PAYLOAD",
            )
        elif ext in {"txt", "md", "markdown", "log"}:
            extracted = raw_bytes.decode("utf-8", errors="replace")
        elif ext in {"html", "htm"}:
            extracted = self._processor.strip_html(raw_bytes.decode("utf-8", errors="replace"))
        elif ext == "json":
            obj = json.loads(raw_bytes.decode("utf-8", errors="replace"))
            extracted = json.dumps(obj, indent=2, ensure_ascii=False)
        elif ext == "csv":
            extracted = _extract_csv_text(raw_bytes)
        elif ext == "docx":
            extracted = _extract_docx_text(raw_bytes)
        elif ext == "xlsx":
            extracted = _extract_xlsx_text(raw_bytes)
        elif ext in {"eml", "msg"}:
            extracted, email_meta = _extract_eml_text(raw_bytes)
            extra_meta.update(email_meta)
        elif ext == "pdf":
            extracted = _extract_pdf_text(raw_bytes)
        elif ext in {"png", "jpg", "jpeg", "webp", "tiff"}:
            extracted = _extract_image_ocr(raw_bytes)
        else:
            extracted = raw_bytes.decode("utf-8", errors="replace")

        cleaned = self._processor.normalize_text(extracted)
        if not cleaned:
            raise ValidationAppError(
                f"No extractable text found in document '{filename}' (type={ext}).",
                error_code="DOCUMENT_EXTRACTION_EMPTY",
            )
        return cleaned, ext, extra_meta

    async def ingest(self, req: DocumentIngestRequest) -> KnowledgeDocumentResponse:
        raw_bytes: bytes | None = None
        if req.content_base64:
            raw_bytes = base64.b64decode(req.content_base64)
        cleaned, doc_type, auto_meta = self.extract_text_and_metadata(
            filename=req.filename,
            raw_bytes=raw_bytes,
            text_content=req.text_content,
        )
        merged_meta = {
            **req.metadata,
            **auto_meta,
            "owner": req.owner,
            "created_by": req.created_by,
            "language": req.language,
            "permissions": list(req.permissions),
            "priority": req.priority,
        }
        merged_meta = {k: v for k, v in merged_meta.items() if v is not None}

        doc_id_key = req.entity_id or Path(req.filename).stem
        title = req.title or Path(req.filename).stem.replace("_", " ").replace("-", " ").title()
        tags = list(dict.fromkeys([*req.tags, req.module, doc_type]))

        return await self._indexer.upsert_document(
            KnowledgeDocumentCreate(
                company_id=req.company_id,
                module=req.module,
                entity_type=req.entity_type,
                entity_id=doc_id_key,
                title=title,
                content=cleaned,
                metadata=merged_meta,
                tags=tags,
                source_key=f"ingest:{doc_type}",
            )
        )
