"""Tests for Phase 4 Complete Production Knowledge Platform upgrades."""

from __future__ import annotations

import base64
import io
import uuid
import zipfile
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest
from app.config.settings import Settings, _detect_erp_database_url
from app.database.session import DatabaseManager
from app.embeddings.service import GeminiEmbeddingService
from app.main import create_app
from app.models.schemas.knowledge import (
    IndexJobResponse,
    IndexStatusResponse,
    KnowledgeDocumentCreate,
    KnowledgeDocumentResponse,
    KnowledgeSearchHit,
    RetrievalFilters,
)
from app.rag.context_builder import ContextBuilder
from app.rag.document_ingestor import DocumentIngestor
from app.rag.extractors import KnowledgeExtractorRegistry
from app.tools.permissions import ToolExecutionContext
from app.vector.queue_worker import IndexQueueWorker
from httpx import ASGITransport, AsyncClient

TEST_HEADERS = {"X-API-Key": "test-api-key-123"}


def _build_minimal_docx(paragraphs: list[str]) -> bytes:
    buf = io.BytesIO()
    body_xml = "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs)
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{body_xml}</w:body></w:document>"
    )
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("word/document.xml", doc_xml.encode("utf-8"))
    return buf.getvalue()


def _build_minimal_xlsx(rows: list[list[str]]) -> bytes:
    buf = io.BytesIO()
    row_xml = ""
    for r_idx, row in enumerate(rows, start=1):
        cells = "".join(
            f'<c r="A{r_idx}" t="inlineStr"><is><t>{val}</t></is></c>' for val in row
        )
        row_xml += f'<row r="{r_idx}">{cells}</row>'
    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f"<sheetData>{row_xml}</sheetData></worksheet>"
    )
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml.encode("utf-8"))
    return buf.getvalue()


def test_dynamic_erp_database_url_detection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "")
    monkeypatch.setenv("DB_HOST", "db.internal")
    monkeypatch.setenv("DB_PORT", "5433")
    monkeypatch.setenv("DB_USERNAME", "erp_user")
    monkeypatch.setenv("DB_PASSWORD", "secret")
    monkeypatch.setenv("DB_NAME", "testdb")

    detected = _detect_erp_database_url()
    assert "agricom_docker_db" not in detected
    assert detected.endswith("/testdb")


async def test_database_startup_reports_missing_pgvector_gracefully(
    test_settings: Settings,
) -> None:
    class FakeConn:
        def __init__(self) -> None:
            self.queries: list[str] = []

        async def __aenter__(self) -> FakeConn:
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def scalar(self, stmt: Any, params: dict[str, Any] | None = None) -> Any:
            sql = str(stmt)
            self.queries.append(sql)
            if "SELECT version()" in sql:
                return "PostgreSQL 18.4"
            if "pg_available_extensions" in sql:
                return None
            if "extname = 'pg_trgm'" in sql:
                return "1.6"
            return None

    class FakeEngine:
        def connect(self) -> FakeConn:
            return FakeConn()

    db = DatabaseManager(test_settings)
    db._engine = FakeEngine()  # type: ignore[assignment]
    diag = await db.startup_validate_and_bootstrap()

    assert diag["connected"] is True
    assert diag["pg_version"] == "PostgreSQL 18.4"
    assert diag["pgvector_available"] is False
    assert diag["pgvector_installed"] is False
    assert diag["pg_trgm_installed"] is True
    assert "pgvector extension binaries" in str(diag["diagnostic"])


async def test_document_ingestor_parses_multiple_formats() -> None:
    captured: list[KnowledgeDocumentCreate] = []

    class FakeIndexer:
        async def upsert_document(
            self, payload: KnowledgeDocumentCreate
        ) -> KnowledgeDocumentResponse:
            captured.append(payload)
            return KnowledgeDocumentResponse(
                id=uuid.uuid4(),
                company_id=payload.company_id,
                module=payload.module,
                entity_type=payload.entity_type,
                entity_id=payload.entity_id,
                title=payload.title,
                content_hash="abc123",
                version=1,
                index_status="indexed",
                tags=payload.tags,
                metadata=payload.metadata,
                relationships=payload.relationships,
                chunk_count=1,
                last_indexed_at=datetime.now(UTC),
            )

    ingestor = DocumentIngestor(indexer=FakeIndexer())  # type: ignore[arg-type]

    from app.models.schemas.knowledge import DocumentIngestRequest

    docx_bytes = _build_minimal_docx(["Agricom Export SOP", "Always verify BL before invoice."])
    docx_res = await ingestor.ingest(
        DocumentIngestRequest(
            filename="export_sop.docx",
            content_base64=base64.b64encode(docx_bytes).decode("ascii"),
            module="sop",
            permissions=["sales_manager", "admin"],
            priority="high",
            owner="Pallavi",
        )
    )
    assert docx_res.module == "sop"
    assert "Always verify BL" in captured[-1].content
    assert captured[-1].metadata["permissions"] == ["sales_manager", "admin"]
    assert captured[-1].metadata["priority"] == "high"
    assert captured[-1].metadata["owner"] == "Pallavi"

    xlsx_bytes = _build_minimal_xlsx([["Container", "Commodity"], ["MSKU123", "Yellow Millet"]])
    await ingestor.ingest(
        DocumentIngestRequest(
            filename="shipments.xlsx",
            content_base64=base64.b64encode(xlsx_bytes).decode("ascii"),
            module="shipment",
        )
    )
    assert "Yellow Millet" in captured[-1].content

    eml_raw = (
        b"Subject: Dubai Freight Quote\r\n"
        b"From: logistics@agricom.test\r\n"
        b"To: sales@agricom.test\r\n\r\n"
        b"Container quote for 25 MT Wheat to Jebel Ali is USD 1400."
    )
    await ingestor.ingest(
        DocumentIngestRequest(
            filename="quote.eml",
            content_base64=base64.b64encode(eml_raw).decode("ascii"),
            module="freight",
        )
    )
    assert "Jebel Ali" in captured[-1].content
    assert captured[-1].metadata["email_subject"] == "Dubai Freight Quote"

    await ingestor.ingest(
        DocumentIngestRequest(
            filename="rates.csv",
            text_content="port,rate\nDubai,1400\n",
            module="freight",
        )
    )
    assert "Dubai" in captured[-1].content


def test_context_builder_mmr_diversifies_redundant_chunks(test_settings: Settings) -> None:
    test_settings.rag_mmr_lambda = 0.55
    builder = ContextBuilder(test_settings)
    doc_id = uuid.uuid4()
    hits = [
        KnowledgeSearchHit(
            chunk_id=uuid.uuid4(),
            document_id=doc_id,
            module="sales_contract",
            entity_type="sales_contract",
            entity_id="SC-1",
            title="SC-1 Dubai Wheat Contract",
            chunk_index=0,
            chunk_text="Sales contract SC-1 ships 500 MT Wheat from Mundra to Jebel Ali Dubai.",
            token_count=16,
            similarity_score=0.95,
            combined_score=0.95,
        ),
        KnowledgeSearchHit(
            chunk_id=uuid.uuid4(),
            document_id=doc_id,
            module="sales_contract",
            entity_type="sales_contract",
            entity_id="SC-2",
            title="SC-2 Dubai Wheat Contract",
            chunk_index=1,
            chunk_text=(
                "Sales contract SC-2 ships 500 MT Wheat from Mundra to Jebel Ali "
                "Dubai with inspection clause."
            ),
            token_count=19,
            similarity_score=0.93,
            combined_score=0.93,
        ),
        KnowledgeSearchHit(
            chunk_id=uuid.uuid4(),
            document_id=doc_id,
            module="invoice",
            entity_type="export_invoice",
            entity_id="INV-9",
            title="INV-9 Settlement Terms",
            chunk_index=0,
            chunk_text=(
                "Export invoice INV-9 requires LC confirmation at sight before bill release."
            ),
            token_count=16,
            similarity_score=0.88,
            combined_score=0.88,
        ),
    ]

    result = builder.build(
        query="Dubai shipment and invoice terms",
        hits=hits,
        max_context_tokens=90,
    )
    assert result.chunks_included == 2
    included_entities = [c.entity_id for c in result.citations]
    assert "SC-1" in included_entities
    assert "INV-9" in included_entities


async def test_embedding_service_telemetry_and_cache_hit_rate(
    test_settings: Settings,
) -> None:
    class FakeGeminiClient:
        async def embed_texts(
            self,
            texts: list[str],
            *,
            model: str | None = None,
            task_type: str | None = None,
            output_dimensionality: int | None = None,
        ) -> list[list[float]]:
            del model, task_type, output_dimensionality
            dim = test_settings.vector_dimensions
            return [[0.1] * dim for _ in texts]

    service = GeminiEmbeddingService(test_settings, FakeGeminiClient())  # type: ignore[arg-type]
    await service.embed_texts(["Dubai wheat contract", "Mundra port"])
    await service.embed_texts(["Dubai wheat contract"])

    stats = service.cache_stats()
    assert stats["total_inputs"] == 3
    assert stats["cache_hits"] == 1
    assert stats["cache_hit_rate"] == pytest.approx(0.3333, rel=1e-2)
    assert stats["avg_embedding_latency_ms"] >= 0.0


async def test_dynamic_future_module_extraction_uses_metadata_registry() -> None:
    class FakeMetadataRegistry:
        async def ensure_loaded(self, context: Any = None) -> None:
            del context

        def match_entities_from_text(self, text: str) -> list[Any]:
            if "insurance" in text.lower():
                return [SimpleNamespace(name="MarineInsurancePolicy")]
            return []

        def select_list_endpoint(self, entity_name: str) -> Any:
            if entity_name == "MarineInsurancePolicy":
                return SimpleNamespace(path="/insurance-policies")
            return None

    class FakeNestJsClient:
        async def get(self, path: str, **kwargs: Any) -> dict[str, Any]:
            del kwargs
            assert path == "/insurance-policies"
            return {
                "data": [
                    {
                        "id": 77,
                        "policyNumber": "POL-2026-077",
                        "status": "Active",
                        "companyId": 3,
                        "shipmentId": 25,
                    }
                ]
            }

    docs = await KnowledgeExtractorRegistry.fetch_and_extract(
        module="insurance",
        nestjs_client=FakeNestJsClient(),  # type: ignore[arg-type]
        context=ToolExecutionContext(company_id=3),
        metadata_registry=FakeMetadataRegistry(),
    )
    assert len(docs) == 1
    assert docs[0].module == "insurance"
    assert docs[0].entity_id == "77"
    assert "POL-2026-077" in docs[0].natural_text
    assert any(
        r["target_type"] == "shipment" and r["target_id"] == "25"
        for r in docs[0].relationships
    )


async def test_phase4_api_ingest_erp_change_metrics_and_rbac(
    test_settings: Settings,
) -> None:
    app = create_app(test_settings)
    captured_filters: list[RetrievalFilters] = []

    class StubRepo:
        async def create_job(self, **kwargs: Any) -> Any:
            return SimpleNamespace(
                id=uuid.uuid4(),
                job_type=kwargs["job_type"],
                module=kwargs.get("module"),
                company_id=kwargs.get("company_id"),
                document_id=kwargs.get("document_id"),
                status="queued",
                attempts=0,
                max_attempts=kwargs.get("max_attempts", 3),
                error_message=None,
                created_at=datetime.now(UTC),
                completed_at=None,
            )

    class StubIndexer:
        async def upsert_document(
            self, payload: KnowledgeDocumentCreate
        ) -> KnowledgeDocumentResponse:
            return KnowledgeDocumentResponse(
                id=uuid.uuid4(),
                company_id=payload.company_id,
                module=payload.module,
                entity_type=payload.entity_type,
                entity_id=payload.entity_id,
                title=payload.title,
                content_hash="hash-ok",
                version=1,
                index_status="indexed",
                tags=payload.tags,
                metadata=payload.metadata,
                chunk_count=1,
                last_indexed_at=datetime.now(UTC),
            )

        async def get_status(self) -> IndexStatusResponse:
            return IndexStatusResponse(
                vector_index_type="hnsw",
                vector_dimensions=768,
                embedding_model="gemini-embedding-001",
                total_documents=5,
                indexed_documents=5,
                total_chunks=12,
                active_embeddings=12,
                queued_jobs=1,
                dead_letter_jobs=0,
            )

    class StubRetriever:
        async def search(self, request: Any) -> dict[str, Any]:
            captured_filters.append(request.filters)
            return {
                "query": request.query,
                "hybrid_enabled": request.hybrid,
                "total_hits": 0,
                "retrieval_latency_ms": 1.2,
                "hits": [],
            }

    stub_indexer = StubIndexer()
    stub_worker = IndexQueueWorker(
        repository=StubRepo(),  # type: ignore[arg-type]
        indexer=stub_indexer,  # type: ignore[arg-type]
        enabled=True,
    )

    class StubEmbeddingService:
        def cache_stats(self) -> dict[str, Any]:
            return {
                "entries": 10,
                "max_entries": 1024,
                "total_inputs": 15,
                "cache_hits": 5,
                "api_calls": 2,
                "cache_hit_rate": 0.3333,
                "avg_embedding_latency_ms": 18.4,
            }

    from app.api.dependencies import (
        get_document_ingestor,
        get_embedding_service,
        get_index_queue_worker,
        get_knowledge_indexer,
        get_knowledge_retriever,
    )

    app.dependency_overrides[get_document_ingestor] = lambda: DocumentIngestor(
        indexer=stub_indexer  # type: ignore[arg-type]
    )
    app.dependency_overrides[get_embedding_service] = lambda: StubEmbeddingService()
    app.dependency_overrides[get_index_queue_worker] = lambda: stub_worker
    app.dependency_overrides[get_knowledge_indexer] = lambda: stub_indexer
    app.dependency_overrides[get_knowledge_retriever] = lambda: StubRetriever()

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        ingest_resp = await client.post(
            "/api/v1/knowledge/ingest",
            headers=TEST_HEADERS,
            json={
                "filename": "policy.md",
                "text_content": "# SOP\nVerify customer KYC before contract.",
                "module": "policy",
                "permissions": ["sales_manager"],
            },
        )
        assert ingest_resp.status_code == 200
        assert ingest_resp.json()["module"] == "policy"

        evt_resp = await client.post(
            "/api/v1/knowledge/events/erp-change",
            headers=TEST_HEADERS,
            json={
                "module": "shipment",
                "entity_id": "25",
                "action": "updated",
                "company_id": 2,
            },
        )
        assert evt_resp.status_code == 200
        parsed_job = IndexJobResponse(**evt_resp.json())
        assert parsed_job.module == "shipment"
        assert parsed_job.status == "queued"

        search_resp = await client.post(
            "/api/v1/knowledge/search",
            headers={
                **TEST_HEADERS,
                "X-Company-ID": "2",
                "X-User-Role": "sales_executive",
                "X-User-Permissions": "contracts.read,shipments.read",
            },
            json={"query": "Dubai shipment"},
        )
        assert search_resp.status_code == 200
        assert captured_filters[-1].company_id == 2
        assert "contracts.read" in (captured_filters[-1].user_permissions or [])
        assert "sales_executive" in (captured_filters[-1].user_permissions or [])

        metrics_resp = await client.get(
            "/api/v1/knowledge/metrics",
            headers=TEST_HEADERS,
        )
        assert metrics_resp.status_code == 200
        metrics_body = metrics_resp.json()
        assert metrics_body["index_status"]["total_documents"] == 5
        assert "embedding_telemetry" in metrics_body
        assert metrics_body["worker_health"]["enabled"] is True
