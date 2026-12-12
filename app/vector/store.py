"""pgvector cosine + lexical hybrid vector store over the PostgreSQL `ai` schema."""

from __future__ import annotations

import json
import re
import uuid
from typing import Any, Protocol

from sqlalchemy import text

from app.database.session import DatabaseManager
from app.models.schemas.knowledge import KnowledgeSearchHit, RetrievalFilters


class VectorStoreProtocol(Protocol):
    """Contract implemented by PgVectorStore and unit/integration test vector stores."""

    async def search(
        self,
        *,
        query_vector: list[float],
        query_text: str,
        top_k: int,
        score_threshold: float,
        hybrid: bool,
        hybrid_vector_weight: float,
        filters: RetrievalFilters,
        embedding_model: str,
        dimensions: int,
    ) -> list[KnowledgeSearchHit]: ...

    async def search_lexical_only(
        self,
        *,
        query_text: str,
        top_k: int,
        filters: RetrievalFilters,
    ) -> list[KnowledgeSearchHit]: ...


def _vector_literal(values: list[float]) -> str:
    formatted = ",".join(f"{float(v):.8f}" for v in values)
    return f"[{formatted}]"


_LEXICAL_STOPWORDS = frozenset(
    {
        "all",
        "and",
        "are",
        "about",
        "can",
        "explain",
        "for",
        "from",
        "give",
        "how",
        "list",
        "me",
        "related",
        "show",
        "tell",
        "that",
        "the",
        "their",
        "them",
        "these",
        "this",
        "those",
        "what",
        "where",
        "which",
        "with",
    }
)


def _or_tsquery_text(query_text: str) -> str:
    tokens = [
        tok
        for tok in re.findall(r"[a-zA-Z0-9]{2,}", query_text.lower())
        if tok not in _LEXICAL_STOPWORDS
    ]
    if not tokens:
        tokens = re.findall(r"[a-zA-Z0-9]+", query_text.lower())
    return " | ".join(dict.fromkeys(tokens)) or "erp"


class PgVectorStore:
    """Executes cosine pgvector similarity + optional full-text hybrid ranking in PostgreSQL."""

    def __init__(self, database: DatabaseManager) -> None:
        self._database = database

    def _build_where(self, filters: RetrievalFilters) -> tuple[list[str], dict[str, Any]]:
        where_clauses = [
            "d.deleted_at IS NULL",
            "d.index_status = 'indexed'",
        ]
        params: dict[str, Any] = {}
        if filters.company_id is not None:
            where_clauses.append("d.company_id = :company_id")
            params["company_id"] = filters.company_id
        if filters.module:
            where_clauses.append("d.module = :module")
            params["module"] = filters.module
        if filters.modules:
            where_clauses.append("d.module = ANY(:modules)")
            params["modules"] = list(filters.modules)
        if filters.entity_type:
            where_clauses.append("d.entity_type = :entity_type")
            params["entity_type"] = filters.entity_type
        if filters.customer_id is not None:
            where_clauses.append(
                "((d.entity_type = 'customer' AND d.entity_id = :customer_id) "
                "OR d.metadata_json->>'customer_id' = :customer_id)"
            )
            params["customer_id"] = str(filters.customer_id)
        if filters.shipment_id is not None:
            where_clauses.append(
                "((d.entity_type = 'shipment' AND d.entity_id = :shipment_id) "
                "OR d.metadata_json->>'shipment_id' = :shipment_id)"
            )
            params["shipment_id"] = str(filters.shipment_id)
        if filters.invoice_id is not None:
            where_clauses.append(
                "((d.entity_type = 'invoice' AND d.entity_id = :invoice_id) "
                "OR d.metadata_json->>'invoice_id' = :invoice_id)"
            )
            params["invoice_id"] = str(filters.invoice_id)
        if filters.contract_id is not None:
            where_clauses.append(
                "((d.entity_type IN ('sales_contract', 'purchase_contract') "
                "AND d.entity_id = :contract_id) "
                "OR d.metadata_json->>'contract_id' = :contract_id "
                "OR d.metadata_json->>'sales_contract_id' = :contract_id "
                "OR d.metadata_json->>'purchase_contract_id' = :contract_id)"
            )
            params["contract_id"] = str(filters.contract_id)
        if filters.tags:
            where_clauses.append("d.tags ?| :tags")
            params["tags"] = [t.lower() for t in filters.tags]
        if filters.date_from is not None:
            where_clauses.append("COALESCE(d.source_updated_at, d.updated_at) >= :date_from")
            params["date_from"] = filters.date_from
        if filters.date_to is not None:
            where_clauses.append("COALESCE(d.source_updated_at, d.updated_at) <= :date_to")
            params["date_to"] = filters.date_to
        if filters.metadata_match:
            where_clauses.append("d.metadata_json @> CAST(:metadata_match AS jsonb)")
            params["metadata_match"] = json.dumps(filters.metadata_match)
        if filters.user_permissions and "*" not in filters.user_permissions:
            where_clauses.append(
                "(NOT (d.metadata_json ? 'permissions') "
                "OR jsonb_array_length(COALESCE(d.metadata_json->'permissions', '[]'::jsonb)) = 0 "
                "OR EXISTS (SELECT 1 FROM jsonb_array_elements_text("
                "d.metadata_json->'permissions') p "
                "WHERE p = ANY(:user_permissions)))"
            )
            params["user_permissions"] = list(filters.user_permissions)
        return where_clauses, params

    async def search_lexical_only(
        self,
        *,
        query_text: str,
        top_k: int,
        filters: RetrievalFilters,
    ) -> list[KnowledgeSearchHit]:
        """Fallback PostgreSQL FTS + trigram search when embedding quota is exhausted."""
        where_clauses, params = self._build_where(filters)
        params.update(
            {
                "query_text": query_text,
                "or_tsquery": _or_tsquery_text(query_text),
                "top_k": top_k,
            }
        )
        where_sql = " AND ".join(where_clauses)
        lexical_expr = "COALESCE(c.chunk_text, '') || ' ' || COALESCE(d.title, '')"
        query_sql = text(
            f"""
            SELECT
                c.id AS chunk_id,
                d.id AS document_id,
                d.company_id,
                d.module,
                d.entity_type,
                d.entity_id,
                d.title,
                c.chunk_index,
                c.chunk_text,
                c.token_count,
                d.tags,
                c.metadata_json,
                CAST(0.0 AS double precision) AS similarity_score,
                CAST(
                    (
                        0.70 * LEAST(
                            1.0,
                            ts_rank_cd(
                                to_tsvector('english', {lexical_expr}),
                                to_tsquery('english', :or_tsquery)
                            ) / (
                                ts_rank_cd(
                                    to_tsvector('english', {lexical_expr}),
                                    to_tsquery('english', :or_tsquery)
                                ) + 1.0
                            )
                        )
                        + 0.30 * COALESCE(similarity({lexical_expr}, :query_text), 0.0)
                    ) AS double precision
                ) AS lexical_score,
                CAST(
                    LEAST(
                        1.0,
                        ts_rank_cd(
                            to_tsvector('english', {lexical_expr}),
                            to_tsquery('english', :or_tsquery)
                        ) + COALESCE(similarity({lexical_expr}, :query_text), 0.0)
                    ) AS double precision
                ) AS combined_score
            FROM ai.document_chunks c
            JOIN ai.documents d ON d.id = c.document_id
            WHERE {where_sql}
              AND (
                  to_tsvector('english', {lexical_expr})
                  @@ to_tsquery('english', :or_tsquery)
                  OR similarity({lexical_expr}, :query_text) >= 0.12
              )
            ORDER BY combined_score DESC, lexical_score DESC
            LIMIT :top_k
            """
        )
        async with self._database.session_factory() as session:
            rows = (await session.execute(query_sql, params)).mappings().all()

        return [
            KnowledgeSearchHit(
                chunk_id=uuid.UUID(str(row["chunk_id"])),
                document_id=uuid.UUID(str(row["document_id"])),
                company_id=row["company_id"],
                module=row["module"],
                entity_type=row["entity_type"],
                entity_id=row["entity_id"],
                title=row["title"],
                chunk_index=int(row["chunk_index"]),
                chunk_text=row["chunk_text"],
                similarity_score=0.0,
                lexical_score=round(float(row["lexical_score"]), 4),
                combined_score=round(float(row["combined_score"]), 4),
                token_count=int(row["token_count"]),
                tags=list(row["tags"] or []),
                metadata=dict(row["metadata_json"] or {}),
            )
            for row in rows
        ]

    async def search(
        self,
        *,
        query_vector: list[float],
        query_text: str,
        top_k: int,
        score_threshold: float,
        hybrid: bool,
        hybrid_vector_weight: float,
        filters: RetrievalFilters,
        embedding_model: str,
        dimensions: int,
    ) -> list[KnowledgeSearchHit]:
        where_clauses = [
            "e.is_active = TRUE",
            "d.deleted_at IS NULL",
            "d.index_status = 'indexed'",
            "e.embedding_model = :embedding_model",
            "e.dimensions = :dimensions",
        ]
        params: dict[str, Any] = {
            "query_vector": _vector_literal(query_vector),
            "query_text": query_text,
            "embedding_model": embedding_model,
            "dimensions": dimensions,
            "vector_weight": float(hybrid_vector_weight) if hybrid else 1.0,
            "lexical_weight": float(1.0 - hybrid_vector_weight) if hybrid else 0.0,
            "hybrid_enabled": bool(hybrid),
            "candidate_limit": max(top_k * 4, 40),
            "top_k": top_k,
            "score_threshold": float(score_threshold),
        }

        if filters.company_id is not None:
            where_clauses.append("d.company_id = :company_id")
            params["company_id"] = filters.company_id
        if filters.module:
            where_clauses.append("d.module = :module")
            params["module"] = filters.module
        if filters.modules:
            where_clauses.append("d.module = ANY(:modules)")
            params["modules"] = list(filters.modules)
        if filters.entity_type:
            where_clauses.append("d.entity_type = :entity_type")
            params["entity_type"] = filters.entity_type
        if filters.customer_id is not None:
            where_clauses.append(
                "((d.entity_type = 'customer' AND d.entity_id = :customer_id) "
                "OR d.metadata_json->>'customer_id' = :customer_id)"
            )
            params["customer_id"] = str(filters.customer_id)
        if filters.shipment_id is not None:
            where_clauses.append(
                "((d.entity_type = 'shipment' AND d.entity_id = :shipment_id) "
                "OR d.metadata_json->>'shipment_id' = :shipment_id)"
            )
            params["shipment_id"] = str(filters.shipment_id)
        if filters.invoice_id is not None:
            where_clauses.append(
                "((d.entity_type = 'invoice' AND d.entity_id = :invoice_id) "
                "OR d.metadata_json->>'invoice_id' = :invoice_id)"
            )
            params["invoice_id"] = str(filters.invoice_id)
        if filters.contract_id is not None:
            where_clauses.append(
                "((d.entity_type IN ('sales_contract', 'purchase_contract') "
                "AND d.entity_id = :contract_id) "
                "OR d.metadata_json->>'contract_id' = :contract_id "
                "OR d.metadata_json->>'sales_contract_id' = :contract_id "
                "OR d.metadata_json->>'purchase_contract_id' = :contract_id)"
            )
            params["contract_id"] = str(filters.contract_id)
        if filters.tags:
            where_clauses.append("d.tags ?| :tags")
            params["tags"] = [t.lower() for t in filters.tags]
        if filters.date_from is not None:
            where_clauses.append("COALESCE(d.source_updated_at, d.updated_at) >= :date_from")
            params["date_from"] = filters.date_from
        if filters.date_to is not None:
            where_clauses.append("COALESCE(d.source_updated_at, d.updated_at) <= :date_to")
            params["date_to"] = filters.date_to
        if filters.metadata_match:
            where_clauses.append("d.metadata_json @> CAST(:metadata_match AS jsonb)")
            params["metadata_match"] = json.dumps(filters.metadata_match)
        if filters.user_permissions and "*" not in filters.user_permissions:
            where_clauses.append(
                "(NOT (d.metadata_json ? 'permissions') "
                "OR jsonb_array_length(COALESCE(d.metadata_json->'permissions', '[]'::jsonb)) = 0 "
                "OR EXISTS (SELECT 1 FROM jsonb_array_elements_text("
                "d.metadata_json->'permissions') p "
                "WHERE p = ANY(:user_permissions)))"
            )
            params["user_permissions"] = list(filters.user_permissions)

        where_sql = " AND ".join(where_clauses)
        lexical_expr = "COALESCE(c.chunk_text, '') || ' ' || COALESCE(d.title, '')"
        lexical_score_sql = f"""
            CAST(
                (
                    0.70 * LEAST(
                        1.0,
                        ts_rank_cd(
                            to_tsvector('english', {lexical_expr}),
                            plainto_tsquery('english', :query_text)
                        ) / (
                            ts_rank_cd(
                                to_tsvector('english', {lexical_expr}),
                                plainto_tsquery('english', :query_text)
                            ) + 1.0
                        )
                    )
                    + 0.30 * COALESCE(
                        similarity({lexical_expr}, :query_text),
                        0.0
                    )
                ) AS double precision
            )
        """
        query_sql = text(
            f"""
            WITH vector_candidates AS (
                SELECT
                    c.id AS chunk_id,
                    d.id AS document_id,
                    d.company_id,
                    d.module,
                    d.entity_type,
                    d.entity_id,
                    d.title,
                    c.chunk_index,
                    c.chunk_text,
                    c.token_count,
                    d.tags,
                    c.metadata_json,
                    CAST(
                        GREATEST(
                            0.0,
                            LEAST(1.0, 1.0 - (e.embedding <=> CAST(:query_vector AS vector)))
                        ) AS double precision
                    ) AS similarity_score,
                    CASE
                        WHEN :hybrid_enabled THEN {lexical_score_sql}
                        ELSE CAST(0.0 AS double precision)
                    END AS lexical_score,
                    EXP(
                        -GREATEST(
                            0.0,
                            EXTRACT(
                                EPOCH FROM (NOW() - COALESCE(d.source_updated_at, d.updated_at))
                            )
                        ) / 2592000.0
                    ) AS recency_score,
                    CASE
                        WHEN LOWER(COALESCE(d.metadata_json->>'priority', 'normal')) = 'high'
                            THEN 1.0
                        WHEN d.module IN (
                            'sales_contract',
                            'shipment',
                            'export_invoice',
                            'policy',
                            'sop'
                        )
                            THEN 0.7
                        ELSE 0.4
                    END AS priority_score,
                    ROW_NUMBER() OVER (
                        ORDER BY e.embedding <=> CAST(:query_vector AS vector)
                    ) AS vec_rank,
                    NULL::bigint AS lex_rank
                FROM ai.embeddings e
                JOIN ai.document_chunks c ON c.id = e.chunk_id
                JOIN ai.documents d ON d.id = c.document_id
                WHERE {where_sql}
                ORDER BY e.embedding <=> CAST(:query_vector AS vector)
                LIMIT :candidate_limit
            ),
            lexical_candidates AS (
                SELECT
                    c.id AS chunk_id,
                    d.id AS document_id,
                    d.company_id,
                    d.module,
                    d.entity_type,
                    d.entity_id,
                    d.title,
                    c.chunk_index,
                    c.chunk_text,
                    c.token_count,
                    d.tags,
                    c.metadata_json,
                    CAST(
                        GREATEST(
                            0.0,
                            LEAST(1.0, 1.0 - (e.embedding <=> CAST(:query_vector AS vector)))
                        ) AS double precision
                    ) AS similarity_score,
                    {lexical_score_sql} AS lexical_score,
                    EXP(
                        -GREATEST(
                            0.0,
                            EXTRACT(
                                EPOCH FROM (NOW() - COALESCE(d.source_updated_at, d.updated_at))
                            )
                        ) / 2592000.0
                    ) AS recency_score,
                    CASE
                        WHEN LOWER(COALESCE(d.metadata_json->>'priority', 'normal')) = 'high'
                            THEN 1.0
                        WHEN d.module IN (
                            'sales_contract',
                            'shipment',
                            'export_invoice',
                            'policy',
                            'sop'
                        )
                            THEN 0.7
                        ELSE 0.4
                    END AS priority_score,
                    NULL::bigint AS vec_rank,
                    ROW_NUMBER() OVER (
                        ORDER BY {lexical_score_sql} DESC
                    ) AS lex_rank
                FROM ai.embeddings e
                JOIN ai.document_chunks c ON c.id = e.chunk_id
                JOIN ai.documents d ON d.id = c.document_id
                WHERE :hybrid_enabled
                  AND {where_sql}
                  AND (
                      to_tsvector('english', {lexical_expr})
                      @@ plainto_tsquery('english', :query_text)
                      OR similarity({lexical_expr}, :query_text) >= 0.12
                  )
                ORDER BY lexical_score DESC
                LIMIT :candidate_limit
            ),
            merged_candidates AS (
                SELECT
                    chunk_id,
                    MAX(document_id::text)::uuid AS document_id,
                    MAX(company_id) AS company_id,
                    MAX(module) AS module,
                    MAX(entity_type) AS entity_type,
                    MAX(entity_id) AS entity_id,
                    MAX(title) AS title,
                    MAX(chunk_index) AS chunk_index,
                    MAX(chunk_text) AS chunk_text,
                    MAX(token_count) AS token_count,
                    (ARRAY_AGG(tags))[1] AS tags,
                    (ARRAY_AGG(metadata_json))[1] AS metadata_json,
                    MAX(similarity_score) AS similarity_score,
                    MAX(lexical_score) AS lexical_score,
                    MAX(recency_score) AS recency_score,
                    MAX(priority_score) AS priority_score,
                    MIN(vec_rank) AS vec_rank,
                    MIN(lex_rank) AS lex_rank
                FROM (
                    SELECT * FROM vector_candidates
                    UNION ALL
                    SELECT * FROM lexical_candidates
                ) u
                GROUP BY chunk_id
            ),
            scored AS (
                SELECT
                    *,
                    LEAST(
                        1.0,
                        (:vector_weight * similarity_score)
                        + (:lexical_weight * lexical_score)
                        + (
                            0.08 * (
                                COALESCE(1.0 / (60.0 + vec_rank), 0.0)
                                + COALESCE(1.0 / (60.0 + lex_rank), 0.0)
                            ) * 30.0
                        )
                        + (0.05 * recency_score)
                        + (0.03 * priority_score)
                    ) AS combined_score
                FROM merged_candidates
            )
            SELECT
                chunk_id,
                document_id,
                company_id,
                module,
                entity_type,
                entity_id,
                title,
                chunk_index,
                chunk_text,
                token_count,
                tags,
                metadata_json,
                similarity_score,
                lexical_score,
                combined_score
            FROM scored
            WHERE combined_score >= :score_threshold
            ORDER BY combined_score DESC, similarity_score DESC
            LIMIT :top_k
            """
        )

        async with self._database.session_factory() as session:
            rows = (await session.execute(query_sql, params)).mappings().all()

        return [
            KnowledgeSearchHit(
                chunk_id=uuid.UUID(str(row["chunk_id"])),
                document_id=uuid.UUID(str(row["document_id"])),
                company_id=row["company_id"],
                module=row["module"],
                entity_type=row["entity_type"],
                entity_id=row["entity_id"],
                title=row["title"],
                chunk_index=int(row["chunk_index"]),
                chunk_text=row["chunk_text"],
                similarity_score=round(float(row["similarity_score"]), 4),
                lexical_score=round(float(row["lexical_score"]), 4),
                combined_score=round(float(row["combined_score"]), 4),
                token_count=int(row["token_count"]),
                tags=list(row["tags"] or []),
                metadata=dict(row["metadata_json"] or {}),
            )
            for row in rows
        ]
