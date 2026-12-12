"""Async PostgreSQL `ai` schema and `pgvector` (HNSW & IVFFLAT) migration runner."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

import app.models.ai_models  # noqa: F401 - register all `ai.*` tables in AiBase.metadata
from app.config.settings import Settings
from app.core.logging import get_logger
from app.database.base import AiBase

logger = get_logger("agricom.ai.migrations")

MIGRATION_STEPS: tuple[tuple[str, str], ...] = (
    ("0001", "enable_pgvector_and_create_ai_schema_tables"),
    ("0002", "create_pgvector_cosine_and_lexical_indexes"),
    ("0003", "verify_and_align_embedding_dimensions"),
)


@dataclass(slots=True)
class MigrationResult:
    applied_versions: list[str]
    vector_index_type: str
    dimensions: int


class AiMigrationRunner:
    """Versioned, idempotent migration manager restricted strictly to PostgreSQL `ai` schema."""

    def __init__(self, engine: AsyncEngine, settings: Settings) -> None:
        self._engine = engine
        self._settings = settings

    def _vector_ops_class(self) -> str:
        mapping = {
            "cosine": "vector_cosine_ops",
            "l2": "vector_l2_ops",
            "inner_product": "vector_ip_ops",
        }
        return mapping.get(self._settings.vector_distance_metric, "vector_cosine_ops")

    def build_vector_index_sql(
        self,
        *,
        index_type: Literal["hnsw", "ivfflat"] | None = None,
    ) -> str:
        """Generate PostgreSQL pgvector cosine HNSW or IVFFLAT DDL on `ai.embeddings`."""
        selected = index_type or self._settings.vector_index_type
        ops = self._vector_ops_class()
        if selected == "ivfflat":
            return (
                f"CREATE INDEX IF NOT EXISTS ix_ai_embeddings_vec_ivfflat "
                f"ON ai.embeddings USING ivfflat (embedding {ops}) "
                f"WITH (lists = {self._settings.vector_ivfflat_lists}) "
                f"WHERE is_active = true"
            )
        return (
            f"CREATE INDEX IF NOT EXISTS ix_ai_embeddings_vec_hnsw "
            f"ON ai.embeddings USING hnsw (embedding {ops}) "
            f"WITH (m = {self._settings.vector_hnsw_m}, "
            f"ef_construction = {self._settings.vector_hnsw_ef_construction}) "
            f"WHERE is_active = true"
        )

    async def _ensure_tracking_table(self, conn: AsyncConnection) -> None:
        await conn.execute(text("CREATE SCHEMA IF NOT EXISTS ai"))
        await conn.execute(
            text(
                """
                CREATE TABLE IF NOT EXISTS ai.schema_migrations (
                    version VARCHAR(32) PRIMARY KEY,
                    name VARCHAR(255) NOT NULL,
                    applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
                """
            )
        )

    async def get_applied_versions(self) -> list[str]:
        async with self._engine.begin() as conn:
            await self._ensure_tracking_table(conn)
            result = await conn.execute(
                text("SELECT version FROM ai.schema_migrations ORDER BY version ASC")
            )
            return [str(row[0]) for row in result.fetchall()]

    async def upgrade(
        self,
        *,
        index_type: Literal["hnsw", "ivfflat"] | None = None,
    ) -> MigrationResult:
        """Enable pgvector, create `ai.*` tables, and build HNSW/IVFFLAT + GIN indexes."""
        selected_index = index_type or self._settings.vector_index_type
        applied_now: list[str] = []

        async with self._engine.begin() as conn:
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS pg_trgm"))
            await self._ensure_tracking_table(conn)

            existing = {
                str(r[0])
                for r in (
                    await conn.execute(text("SELECT version FROM ai.schema_migrations"))
                ).fetchall()
            }

            if "0001" not in existing:
                await conn.run_sync(AiBase.metadata.create_all)
                await conn.execute(
                    text(
                        "INSERT INTO ai.schema_migrations (version, name) "
                        "VALUES (:v, :n) ON CONFLICT (version) DO NOTHING"
                    ),
                    {"v": "0001", "n": MIGRATION_STEPS[0][1]},
                )
                applied_now.append("0001")

            if "0002" not in existing:
                await conn.execute(text(self.build_vector_index_sql(index_type=selected_index)))
                await conn.execute(
                    text(
                        "CREATE INDEX IF NOT EXISTS ix_ai_chunks_tsv_gin "
                        "ON ai.document_chunks USING gin (to_tsvector('english', chunk_text))"
                    )
                )
                await conn.execute(
                    text(
                        "CREATE INDEX IF NOT EXISTS ix_ai_chunks_trgm_gin "
                        "ON ai.document_chunks USING gin (chunk_text gin_trgm_ops)"
                    )
                )
                await conn.execute(
                    text(
                        "INSERT INTO ai.schema_migrations (version, name) "
                        "VALUES (:v, :n) ON CONFLICT (version) DO NOTHING"
                    ),
                    {"v": "0002", "n": MIGRATION_STEPS[1][1]},
                )
                applied_now.append("0002")

            await self._ensure_embedding_dimensions(
                conn,
                expected_dimensions=self._settings.vector_dimensions,
                index_type=selected_index,
            )
            if "0003" not in existing:
                await conn.execute(
                    text(
                        "INSERT INTO ai.schema_migrations (version, name) "
                        "VALUES (:v, :n) ON CONFLICT (version) DO NOTHING"
                    ),
                    {"v": "0003", "n": MIGRATION_STEPS[2][1]},
                )
                applied_now.append("0003")

        logger.info(
            "ai_migrations_upgraded",
            applied=applied_now,
            vector_index_type=selected_index,
            dimensions=self._settings.vector_dimensions,
        )
        return MigrationResult(
            applied_versions=applied_now,
            vector_index_type=selected_index,
            dimensions=self._settings.vector_dimensions,
        )

    async def _ensure_embedding_dimensions(
        self,
        conn: AsyncConnection,
        *,
        expected_dimensions: int,
        index_type: Literal["hnsw", "ivfflat"],
    ) -> bool:
        """Align `ai.embeddings.embedding` vector width with configured dimensions."""
        col_type = await conn.scalar(
            text(
                """
                SELECT format_type(a.atttypid, a.atttypmod)
                FROM pg_attribute a
                JOIN pg_class c ON c.oid = a.attrelid
                JOIN pg_namespace n ON n.oid = c.relnamespace
                WHERE n.nspname = 'ai'
                  AND c.relname = 'embeddings'
                  AND a.attname = 'embedding'
                  AND NOT a.attisdropped
                """
            )
        )
        expected_type = f"vector({int(expected_dimensions)})"
        if not col_type or str(col_type).lower() == expected_type:
            return False

        await conn.execute(text("DROP INDEX IF EXISTS ai.ix_ai_embeddings_vec_hnsw"))
        await conn.execute(text("DROP INDEX IF EXISTS ai.ix_ai_embeddings_vec_ivfflat"))
        await conn.execute(
            text("DELETE FROM ai.embeddings WHERE dimensions != :dims"),
            {"dims": int(expected_dimensions)},
        )
        await conn.execute(
            text(f"ALTER TABLE ai.embeddings ALTER COLUMN embedding TYPE {expected_type}")
        )
        await conn.execute(text(self.build_vector_index_sql(index_type=index_type)))
        logger.info(
            "ai_embedding_dimensions_aligned",
            previous_type=str(col_type),
            new_type=expected_type,
        )
        return True

    async def rebuild_vector_index(
        self,
        *,
        index_type: Literal["hnsw", "ivfflat"] | None = None,
    ) -> str:
        """Drop stale vector indexes on `ai.embeddings` and recreate HNSW or IVFFLAT."""
        selected = index_type or self._settings.vector_index_type
        ddl = self.build_vector_index_sql(index_type=selected)
        async with self._engine.begin() as conn:
            await conn.execute(text("DROP INDEX IF EXISTS ai.ix_ai_embeddings_vec_hnsw"))
            await conn.execute(text("DROP INDEX IF EXISTS ai.ix_ai_embeddings_vec_ivfflat"))
            await conn.execute(text(ddl))
        logger.info("ai_vector_index_rebuilt", vector_index_type=selected)
        return selected

    async def downgrade_all(self) -> None:
        """Drop all tables in the `ai` schema cleanly without touching `public`."""
        async with self._engine.begin() as conn:
            await conn.run_sync(AiBase.metadata.drop_all)
            await conn.execute(text("DROP TABLE IF EXISTS ai.schema_migrations"))
        logger.warning("ai_migrations_downgraded_all")
