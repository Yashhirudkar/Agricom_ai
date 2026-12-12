"""SQLAlchemy 2 Async Declarative Base reserved for the PostgreSQL `ai` schema."""

from __future__ import annotations

from sqlalchemy import MetaData
from sqlalchemy.orm import DeclarativeBase


class AiBase(DeclarativeBase):
    """Base ORM class targeting the isolated `ai` schema in future phases.

    Phase 2A intentionally registers zero tables or migrations.
    """

    metadata = MetaData(schema="ai")
