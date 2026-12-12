"""Generic async repository foundation for future `ai` schema tables."""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.base import AiBase


class BaseRepository[ModelT: AiBase]:
    """Minimal typed async repository wrapper over SQLAlchemy AsyncSession."""

    def __init__(self, session: AsyncSession, model: type[ModelT]) -> None:
        self._session = session
        self._model = model

    async def get_by_id(self, entity_id: object) -> ModelT | None:
        return await self._session.get(self._model, entity_id)

    async def list_all(self, *, limit: int = 100, offset: int = 0) -> list[ModelT]:
        stmt = select(self._model).limit(limit).offset(offset)
        result = await self._session.execute(stmt)
        return list(result.scalars().all())
