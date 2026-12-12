"""In-memory RAM conversation store (Phase 2B — zero database persistence)."""

from __future__ import annotations

import asyncio
import uuid
from collections import OrderedDict

from app.models.schemas.chat import MemoryTurn


class InMemoryConversationStore:
    """Bounded RAM-only conversation history keyed by conversation_id."""

    def __init__(self, *, max_conversations: int = 1000, max_turns: int = 20) -> None:
        self._max_conversations = max_conversations
        self._max_turns = max_turns
        self._conversations: OrderedDict[str, list[MemoryTurn]] = OrderedDict()
        self._lock = asyncio.Lock()

    async def resolve_id(self, conversation_id: str | None) -> str:
        """Return provided conversation_id or allocate a new UUID string."""
        return conversation_id or str(uuid.uuid4())

    async def get_history(self, conversation_id: str) -> list[MemoryTurn]:
        """Return a shallow copy of stored turns without exposing internal list references."""
        async with self._lock:
            turns = self._conversations.get(conversation_id)
            if turns is None:
                return []
            self._conversations.move_to_end(conversation_id)
            return list(turns)

    async def append_exchange(
        self,
        conversation_id: str,
        *,
        user_message: str,
        model_response: str,
    ) -> None:
        """Append a completed user+model turn pair and enforce RAM capacity limits."""
        async with self._lock:
            turns = self._conversations.get(conversation_id)
            if turns is None:
                if len(self._conversations) >= self._max_conversations:
                    self._conversations.popitem(last=False)
                turns = []
                self._conversations[conversation_id] = turns
            else:
                self._conversations.move_to_end(conversation_id)

            turns.append(MemoryTurn(role="user", text=user_message))
            turns.append(MemoryTurn(role="model", text=model_response))

            max_items = self._max_turns * 2
            if len(turns) > max_items:
                del turns[:-max_items]

    async def count(self) -> int:
        async with self._lock:
            return len(self._conversations)

    async def clear(self) -> None:
        async with self._lock:
            self._conversations.clear()
