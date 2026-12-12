"""Unit tests for InMemoryConversationStore and ChatService."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import pytest
from app.chat.service import ChatService
from app.config.settings import AppEnvironment, Settings
from app.core.exceptions import ValidationAppError
from app.memory.in_memory_store import InMemoryConversationStore
from app.models.schemas.chat import TokenUsage
from app.models.schemas.common import DependencyCheckResult
from app.services.gemini_client import GeminiGenerationResult, GeminiStreamChunk


class _StubGeminiClient:
    def __init__(self) -> None:
        self.received_contents: list[Any] = []
        self.fail_stream = False

    async def generate(self, contents: Any) -> GeminiGenerationResult:
        self.received_contents.append(contents)
        return GeminiGenerationResult(
            text="Hi there! How can Agricom AI help?",
            model="gemini-2.0-flash",
            usage=TokenUsage(prompt_tokens=12, response_tokens=8, total_tokens=20),
            finish_reason="STOP",
        )

    async def stream(self, contents: Any) -> AsyncIterator[GeminiStreamChunk]:
        self.received_contents.append(contents)
        yield GeminiStreamChunk(text="Hello ", model="gemini-2.0-flash")
        if self.fail_stream:
            raise RuntimeError("Simulated mid-stream error")
        yield GeminiStreamChunk(
            text="world!",
            model="gemini-2.0-flash",
            usage=TokenUsage(prompt_tokens=5, response_tokens=2, total_tokens=7),
            finish_reason="STOP",
        )

    async def count_tokens(self, contents: Any) -> int:
        return 14

    async def health_check(self) -> DependencyCheckResult:
        return DependencyCheckResult(status="up", latency_ms=3.2, detail="Mock OK")


def _settings() -> Settings:
    return Settings(
        app_env=AppEnvironment.TEST,
        api_keys=["test-key"],
        chat_max_message_chars=100,
        chat_max_history_turns=2,
        chat_max_conversations=10,
    )


@pytest.mark.asyncio
async def test_ram_conversation_store_lru_and_turn_limits() -> None:
    store = InMemoryConversationStore(max_conversations=2, max_turns=2)
    await store.append_exchange("c1", user_message="u1", model_response="m1")
    await store.append_exchange("c1", user_message="u2", model_response="m2")
    await store.append_exchange("c1", user_message="u3", model_response="m3")
    history = await store.get_history("c1")
    assert [t.text for t in history] == ["u2", "m2", "u3", "m3"]

    await store.append_exchange("c2", user_message="a", model_response="b")
    await store.append_exchange("c3", user_message="x", model_response="y")
    assert await store.count() == 2
    assert await store.get_history("c1") == []


@pytest.mark.asyncio
async def test_chat_service_multi_turn_ram_context_and_camel_aliases() -> None:
    stub_gemini = _StubGeminiClient()
    store = InMemoryConversationStore(max_conversations=10, max_turns=10)
    service = ChatService(
        settings=_settings(),
        gemini_client=stub_gemini,  # type: ignore[arg-type]
        memory_store=store,
    )

    r1 = await service.sendMessage(message="Hello", conversation_id="conv-ram-1")
    assert r1.response == "Hi there! How can Agricom AI help?"
    assert r1.conversation_id == "conv-ram-1"
    assert len(stub_gemini.received_contents[0]) == 1

    await service.send_message(message="Follow up", conversation_id="conv-ram-1")
    # Second turn should carry prior user+model turn + new user prompt = 3 Content messages
    assert len(stub_gemini.received_contents[1]) == 3


@pytest.mark.asyncio
async def test_chat_service_validates_empty_and_too_long_message() -> None:
    stub_gemini = _StubGeminiClient()
    service = ChatService(
        settings=_settings(),
        gemini_client=stub_gemini,  # type: ignore[arg-type]
        memory_store=InMemoryConversationStore(),
    )

    with pytest.raises(ValidationAppError) as empty_exc:
        await service.send_message(message="   ")
    assert empty_exc.value.error_code == "EMPTY_MESSAGE"

    with pytest.raises(ValidationAppError) as long_exc:
        await service.send_message(message="x" * 101)
    assert long_exc.value.error_code == "MESSAGE_TOO_LONG"


@pytest.mark.asyncio
async def test_chat_service_stream_tokens_and_health() -> None:
    stub_gemini = _StubGeminiClient()
    store = InMemoryConversationStore()
    service = ChatService(
        settings=_settings(),
        gemini_client=stub_gemini,  # type: ignore[arg-type]
        memory_store=store,
    )

    events = [
        ev
        async for ev in service.streamMessage(
            message="Stream hi", conversation_id="conv-stream"
        )
    ]
    assert [e.event for e in events] == ["start", "delta", "delta", "done"]
    assert events[-1].data["response"] == "Hello world!"
    assert len(await store.get_history("conv-stream")) == 2

    tokens = await service.countTokens(message="Hello", conversation_id="conv-stream")
    assert tokens.total_tokens == 14

    health = await service.healthCheck()
    assert health.status == "up"
