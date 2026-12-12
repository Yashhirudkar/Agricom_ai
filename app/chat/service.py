"""Chat orchestration service routed through ERP-First Agent & Multi-LLM Router."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from google.genai import types as genai_types

from app.agent.orchestrator import ERPAgentOrchestrator
from app.config.settings import Settings
from app.core.exceptions import AppError, ExternalServiceError, ValidationAppError
from app.core.logging import get_logger, log_ai_event
from app.llm.models import LLMMessage, LLMRequest, TaskType
from app.llm.providers.gemini import GeminiProvider
from app.llm.router import LLMRouter
from app.memory.in_memory_store import InMemoryConversationStore
from app.models.schemas.chat import (
    ChatResponse,
    CountTokensResponse,
    TokenUsage,
)
from app.models.schemas.common import DependencyCheckResult
from app.services.gemini_client import GeminiClient
from app.tools.permissions import ToolExecutionContext

logger = get_logger("agricom.ai.chat")


@dataclass(slots=True)
class ChatStreamEvent:
    event: str
    data: dict[str, Any]


class ChatService:
    """Handles ERP-first agent orchestration, multi-turn RAM chat, streaming, tokens & health."""

    def __init__(
        self,
        *,
        settings: Settings,
        memory_store: InMemoryConversationStore,
        llm_router: LLMRouter | None = None,
        gemini_client: GeminiClient | None = None,
        erp_agent: ERPAgentOrchestrator | None = None,
    ) -> None:
        self._settings = settings
        self._memory = memory_store
        self._erp_agent = erp_agent
        if llm_router is not None:
            self._router = llm_router
        elif gemini_client is not None:
            self._router = LLMRouter(
                settings=settings,
                providers=[GeminiProvider(settings, gemini_client)],
            )
        else:
            raise ValueError("Either llm_router or gemini_client must be provided.")

    def _validate_message_length(self, message: str) -> str:
        cleaned = message.strip()
        if not cleaned:
            raise ValidationAppError(
                "Message cannot be empty.",
                error_code="EMPTY_MESSAGE",
            )
        if len(cleaned) > self._settings.chat_max_message_chars:
            raise ValidationAppError(
                f"Message exceeds maximum allowed length of "
                f"{self._settings.chat_max_message_chars} characters.",
                error_code="MESSAGE_TOO_LONG",
            )
        return cleaned

    async def _build_llm_request(
        self,
        conversation_id: str | None,
        user_message: str,
        *,
        task: TaskType = "chat",
        model: str | None = None,
    ) -> LLMRequest:
        history = await self._memory.get_history(conversation_id) if conversation_id else []
        messages: list[LLMMessage] = [
            LLMMessage(
                role="assistant" if turn.role == "model" else "user",
                content=turn.text,
            )
            for turn in history
        ]
        messages.append(LLMMessage(role="user", content=user_message))

        raw_gemini = [
            genai_types.Content(
                role=turn.role,
                parts=[genai_types.Part.from_text(text=turn.text)],
            )
            for turn in history
        ]
        raw_gemini.append(
            genai_types.Content(
                role="user",
                parts=[genai_types.Part.from_text(text=user_message)],
            )
        )

        return LLMRequest(
            messages=messages,
            model=model,
            task=task,
            raw_gemini_contents=raw_gemini,
        )

    async def send_message(
        self,
        *,
        message: str,
        conversation_id: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        task: TaskType = "chat",
        context: ToolExecutionContext | None = None,
    ) -> ChatResponse:
        """Route ERP queries through ERPAgentOrchestrator first, else general LLMRouter."""
        cleaned_message = self._validate_message_length(message)
        conv_id = await self._memory.resolve_id(conversation_id)
        started = time.perf_counter()

        if self._erp_agent is not None:
            agent_ctx = context or ToolExecutionContext(correlation_id=conv_id)
            agent_res = await self._erp_agent.handle_query(
                message=cleaned_message,
                conversation_id=conv_id,
                context=agent_ctx,
                preferred_provider=provider,
                model=model,
                task=task,
            )
            if agent_res is not None:
                latency_ms = round((time.perf_counter() - started) * 1000, 2)
                await self._memory.append_exchange(
                    conv_id,
                    user_message=cleaned_message,
                    model_response=agent_res.response_text,
                )
                return ChatResponse(
                    response=agent_res.response_text,
                    conversation_id=conv_id,
                    model=agent_res.model,
                    provider=agent_res.provider,
                    fallback_used=agent_res.fallback_used,
                    fallback_from=agent_res.fallback_from,
                    attempts=agent_res.attempts,
                    erp_tools_used=agent_res.tools_executed,
                    erp_records_count=agent_res.records_returned,
                    checkpoint_id=agent_res.checkpoint_id,
                    approval_status=agent_res.approval_status,
                    pending_action=agent_res.pending_action,
                    self_reflection=agent_res.self_reflection,
                    confidence=agent_res.confidence,
                    usage=TokenUsage(
                        prompt_tokens=agent_res.prompt_tokens,
                        response_tokens=agent_res.response_tokens,
                        total_tokens=agent_res.total_tokens,
                    ),
                    latency_ms=latency_ms,
                )

        llm_req = await self._build_llm_request(
            conv_id,
            cleaned_message,
            task=task,
            model=model,
        )

        try:
            result = await self._router.generate(llm_req, preferred_provider=provider)
        except Exception as exc:
            latency_ms = round((time.perf_counter() - started) * 1000, 2)
            error_code = exc.error_code if isinstance(exc, AppError) else type(exc).__name__
            logger.error(
                "chat_send_failed",
                conversation_id=conv_id,
                provider=provider or self._router.active_provider,
                latency_ms=latency_ms,
                error_code=error_code,
            )
            log_ai_event(
                event_name="llm_chat_completed",
                category="chat",
                status="error",
                duration_ms=latency_ms,
                metadata={
                    "conversation_id": conv_id,
                    "provider": provider or self._router.active_provider,
                    "error_code": error_code,
                },
            )
            raise

        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        await self._memory.append_exchange(
            conv_id,
            user_message=cleaned_message,
            model_response=result.text,
        )

        logger.info(
            "chat_send_succeeded",
            conversation_id=conv_id,
            provider=result.provider,
            model=result.model,
            fallback_used=result.fallback_used,
            latency_ms=latency_ms,
            total_tokens=result.usage.total_tokens,
        )
        return ChatResponse(
            response=result.text,
            conversation_id=conv_id,
            model=result.model,
            provider=result.provider,
            fallback_used=result.fallback_used,
            fallback_from=result.fallback_from,
            attempts=result.attempts,
            usage=result.usage,
            latency_ms=latency_ms,
        )

    async def stream_message(
        self,
        *,
        message: str,
        conversation_id: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        task: TaskType = "chat",
        context: ToolExecutionContext | None = None,
    ) -> AsyncIterator[ChatStreamEvent]:
        """Stream response deltas via ERP-First Agent or LLMRouter SSE."""
        cleaned_message = self._validate_message_length(message)
        conv_id = await self._memory.resolve_id(conversation_id)
        started = time.perf_counter()

        provider_used = provider or self._router.active_provider
        model_used = model or self._router.active_model
        fallback_used = False
        fallback_from: str | None = None
        accumulated_parts: list[str] = []
        final_usage = TokenUsage()
        chunk_index = 0
        start_emitted = False
        final_meta: dict[str, Any] = {}

        try:
            stream_iter = None
            if self._erp_agent is not None:
                agent_ctx = context or ToolExecutionContext(correlation_id=conv_id)
                stream_iter = await self._erp_agent.stream_query(
                    message=cleaned_message,
                    conversation_id=conv_id,
                    context=agent_ctx,
                    preferred_provider=provider,
                    model=model,
                    task=task,
                )

            if stream_iter is None:
                llm_req = await self._build_llm_request(
                    conv_id,
                    cleaned_message,
                    task=task,
                    model=model,
                )
                stream_iter = self._router.stream(llm_req, preferred_provider=provider)

            async for chunk in stream_iter:
                provider_used = chunk.provider or provider_used
                model_used = chunk.model or model_used
                fallback_used = chunk.fallback_used
                fallback_from = chunk.fallback_from
                if not start_emitted:
                    start_emitted = True
                    yield ChatStreamEvent(
                        event="start",
                        data={
                            "conversation_id": conv_id,
                            "provider": provider_used,
                            "model": model_used,
                            "fallback_used": fallback_used,
                            "fallback_from": fallback_from,
                        },
                    )
                if chunk.usage is not None:
                    final_usage = chunk.usage
                if getattr(chunk, "event_type", None):
                    yield ChatStreamEvent(
                        event=str(chunk.event_type),
                        data=dict(getattr(chunk, "event_data", None) or {}),
                    )
                elif isinstance(getattr(chunk, "event_data", None), dict):
                    final_meta.update(chunk.event_data)  # type: ignore[arg-type]
                if chunk.text:
                    accumulated_parts.append(chunk.text)
                    yield ChatStreamEvent(
                        event="delta",
                        data={"text": chunk.text, "index": chunk_index},
                    )
                    chunk_index += 1
        except Exception as exc:
            latency_ms = round((time.perf_counter() - started) * 1000, 2)
            error_code = exc.error_code if isinstance(exc, AppError) else type(exc).__name__
            logger.error(
                "chat_stream_failed",
                conversation_id=conv_id,
                provider=provider_used,
                model=model_used,
                latency_ms=latency_ms,
                error_code=error_code,
            )
            yield ChatStreamEvent(
                event="error",
                data={
                    "error_code": error_code,
                    "message": str(exc),
                    "conversation_id": conv_id,
                },
            )
            return

        if not start_emitted:
            yield ChatStreamEvent(
                event="start",
                data={
                    "conversation_id": conv_id,
                    "provider": provider_used,
                    "model": model_used,
                    "fallback_used": fallback_used,
                    "fallback_from": fallback_from,
                },
            )

        full_text = "".join(accumulated_parts)
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        await self._memory.append_exchange(
            conv_id,
            user_message=cleaned_message,
            model_response=full_text,
        )

        yield ChatStreamEvent(
            event="done",
            data=ChatResponse(
                response=full_text,
                conversation_id=conv_id,
                model=model_used,
                provider=provider_used,
                fallback_used=fallback_used,
                fallback_from=fallback_from,
                erp_tools_used=list(final_meta.get("erp_tools_used") or []),
                erp_records_count=final_meta.get("erp_records_count"),
                checkpoint_id=final_meta.get("checkpoint_id"),
                approval_status=final_meta.get("approval_status"),
                pending_action=final_meta.get("pending_action"),
                self_reflection=final_meta.get("self_reflection"),
                confidence=final_meta.get("confidence"),
                usage=final_usage,
                latency_ms=latency_ms,
            ).model_dump(mode="json"),
        )

    async def count_tokens(
        self,
        *,
        message: str,
        conversation_id: str | None = None,
        provider: str | None = None,
    ) -> CountTokensResponse:
        """Count prompt tokens via LLMRouter."""
        cleaned_message = self._validate_message_length(message)
        llm_req = await self._build_llm_request(conversation_id, cleaned_message)

        try:
            prov_used, model_used, total = await self._router.count_tokens(
                llm_req,
                preferred_provider=provider,
            )
        except AppError:
            raise
        except Exception as exc:
            raise ExternalServiceError(
                f"Token counting failed: {exc}",
                error_code="LLM_TOKEN_COUNT_ERROR",
            ) from exc

        return CountTokensResponse(
            provider=prov_used,
            model=model_used,
            total_tokens=total,
            conversation_id=conversation_id,
        )

    async def health_check(self) -> DependencyCheckResult:
        """Check primary LLM provider connectivity."""
        active = self._router.get_provider(self._router.active_provider)
        if active is not None:
            return await active.health()
        return DependencyCheckResult(status="down", detail="No active provider configured.")

    async def approve_thread(
        self,
        *,
        conversation_id: str,
        approved: bool,
        reviewer: str | None = None,
    ) -> ChatResponse:
        if self._erp_agent is None:
            raise ValidationAppError(
                "ERP Agent orchestrator is not enabled.",
                error_code="AGENT_UNAVAILABLE",
            )
        started = time.perf_counter()
        agent_res = await self._erp_agent.approve_and_resume(
            conversation_id=conversation_id,
            approved=approved,
            reviewer=reviewer,
        )
        if agent_res is None:
            raise ValidationAppError(
                f"No paused workflow checkpoint found for '{conversation_id}'.",
                error_code="CHECKPOINT_NOT_FOUND",
            )
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        await self._memory.append_exchange(
            conversation_id,
            user_message=f"[approval:{'approved' if approved else 'rejected'}]",
            model_response=agent_res.response_text,
        )
        return ChatResponse(
            response=agent_res.response_text,
            conversation_id=conversation_id,
            model=agent_res.model,
            provider=agent_res.provider,
            fallback_used=agent_res.fallback_used,
            fallback_from=agent_res.fallback_from,
            attempts=agent_res.attempts,
            erp_tools_used=agent_res.tools_executed,
            erp_records_count=agent_res.records_returned,
            checkpoint_id=agent_res.checkpoint_id,
            approval_status=agent_res.approval_status,
            pending_action=agent_res.pending_action,
            self_reflection=agent_res.self_reflection,
            confidence=agent_res.confidence,
            usage=TokenUsage(
                prompt_tokens=agent_res.prompt_tokens,
                response_tokens=agent_res.response_tokens,
                total_tokens=agent_res.total_tokens,
            ),
            latency_ms=latency_ms,
        )

    async def get_thread_checkpoints(self, conversation_id: str) -> list[dict[str, Any]]:
        if self._erp_agent is None:
            return []
        return await self._erp_agent.get_thread_checkpoints(conversation_id)

    sendMessage = send_message
    streamMessage = stream_message
    countTokens = count_tokens
    healthCheck = health_check
