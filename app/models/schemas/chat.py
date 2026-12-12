"""Pydantic v2 request and response models for Multi-LLM chat and token counting."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class TokenUsage(BaseModel):
    prompt_tokens: int = Field(default=0, ge=0)
    response_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)


class ChatRequest(BaseModel):
    message: str = Field(description="Non-empty user prompt sent to the LLM Router.")
    conversation_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        description="Optional RAM conversation identifier for multi-turn context.",
    )
    provider: Literal["gemini", "openai", "groq", "openrouter"] | None = Field(
        default=None,
        description="Optional preferred provider override.",
    )
    model: str | None = Field(
        default=None,
        min_length=1,
        max_length=160,
        description="Optional model override within selected provider.",
    )
    task: Literal["chat", "reasoning", "rag", "summary", "vision"] = Field(
        default="chat",
        description="Workload hint for automatic provider selection.",
    )

    @field_validator("message")
    @classmethod
    def _validate_message_not_empty(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("Message cannot be empty or whitespace only.")
        return trimmed

    @field_validator("conversation_id")
    @classmethod
    def _validate_conversation_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("conversation_id cannot be blank whitespace.")
        return trimmed


class ChatResponse(BaseModel):
    response: str
    conversation_id: str
    model: str
    provider: str = "gemini"
    fallback_used: bool = False
    fallback_from: str | None = None
    attempts: int = Field(default=1, ge=1)
    erp_tools_used: list[str] = Field(default_factory=list)
    erp_records_count: int | None = None
    checkpoint_id: str | None = None
    approval_status: str | None = None
    pending_action: dict[str, Any] | None = None
    self_reflection: dict[str, Any] | None = None
    confidence: dict[str, Any] | None = None
    usage: TokenUsage | None = None
    latency_ms: float = Field(ge=0.0)


class ChatApprovalRequest(BaseModel):
    conversation_id: str = Field(min_length=1, max_length=128)
    approved: bool = True
    reviewer: str | None = None


class CountTokensRequest(BaseModel):
    message: str
    conversation_id: str | None = Field(default=None, min_length=1, max_length=128)
    provider: Literal["gemini", "openai", "groq", "openrouter"] | None = None

    @field_validator("message")
    @classmethod
    def _validate_message_not_empty(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("Message cannot be empty or whitespace only.")
        return trimmed


class CountTokensResponse(BaseModel):
    provider: str = "gemini"
    model: str
    total_tokens: int = Field(ge=0)
    conversation_id: str | None = None


class MemoryTurn(BaseModel):
    role: Literal["user", "model"]
    text: str
