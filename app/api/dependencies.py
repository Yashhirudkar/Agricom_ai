"""FastAPI dependency injection providers sourced from app.state.container."""

from __future__ import annotations

from collections.abc import AsyncIterator

from fastapi import Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.service import ChatService
from app.core.container import ServiceContainer
from app.services.gemini_client import GeminiClient
from app.services.health_service import HealthService
from app.services.nestjs_client import NestJsClient
from app.tools.manager import ToolManager


def get_container(request: Request) -> ServiceContainer:
    """Resolve the application ServiceContainer created at startup."""
    return request.app.state.container


def get_health_service(request: Request) -> HealthService:
    return get_container(request).health_service


def get_nestjs_client(request: Request) -> NestJsClient:
    return get_container(request).nestjs_client


def get_gemini_client(request: Request) -> GeminiClient:
    return get_container(request).gemini_client


def get_chat_service(request: Request) -> ChatService:
    return get_container(request).chat_service


def get_llm_router(request: Request):
    return get_container(request).llm_router


def get_tool_manager(request: Request) -> ToolManager:
    return get_container(request).tool_manager


def get_embedding_service(request: Request):
    return get_container(request).embedding_service


def get_knowledge_indexer(request: Request):
    return get_container(request).knowledge_indexer


def get_index_queue_worker(request: Request):
    return get_container(request).index_queue_worker


def get_knowledge_retriever(request: Request):
    return get_container(request).knowledge_retriever


def get_context_builder(request: Request):
    return get_container(request).context_builder


def get_document_ingestor(request: Request):
    return get_container(request).document_ingestor


async def get_db_session(request: Request) -> AsyncIterator[AsyncSession]:
    """Provide an async PostgreSQL session for future AI repositories."""
    container = get_container(request)
    async for session in container.database.get_session():
        yield session
