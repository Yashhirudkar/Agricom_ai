"""Clean Dependency Injection container wired into FastAPI application state."""

from __future__ import annotations

import time
from dataclasses import dataclass

from app.agent.memory import ConversationAgentMemoryStore
from app.agent.orchestrator import ERPAgentOrchestrator
from app.chat.service import ChatService
from app.config.settings import Settings
from app.database.session import DatabaseManager
from app.embeddings.service import GeminiEmbeddingService
from app.erp_engine.dynamic_planner import DynamicErpIntelligenceEngine
from app.erp_engine.metadata_client import ErpMetadataRegistry
from app.erp_engine.validator import ErpResponseValidator
from app.llm.analytics import LLMAnalyticsTracker
from app.llm.health import ProviderHealthMonitor
from app.llm.router import LLMRouter, build_default_providers
from app.memory.in_memory_store import InMemoryConversationStore
from app.rag.chunker import RecursiveTextChunker
from app.rag.context_builder import ContextBuilder
from app.rag.document_ingestor import DocumentIngestor
from app.rag.processor import DocumentProcessor
from app.rag.retriever import KnowledgeRetriever
from app.repositories.knowledge import KnowledgeRepository
from app.services.dev_erp_auth import DevErpAuthManager
from app.services.gemini_client import GeminiClient
from app.services.health_service import HealthService
from app.services.nestjs_client import NestJsClient
from app.tools.manager import ToolManager
from app.vector.indexer import KnowledgeIndexer
from app.vector.queue_worker import IndexQueueWorker
from app.vector.store import PgVectorStore


@dataclass(slots=True)
class ServiceContainer:
    """Holds singleton/app-scoped infrastructure dependencies across AI phases."""

    settings: Settings
    database: DatabaseManager
    dev_erp_auth: DevErpAuthManager
    nestjs_client: NestJsClient
    gemini_client: GeminiClient
    llm_analytics: LLMAnalyticsTracker
    provider_health_monitor: ProviderHealthMonitor
    llm_router: LLMRouter
    conversation_store: InMemoryConversationStore
    agent_memory: ConversationAgentMemoryStore
    metadata_registry: ErpMetadataRegistry
    response_validator: ErpResponseValidator
    dynamic_erp_engine: DynamicErpIntelligenceEngine
    tool_manager: ToolManager
    erp_agent: ERPAgentOrchestrator
    chat_service: ChatService
    embedding_service: GeminiEmbeddingService
    knowledge_repository: KnowledgeRepository
    vector_store: PgVectorStore
    knowledge_indexer: KnowledgeIndexer
    document_ingestor: DocumentIngestor
    index_queue_worker: IndexQueueWorker
    knowledge_retriever: KnowledgeRetriever
    context_builder: ContextBuilder
    health_service: HealthService
    started_at_monotonic: float

    @classmethod
    def build(cls, settings: Settings) -> ServiceContainer:
        started_at = time.monotonic()
        database = DatabaseManager(settings)
        dev_erp_auth = DevErpAuthManager(settings)
        nestjs_client = NestJsClient(settings, dev_auth=dev_erp_auth)
        gemini_client = GeminiClient(settings)

        providers = build_default_providers(settings, gemini_client)
        llm_analytics = LLMAnalyticsTracker()
        provider_health_monitor = ProviderHealthMonitor(
            providers=providers,
            enabled=settings.enable_provider_healthcheck,
            interval_seconds=settings.provider_healthcheck_interval_seconds,
        )
        llm_router = LLMRouter(
            settings=settings,
            providers=providers,
            health_monitor=provider_health_monitor,
            analytics=llm_analytics,
        )

        conversation_store = InMemoryConversationStore(
            max_conversations=settings.chat_max_conversations,
            max_turns=settings.chat_max_history_turns,
        )
        agent_memory = ConversationAgentMemoryStore(
            max_conversations=settings.chat_max_conversations,
        )
        metadata_registry = ErpMetadataRegistry(nestjs_client)
        response_validator = ErpResponseValidator()
        dynamic_erp_engine = DynamicErpIntelligenceEngine(
            nestjs_client=nestjs_client,
            registry=metadata_registry,
            validator=response_validator,
        )
        tool_manager = ToolManager(
            settings=settings,
            nestjs_client=nestjs_client,
            auto_discover=True,
        )
        metadata_registry.register_refresh_hook(tool_manager.sync_metadata_tools)
        embedding_service = GeminiEmbeddingService(
            settings=settings,
            gemini_client=gemini_client,
        )
        knowledge_repository = KnowledgeRepository(database=database)
        vector_store = PgVectorStore(database=database)
        document_processor = DocumentProcessor()
        knowledge_indexer = KnowledgeIndexer(
            settings=settings,
            database=database,
            repository=knowledge_repository,
            embedding_service=embedding_service,
            nestjs_client=nestjs_client,
            processor=document_processor,
            chunker=RecursiveTextChunker(
                chunk_size=settings.rag_chunk_size,
                chunk_overlap=settings.rag_chunk_overlap,
            ),
            metadata_registry=metadata_registry,
        )
        document_ingestor = DocumentIngestor(
            indexer=knowledge_indexer,
            processor=document_processor,
        )
        index_queue_worker = IndexQueueWorker(
            repository=knowledge_repository,
            indexer=knowledge_indexer,
            poll_interval_seconds=10.0,
            auto_sync_interval_seconds=settings.knowledge_sync_interval_seconds,
            enabled=(
                settings.enable_knowledge_background_worker
                and settings.app_env.value != "test"
            ),
        )
        knowledge_retriever = KnowledgeRetriever(
            settings=settings,
            embedding_service=embedding_service,
            vector_store=vector_store,
            repository=knowledge_repository,
        )
        context_builder = ContextBuilder(settings=settings)
        erp_agent = ERPAgentOrchestrator(
            tool_manager=tool_manager,
            nestjs_client=nestjs_client,
            llm_router=llm_router,
            agent_memory=agent_memory,
            metadata_registry=metadata_registry,
            dynamic_engine=dynamic_erp_engine,
            response_validator=response_validator,
            knowledge_retriever=knowledge_retriever,
            context_builder=context_builder,
        )
        chat_service = ChatService(
            settings=settings,
            memory_store=conversation_store,
            llm_router=llm_router,
            erp_agent=erp_agent,
        )
        health_service = HealthService(
            settings=settings,
            database=database,
            nestjs_client=nestjs_client,
            gemini_client=gemini_client,
            tool_manager=tool_manager,
            started_at_monotonic=started_at,
        )
        return cls(
            settings=settings,
            database=database,
            dev_erp_auth=dev_erp_auth,
            nestjs_client=nestjs_client,
            gemini_client=gemini_client,
            llm_analytics=llm_analytics,
            provider_health_monitor=provider_health_monitor,
            llm_router=llm_router,
            conversation_store=conversation_store,
            agent_memory=agent_memory,
            metadata_registry=metadata_registry,
            response_validator=response_validator,
            dynamic_erp_engine=dynamic_erp_engine,
            tool_manager=tool_manager,
            erp_agent=erp_agent,
            chat_service=chat_service,
            embedding_service=embedding_service,
            knowledge_repository=knowledge_repository,
            vector_store=vector_store,
            knowledge_indexer=knowledge_indexer,
            document_ingestor=document_ingestor,
            index_queue_worker=index_queue_worker,
            knowledge_retriever=knowledge_retriever,
            context_builder=context_builder,
            health_service=health_service,
            started_at_monotonic=started_at,
        )

    async def shutdown(self) -> None:
        await self.index_queue_worker.stop_background_worker()
        await self.llm_router.aclose()
        await self.gemini_client.aclose()
        await self.nestjs_client.close()
        await self.dev_erp_auth.aclose()
        await self.database.dispose()
