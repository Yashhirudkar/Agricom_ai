"""API endpoints for Universal Self-Learning ERP Metadata & Explainability Traces."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, status

from app.api.dependencies import get_container
from app.core.container import ServiceContainer
from app.core.security import require_api_key

erp_metadata_router = APIRouter(
    prefix="/erp",
    tags=["erp-intelligence"],
    dependencies=[Depends(require_api_key)],
)


@erp_metadata_router.get("/metadata")
async def get_erp_metadata(
    request: Request,
    refresh: bool = False,
    container: ServiceContainer = Depends(get_container),
) -> dict[str, Any]:
    """Return discovered ERP entities, relationships, CRUD capabilities, and endpoints."""
    if refresh or not container.metadata_registry.is_loaded:
        await container.metadata_registry.ensure_loaded(force=refresh)
    graph = container.metadata_registry.graph
    return {
        "version": graph.version,
        "generated_at": graph.generated_at,
        "entity_count": len(graph.entities),
        "endpoint_count": len(graph.endpoints),
        "relationship_count": len(graph.relationships),
        "entities": [
            {
                "name": e.name,
                "table_name": e.table_name,
                "primary_keys": e.primary_keys,
                "display_fields": e.display_fields,
                "status_fields": e.status_fields,
                "owner_fields": e.owner_fields,
                "enums": e.enums,
                "crud_capabilities": e.crud_capabilities,
            }
            for e in graph.entities.values()
        ],
    }


@erp_metadata_router.post("/metadata/refresh")
async def refresh_erp_metadata(
    container: ServiceContainer = Depends(get_container),
) -> dict[str, Any]:
    """Force-refresh live ERP discovery snapshot from NestJS without service restart."""
    ok = await container.metadata_registry.refresh(force_backend=True)
    graph = container.metadata_registry.graph
    return {
        "refreshed": ok,
        "version": graph.version,
        "entity_count": len(graph.entities),
        "endpoint_count": len(graph.endpoints),
        "relationship_count": len(graph.relationships),
    }


@erp_metadata_router.get("/trace/{conversation_id}")
async def get_explainability_trace(
    conversation_id: str,
    container: ServiceContainer = Depends(get_container),
) -> dict[str, Any]:
    """Return full explainability trace for the latest ERP query in a conversation."""
    trace = container.erp_agent.get_explainability_trace(conversation_id)
    if trace is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No ERP explainability trace stored for conversation '{conversation_id}'.",
        )
    return trace.to_dict()


@erp_metadata_router.get("/agents")
async def get_multi_agent_architecture(
    container: ServiceContainer = Depends(get_container),
) -> dict[str, Any]:
    """Return active Supervisor, Specialized Worker Agents, and LangGraph workflow nodes."""
    sup = container.erp_agent.supervisor
    workers = [
        sup.planning,
        sup.erp,
        sup.knowledge,
        sup.search,
        sup.reasoning,
        sup.reporting,
    ]
    return {
        "orchestrator": "ERPAgentOrchestrator",
        "supervisor": "SupervisorAgent",
        "workflow_nodes": [
            "memory",
            "planner",
            "knowledge_retrieval",
            "tool_selection",
            "parallel_executor",
            "reflection",
            "validation",
            "formatter",
        ],
        "agents": [
            {
                "name": w.name,
                "role": w.role,
                "capabilities": list(w.capabilities),
            }
            for w in workers
        ],
        "registered_gateway_tools": len(container.tool_manager.list_metadata()),
        "discovered_erp_entities": len(container.metadata_registry.graph.entities),
    }
