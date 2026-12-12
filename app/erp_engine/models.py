"""Typed metadata, relationship graph, and explainability models for Universal ERP AI."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class ErpColumn:
    name: str
    field: str
    type: str
    primary_key: bool = False
    unique: bool = False
    allow_null: bool = True
    enum_values: list[str] = field(default_factory=list)
    references: dict[str, str] | None = None


@dataclass(slots=True)
class ErpRelationship:
    source_entity: str
    target_entity: str
    association_type: str
    foreign_key: str
    target_key: str | None = None
    alias: str = ""


@dataclass(slots=True)
class ErpEntityMetadata:
    name: str
    table_name: str
    primary_keys: list[str] = field(default_factory=list)
    unique_keys: list[str] = field(default_factory=list)
    display_fields: list[str] = field(default_factory=list)
    search_fields: list[str] = field(default_factory=list)
    status_fields: list[str] = field(default_factory=list)
    owner_fields: list[str] = field(default_factory=list)
    foreign_keys: list[dict[str, str]] = field(default_factory=list)
    enums: dict[str, list[str]] = field(default_factory=dict)
    columns: list[ErpColumn] = field(default_factory=list)
    crud_capabilities: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ErpEndpointMetadata:
    method: str
    path: str
    controller: str
    module_name: str
    handler: str
    permissions: list[str] = field(default_factory=list)
    crud_action: str = "READ"
    is_collection_get: bool = False
    path_params: list[str] = field(default_factory=list)
    entity_name: str | None = None


@dataclass(slots=True)
class ErpMetadataGraph:
    version: str = ""
    generated_at: str = ""
    entities: dict[str, ErpEntityMetadata] = field(default_factory=dict)
    relationships: list[ErpRelationship] = field(default_factory=list)
    endpoints: list[ErpEndpointMetadata] = field(default_factory=list)


@dataclass(slots=True)
class ResolvedEntityHit:
    entity_name: str
    record_id: int | str
    display_name: str
    score: float
    record: dict[str, Any] = field(default_factory=dict)
    extra_ids: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ExplainabilityTrace:
    conversation_id: str
    query: str
    intent: str
    metadata_version: str = ""
    apis_called: list[str] = field(default_factory=list)
    entities_used: list[str] = field(default_factory=list)
    relationships_traversed: list[str] = field(default_factory=list)
    filters_applied: dict[str, Any] = field(default_factory=dict)
    pagination_pages: int = 1
    calculation_method: str = "direct_live_retrieval"
    records_returned: int = 0
    records_discarded: int = 0
    validation_passed: bool = True
    validation_warnings: list[str] = field(default_factory=list)
    final_response_source: str = "live_erp"
    execution_time_ms: float = 0.0
    node_history: list[str] = field(default_factory=list)
    agents_invoked: list[str] = field(default_factory=list)
    rag_hits: int = 0
    memory_hits: int = 0
    reflection_loops: int = 0
    retry_count: int = 0
    tool_scores: list[dict[str, Any]] = field(default_factory=list)
    execution_graph: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "conversation_id": self.conversation_id,
            "query": self.query,
            "intent": self.intent,
            "metadata_version": self.metadata_version,
            "apis_called": list(self.apis_called),
            "entities_used": list(self.entities_used),
            "relationships_traversed": list(self.relationships_traversed),
            "filters_applied": dict(self.filters_applied),
            "pagination_pages": self.pagination_pages,
            "calculation_method": self.calculation_method,
            "records_returned": self.records_returned,
            "records_discarded": self.records_discarded,
            "validation_passed": self.validation_passed,
            "validation_warnings": list(self.validation_warnings),
            "final_response_source": self.final_response_source,
            "execution_time_ms": round(self.execution_time_ms, 2),
            "node_history": list(self.node_history),
            "agents_invoked": list(self.agents_invoked),
            "rag_hits": self.rag_hits,
            "memory_hits": self.memory_hits,
            "reflection_loops": self.reflection_loops,
            "retry_count": self.retry_count,
            "tool_scores": list(self.tool_scores),
            "execution_graph": list(self.execution_graph),
        }
