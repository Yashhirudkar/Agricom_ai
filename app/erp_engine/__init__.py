"""Universal Self-Learning ERP Intelligence Engine package."""

from app.erp_engine.dynamic_planner import DynamicErpIntelligenceEngine
from app.erp_engine.fuzzy_resolver import UniversalEntityResolver, fuzzy_match_score
from app.erp_engine.metadata_client import ErpMetadataRegistry
from app.erp_engine.models import (
    ErpEndpointMetadata,
    ErpEntityMetadata,
    ErpMetadataGraph,
    ErpRelationship,
    ExplainabilityTrace,
    ResolvedEntityHit,
)
from app.erp_engine.validator import ErpResponseValidator, ValidationReport

__all__ = [
    "DynamicErpIntelligenceEngine",
    "ErpEndpointMetadata",
    "ErpEntityMetadata",
    "ErpMetadataGraph",
    "ErpMetadataRegistry",
    "ErpRelationship",
    "ErpResponseValidator",
    "ExplainabilityTrace",
    "ResolvedEntityHit",
    "UniversalEntityResolver",
    "ValidationReport",
    "fuzzy_match_score",
]
