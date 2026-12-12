"""Versioned API v1 router registry."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.v1.chat import chat_router
from app.api.v1.erp_metadata import erp_metadata_router
from app.api.v1.internal import internal_router
from app.api.v1.knowledge import knowledge_router
from app.api.v1.llm import llm_router_api
from app.api.v1.tools import tools_router

api_v1_router = APIRouter()
api_v1_router.include_router(internal_router)
api_v1_router.include_router(chat_router)
api_v1_router.include_router(llm_router_api)
api_v1_router.include_router(tools_router)
api_v1_router.include_router(knowledge_router)
api_v1_router.include_router(erp_metadata_router)
