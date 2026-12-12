"""Application configuration powered by pydantic-settings."""

from __future__ import annotations

import os
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

_DEV_PLACEHOLDER_SECRETS = {
    "dev-ai-api-key-change-me",
    "dev-internal-shared-secret-change-me-min-32-chars",
    "change-me",
}


class AppEnvironment(StrEnum):
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"
    TEST = "test"


def _parse_csv_or_list(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        if stripped.startswith("[") and stripped.endswith("]"):
            import json

            parsed = json.loads(stripped)
            return [str(item).strip() for item in parsed if str(item).strip()]
        return [item.strip() for item in stripped.split(",") if item.strip()]
    if isinstance(value, (list, tuple, set)):
        return [str(item).strip() for item in value if str(item).strip()]
    raise ValueError(f"Expected comma-separated string or list, got {type(value).__name__}")


def _detect_erp_database_url() -> str:
    """Resolve PostgreSQL URL from DATABASE_URL or sibling ERP backend/.env dynamically."""
    explicit = os.getenv("DATABASE_URL", "").strip()
    if explicit:
        return explicit

    backend_env_candidates = (
        Path(__file__).resolve().parents[3] / "backend" / ".env",
        Path.cwd().parent / "backend" / ".env",
    )
    kv: dict[str, str] = {}
    for candidate in backend_env_candidates:
        if candidate.is_file():
            for line in candidate.read_text(encoding="utf-8", errors="ignore").splitlines():
                cleaned = line.strip()
                if not cleaned or cleaned.startswith("#") or "=" not in cleaned:
                    continue
                k, v = cleaned.split("=", 1)
                kv[k.strip()] = v.strip().strip('"').strip("'")
            break

    host = kv.get("DB_HOST") or os.getenv("DB_HOST") or "localhost"
    port = kv.get("DB_PORT") or os.getenv("DB_PORT") or "5432"
    user = kv.get("DB_USERNAME") or os.getenv("DB_USERNAME") or "postgres"
    password = kv.get("DB_PASSWORD") or os.getenv("DB_PASSWORD") or "postgres"
    db_name = kv.get("DB_NAME") or os.getenv("DB_NAME") or "postgres"
    return f"postgresql+asyncpg://{user}:{password}@{host}:{port}/{db_name}"


def _resolve_env_files() -> tuple[str, ...]:
    """Resolve layered .env files based on APP_ENV without requiring them to exist."""
    app_env = os.getenv("APP_ENV", "development").strip().lower()
    candidates = [
        f".env.{app_env}" if app_env else "",
        ".env",
    ]
    return tuple(c for c in candidates if c and Path(c).is_file())


class Settings(BaseSettings):
    """Centralized, strongly-typed configuration for the Agricom Python AI service."""

    model_config = SettingsConfigDict(
        env_file=_resolve_env_files(),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application Identity & Runtime
    app_name: str = Field(default="Agricom AI Service", min_length=1)
    app_version: str = Field(default="0.1.0", min_length=1)
    app_env: AppEnvironment = Field(default=AppEnvironment.DEVELOPMENT)
    debug: bool = Field(default=False)
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000, ge=1, le=65535)
    workers: int = Field(default=1, ge=1, le=32)
    api_v1_prefix: str = Field(default="/api/v1")
    enable_docs: bool = Field(default=True)

    # Security - API Key, Internal Service Trust & CORS
    api_keys: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["dev-ai-api-key-change-me"]
    )
    internal_service_id: str = Field(default="agricom-nestjs-erp", min_length=1)
    internal_service_secret: SecretStr = Field(
        default=SecretStr("dev-internal-shared-secret-change-me-min-32-chars")
    )
    internal_auth_require_hmac: bool = Field(default=False)
    internal_hmac_tolerance_seconds: int = Field(default=300, ge=10, le=3600)

    cors_allow_origins: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://localhost:5000"]
    )
    cors_allow_methods: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"]
    )
    cors_allow_headers: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: [
            "Authorization",
            "Content-Type",
            "X-API-Key",
            "X-Request-ID",
            "X-Correlation-ID",
            "X-Company-ID",
            "X-User-ID",
            "X-User-Role",
            "X-User-Permissions",
            "X-Internal-Service-ID",
            "X-Internal-Service-Secret",
            "X-Internal-Signature",
            "X-Internal-Timestamp",
        ]
    )

    # Rate Limiting
    rate_limit_enabled: bool = Field(default=True)
    rate_limit_requests: int = Field(default=120, ge=1, le=100_000)
    rate_limit_window_seconds: int = Field(default=60, ge=1, le=86_400)
    rate_limit_exempt_paths: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["/health", "/version", "/ready"]
    )

    # PostgreSQL + pgvector (Async SQLAlchemy + asyncpg)
    database_url: str = Field(default_factory=_detect_erp_database_url)
    database_schema: str = Field(default="ai", min_length=1, max_length=63)
    database_pool_size: int = Field(default=10, ge=1, le=200)
    database_max_overflow: int = Field(default=20, ge=0, le=200)
    database_pool_timeout_seconds: int = Field(default=30, ge=1, le=300)
    database_echo: bool = Field(default=False)
    database_connect_timeout_seconds: float = Field(default=5.0, ge=0.5, le=60.0)

    # Vector Settings (pgvector HNSW / IVFFLAT inside `ai` schema)
    vector_enabled: bool = Field(default=True)
    vector_dimensions: int = Field(default=768, ge=64, le=2000)
    vector_distance_metric: Literal["cosine", "l2", "inner_product"] = Field(default="cosine")
    vector_index_type: Literal["hnsw", "ivfflat"] = Field(default="hnsw")
    vector_hnsw_m: int = Field(default=16, ge=4, le=128)
    vector_hnsw_ef_construction: int = Field(default=64, ge=8, le=1000)
    vector_hnsw_ef_search: int = Field(default=40, ge=4, le=1000)
    vector_ivfflat_lists: int = Field(default=100, ge=1, le=10000)

    # AI Knowledge Platform (Chunking, Embeddings & Hybrid Retrieval)
    rag_chunk_size: int = Field(default=1000, ge=100, le=8000)
    rag_chunk_overlap: int = Field(default=150, ge=0, le=2000)
    rag_top_k: int = Field(default=8, ge=1, le=100)
    rag_score_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    rag_max_context_tokens: int = Field(default=3000, ge=200, le=32000)
    rag_hybrid_vector_weight: float = Field(default=0.7, ge=0.0, le=1.0)
    rag_trigram_weight: float = Field(default=0.15, ge=0.0, le=1.0)
    rag_recency_weight: float = Field(default=0.08, ge=0.0, le=1.0)
    rag_priority_weight: float = Field(default=0.07, ge=0.0, le=1.0)
    rag_mmr_lambda: float = Field(default=0.72, ge=0.0, le=1.0)
    embedding_batch_size: int = Field(default=32, ge=1, le=250)
    embedding_cache_size: int = Field(default=1024, ge=0, le=50000)
    enable_knowledge_background_worker: bool = Field(default=True)
    knowledge_sync_interval_seconds: float = Field(default=300.0, ge=15.0, le=86400.0)

    # Google Gemini Configuration
    gemini_api_key: SecretStr | None = Field(default=None)
    google_api_key: SecretStr | None = Field(default=None)
    gemini_default_model: str = Field(default="gemini-2.5-flash")
    gemini_fallback_models: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: [
            "gemini-2.5-pro",
            "gemini-2.5-flash",
            "gemini-flash-latest",
        ]
    )
    gemini_embedding_model: str = Field(default="gemini-embedding-001")
    gemini_timeout_seconds: float = Field(default=30.0, ge=1.0, le=300.0)
    gemini_temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    gemini_top_p: float = Field(default=0.95, ge=0.0, le=1.0)
    gemini_top_k: int = Field(default=40, ge=1, le=100)
    gemini_max_output_tokens: int = Field(default=2048, ge=1, le=65536)

    # Multi-LLM Router & Additional Provider Configurations (Phase 8)
    openai_api_key: SecretStr | None = Field(default=None)
    openai_base_url: str = Field(default="https://api.openai.com/v1")
    openai_default_model: str = Field(default="gpt-5-mini")
    openai_models: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["gpt-5", "gpt-5-mini"]
    )
    groq_api_key: SecretStr | None = Field(default=None)
    groq_base_url: str = Field(default="https://api.groq.com/openai/v1")
    groq_default_model: str = Field(default="llama-3.3-70b-versatile")
    groq_models: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: [
            "llama-3.3-70b-versatile",
            "qwen/qwen3-32b",
            "moonshotai/kimi-k2-instruct",
        ]
    )
    openrouter_api_key: SecretStr | None = Field(default=None)
    openrouter_base_url: str = Field(default="https://openrouter.ai/api/v1")
    openrouter_default_model: str = Field(default="openai/gpt-4o-mini")
    openrouter_models: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: [
            "openai/gpt-4o-mini",
            "deepseek/deepseek-chat",
            "anthropic/claude-3.5-sonnet",
        ]
    )
    default_provider: Literal["gemini", "openai", "groq", "openrouter"] = Field(
        default="gemini"
    )
    fallback_enabled: bool = Field(default=True)
    enable_provider_healthcheck: bool = Field(default=True)
    auto_provider_selection: bool = Field(default=True)
    provider_healthcheck_interval_seconds: float = Field(default=60.0, ge=5.0, le=3600.0)
    llm_fallback_order: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["gemini", "openai", "groq", "openrouter"]
    )
    llm_retry_attempts: int = Field(default=2, ge=1, le=5)
    llm_retry_backoff_seconds: float = Field(default=0.2, ge=0.0, le=10.0)
    gemini_safety_settings: Annotated[dict[str, str], NoDecode] = Field(
        default_factory=lambda: {
            "HARM_CATEGORY_HARASSMENT": "BLOCK_MEDIUM_AND_ABOVE",
            "HARM_CATEGORY_HATE_SPEECH": "BLOCK_MEDIUM_AND_ABOVE",
            "HARM_CATEGORY_SEXUALLY_EXPLICIT": "BLOCK_MEDIUM_AND_ABOVE",
            "HARM_CATEGORY_DANGEROUS_CONTENT": "BLOCK_MEDIUM_AND_ABOVE",
        }
    )
    gemini_system_instruction: str = Field(
        default=(
            "You are Agricom AI, a helpful, concise enterprise assistant for the Agricom ERP "
            "platform. Answer accurately and clearly."
        )
    )

    # Chat Validation & RAM Conversation Store (No DB in Phase 2B)
    chat_max_message_chars: int = Field(default=8000, ge=1, le=100_000)
    chat_max_history_turns: int = Field(default=20, ge=1, le=200)
    chat_max_conversations: int = Field(default=1000, ge=10, le=100_000)
    require_internal_service_on_chat: bool = Field(default=False)

    # NestJS Internal ERP REST Client & Tool Gateway
    nestjs_base_url: str = Field(default="http://localhost:5000/api")
    nestjs_health_path: str = Field(default="/")
    internal_ai_service_key: SecretStr | None = Field(default=None)
    http_timeout_seconds: float = Field(default=15.0, ge=1.0, le=300.0)
    http_connect_timeout_seconds: float = Field(default=5.0, ge=0.5, le=60.0)
    tool_default_timeout_seconds: float = Field(default=15.0, ge=0.5, le=120.0)

    # Development-Only Automatic ERP Authentication (never active when APP_ENV=production)
    dev_mode: bool = Field(default=False)
    dev_erp_email: str | None = Field(default=None)
    dev_erp_password: SecretStr | None = Field(default=None)
    dev_erp_company_id: int | None = Field(default=None, ge=1)
    dev_erp_token_refresh_buffer_seconds: int = Field(default=60, ge=5, le=600)

    # Retry Policies
    retry_max_attempts: int = Field(default=3, ge=1, le=10)
    retry_initial_backoff_seconds: float = Field(default=0.5, ge=0.05, le=60.0)
    retry_max_backoff_seconds: float = Field(default=8.0, ge=0.1, le=300.0)
    retry_jitter_seconds: float = Field(default=0.25, ge=0.0, le=10.0)

    # Logging
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(default="INFO")
    log_format: Literal["console", "json"] = Field(default="console")
    log_request_body_preview: bool = Field(default=False)
    log_health_checks: bool = Field(default=False)

    @field_validator(
        "api_keys",
        "gemini_fallback_models",
        "openai_models",
        "groq_models",
        "openrouter_models",
        "llm_fallback_order",
        "cors_allow_origins",
        "cors_allow_methods",
        "cors_allow_headers",
        "rate_limit_exempt_paths",
        mode="before",
    )
    @classmethod
    def _coerce_csv_list(cls, value: object) -> list[str]:
        return _parse_csv_or_list(value)

    @field_validator("gemini_safety_settings", mode="before")
    @classmethod
    def _coerce_safety_settings(cls, value: object) -> dict[str, str]:
        if value is None or value == "":
            return {}
        if isinstance(value, dict):
            return {str(k).strip().upper(): str(v).strip().upper() for k, v in value.items()}
        if isinstance(value, str):
            stripped = value.strip()
            if stripped.startswith("{") and stripped.endswith("}"):
                import json

                parsed = json.loads(stripped)
                return {str(k).strip().upper(): str(v).strip().upper() for k, v in parsed.items()}
            result: dict[str, str] = {}
            for pair in stripped.split(","):
                if "=" in pair:
                    cat, threshold = pair.split("=", 1)
                    result[cat.strip().upper()] = threshold.strip().upper()
            return result
        raise ValueError("GEMINI_SAFETY_SETTINGS must be a JSON object or KEY=VALUE CSV.")

    @field_validator("dev_erp_company_id", mode="before")
    @classmethod
    def _empty_int_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("api_v1_prefix")
    @classmethod
    def _normalize_prefix(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned.startswith("/"):
            cleaned = f"/{cleaned}"
        return cleaned.rstrip("/") or "/api/v1"

    @field_validator("database_url")
    @classmethod
    def _validate_database_url(cls, value: str) -> str:
        parsed = urlsplit(value)
        if not parsed.scheme.startswith("postgresql"):
            raise ValueError("DATABASE_URL must target PostgreSQL (postgresql+asyncpg://...)")
        return value

    @model_validator(mode="after")
    def _enforce_environment_invariants(self) -> Settings:
        if (
            self.gemini_api_key is None
            and "gemini_api_key" not in self.model_fields_set
            and self.google_api_key is not None
        ):
            self.gemini_api_key = self.google_api_key
        if not self.api_keys:
            raise ValueError("At least one API key must be configured in API_KEYS.")
        if self.retry_max_backoff_seconds < self.retry_initial_backoff_seconds:
            raise ValueError(
                "RETRY_MAX_BACKOFF_SECONDS must be >= RETRY_INITIAL_BACKOFF_SECONDS."
            )

        if self.app_env == AppEnvironment.PRODUCTION:
            if self.debug:
                raise ValueError("DEBUG must be false when APP_ENV=production.")
            if self.dev_mode:
                raise ValueError("DEV_MODE must be false when APP_ENV=production.")
            if any(k in _DEV_PLACEHOLDER_SECRETS for k in self.api_keys):
                raise ValueError("Production API_KEYS cannot contain development placeholders.")
            secret_val = self.internal_service_secret.get_secret_value()
            if secret_val in _DEV_PLACEHOLDER_SECRETS or len(secret_val) < 32:
                raise ValueError(
                    "Production INTERNAL_SERVICE_SECRET must be >= 32 chars and non-default."
                )
            if "*" in self.cors_allow_origins:
                raise ValueError("Wildcard '*' CORS origins are prohibited in production.")
        return self

    def safe_summary(self) -> dict[str, object]:
        """Return a redacted configuration summary safe for logs and diagnostics."""
        parsed_db = urlsplit(self.database_url)
        db_target = (
            f"{parsed_db.scheme}://{parsed_db.hostname}:{parsed_db.port or 5432}{parsed_db.path}"
        )
        return {
            "app_name": self.app_name,
            "app_version": self.app_version,
            "app_env": self.app_env.value,
            "debug": self.debug,
            "enable_docs": self.enable_docs,
            "database_target": db_target,
            "database_schema": self.database_schema,
            "vector_enabled": self.vector_enabled,
            "vector_dimensions": self.vector_dimensions,
            "vector_index_type": self.vector_index_type,
            "rag_chunk_size": self.rag_chunk_size,
            "rag_chunk_overlap": self.rag_chunk_overlap,
            "gemini_configured": bool(
                self.gemini_api_key and self.gemini_api_key.get_secret_value().strip()
            ),
            "default_provider": self.default_provider,
            "fallback_enabled": self.fallback_enabled,
            "auto_provider_selection": self.auto_provider_selection,
            "enable_provider_healthcheck": self.enable_provider_healthcheck,
            "providers_configured": {
                "gemini": bool(
                    self.gemini_api_key and self.gemini_api_key.get_secret_value().strip()
                ),
                "openai": bool(
                    self.openai_api_key and self.openai_api_key.get_secret_value().strip()
                ),
                "groq": bool(
                    self.groq_api_key and self.groq_api_key.get_secret_value().strip()
                ),
                "openrouter": bool(
                    self.openrouter_api_key
                    and self.openrouter_api_key.get_secret_value().strip()
                ),
            },
            "gemini_default_model": self.gemini_default_model,
            "gemini_fallback_models": self.gemini_fallback_models,
            "gemini_embedding_model": self.gemini_embedding_model,
            "gemini_temperature": self.gemini_temperature,
            "gemini_top_p": self.gemini_top_p,
            "gemini_top_k": self.gemini_top_k,
            "gemini_max_output_tokens": self.gemini_max_output_tokens,
            "chat_max_message_chars": self.chat_max_message_chars,
            "nestjs_base_url": self.nestjs_base_url,
            "internal_ai_key_configured": bool(
                self.internal_ai_service_key
                and self.internal_ai_service_key.get_secret_value().strip()
            ),
            "dev_mode": self.dev_mode,
            "dev_erp_configured": bool(
                self.dev_mode
                and self.dev_erp_email
                and self.dev_erp_password
                and self.dev_erp_password.get_secret_value().strip()
            ),
            "rate_limit_enabled": self.rate_limit_enabled,
            "rate_limit_requests": self.rate_limit_requests,
            "internal_auth_require_hmac": self.internal_auth_require_hmac,
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance (clear cache in tests when overriding env vars)."""
    return Settings()
