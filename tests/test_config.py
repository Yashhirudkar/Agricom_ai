"""Tests for pydantic-settings configuration validation & production guardrails."""

from __future__ import annotations

import pytest
from app.config.settings import AppEnvironment, Settings
from pydantic import ValidationError


def test_production_rejects_default_placeholder_secrets() -> None:
    with pytest.raises(ValidationError):
        Settings(
            app_env=AppEnvironment.PRODUCTION,
            debug=False,
            api_keys=["dev-ai-api-key-change-me"],
            internal_service_secret="valid-long-production-secret-over-32-chars",
            cors_allow_origins=["https://erp.agricom.example"],
        )


def test_production_rejects_debug_true_and_wildcard_cors() -> None:
    with pytest.raises(ValidationError):
        Settings(
            app_env=AppEnvironment.PRODUCTION,
            debug=True,
            api_keys=["prod-key-987654"],
            internal_service_secret="prod-internal-secret-98765432109876543210",
            cors_allow_origins=["https://erp.agricom.example"],
        )

    with pytest.raises(ValidationError):
        Settings(
            app_env=AppEnvironment.PRODUCTION,
            debug=False,
            api_keys=["prod-key-987654"],
            internal_service_secret="prod-internal-secret-98765432109876543210",
            cors_allow_origins=["*"],
        )


def test_valid_production_settings_and_safe_summary() -> None:
    settings = Settings(
        app_env=AppEnvironment.PRODUCTION,
        debug=False,
        dev_mode=False,
        enable_docs=False,
        api_keys="prod-key-1,prod-key-2",  # type: ignore[arg-type]
        internal_service_secret="prod-internal-secret-98765432109876543210",
        cors_allow_origins="https://erp.agricom.example,https://api.agricom.example",  # type: ignore[arg-type]
        database_url="postgresql+asyncpg://pguser:supersecret@db.internal:5432/agricom",
        gemini_api_key="AIzaSyFakeKeyForTestOnly",
    )
    summary = settings.safe_summary()
    assert settings.api_keys == ["prod-key-1", "prod-key-2"]
    assert summary["gemini_configured"] is True
    assert "supersecret" not in str(summary)
    assert "AIzaSyFakeKeyForTestOnly" not in str(summary)
    assert summary["database_target"] == "postgresql+asyncpg://pguser@db.internal:5432/agricom" or (
        summary["database_target"] == "postgresql+asyncpg://db.internal:5432/agricom"
    )
