"""Background LLM provider health monitor tracking availability, latency, and failures."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime

from app.core.logging import get_logger
from app.llm.base import BaseLLMProvider
from app.llm.models import ProviderHealthRecord

logger = get_logger("agricom.ai.llm.health")


@dataclass(slots=True)
class _ProviderHealthState:
    provider: str
    configured: bool
    status: str = "unknown"
    latency_ms: float | None = None
    failures: int = 0
    consecutive_failures: int = 0
    total_checks: int = 0
    successful_checks: int = 0
    last_success: datetime | None = None
    last_checked: datetime | None = None
    last_error: str | None = None

    @property
    def availability_pct(self) -> float:
        if self.total_checks == 0:
            return 100.0 if self.configured else 0.0
        return round((self.successful_checks / self.total_checks) * 100.0, 2)

    def to_record(self, *, configured: bool) -> ProviderHealthRecord:
        status_val = self.status
        if not configured and status_val == "unknown":
            status_val = "disabled"
        allowed = {"up", "degraded", "down", "disabled", "unknown"}
        safe_status = status_val if status_val in allowed else "degraded"
        return ProviderHealthRecord(
            provider=self.provider,
            configured=configured,
            status=safe_status,  # type: ignore[arg-type]
            availability_pct=self.availability_pct,
            latency_ms=self.latency_ms,
            failures=self.failures,
            consecutive_failures=self.consecutive_failures,
            total_checks=self.total_checks,
            last_success=self.last_success,
            last_checked=self.last_checked,
            last_error=self.last_error,
        )


class ProviderHealthMonitor:
    """Monitors availability, latency, failures, and last_success across all LLM providers."""

    def __init__(
        self,
        *,
        providers: Sequence[BaseLLMProvider],
        enabled: bool = True,
        interval_seconds: float = 60.0,
    ) -> None:
        self._providers: dict[str, BaseLLMProvider] = {p.name: p for p in providers}
        self._enabled = enabled
        self._interval = max(5.0, interval_seconds)
        self._states: dict[str, _ProviderHealthState] = {
            p.name: _ProviderHealthState(
                provider=p.name,
                configured=p.is_configured,
                status="unknown" if p.is_configured else "disabled",
            )
            for p in providers
        }
        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()

    @property
    def is_running(self) -> bool:
        return self._task is not None and not self._task.done()

    def register_provider(self, provider: BaseLLMProvider) -> None:
        self._providers[provider.name] = provider
        if provider.name not in self._states:
            self._states[provider.name] = _ProviderHealthState(
                provider=provider.name,
                configured=provider.is_configured,
                status="unknown" if provider.is_configured else "disabled",
            )

    def record_success(self, provider_name: str, *, latency_ms: float | None = None) -> None:
        state = self._states.get(provider_name)
        if not state:
            return
        now = datetime.now(UTC)
        state.configured = True
        state.status = "up"
        state.consecutive_failures = 0
        state.total_checks += 1
        state.successful_checks += 1
        if latency_ms is not None:
            state.latency_ms = round(latency_ms, 2)
        state.last_success = now
        state.last_checked = now
        state.last_error = None

    def record_failure(
        self,
        provider_name: str,
        *,
        error: str,
        latency_ms: float | None = None,
    ) -> None:
        state = self._states.get(provider_name)
        if not state:
            return
        now = datetime.now(UTC)
        state.failures += 1
        state.consecutive_failures += 1
        state.total_checks += 1
        state.status = "down" if state.consecutive_failures >= 2 else "degraded"
        if latency_ms is not None:
            state.latency_ms = round(latency_ms, 2)
        state.last_checked = now
        state.last_error = error[:300]

    def is_healthy_candidate(self, provider_name: str) -> bool:
        state = self._states.get(provider_name)
        if not state:
            return False
        return state.status != "down"

    async def probe_provider(self, provider_name: str) -> ProviderHealthRecord | None:
        provider = self._providers.get(provider_name)
        if provider is None:
            return None
        state = self._states[provider_name]
        state.configured = provider.is_configured
        if not provider.is_configured:
            state.status = "disabled"
            state.last_checked = datetime.now(UTC)
            state.last_error = "API key not configured."
            return state.to_record(configured=False)

        try:
            check = await provider.health()
            if check.status == "up":
                self.record_success(provider_name, latency_ms=check.latency_ms)
            elif check.status == "disabled":
                state.status = "disabled"
                state.last_checked = datetime.now(UTC)
                state.last_error = check.detail
            else:
                self.record_failure(
                    provider_name,
                    error=check.detail or f"Health status: {check.status}",
                    latency_ms=check.latency_ms,
                )
        except Exception as exc:
            self.record_failure(provider_name, error=f"{type(exc).__name__}: {exc}")

        return state.to_record(configured=provider.is_configured)

    async def check_all(self) -> list[ProviderHealthRecord]:
        tasks = [self.probe_provider(name) for name in self._providers]
        results = await asyncio.gather(*tasks, return_exceptions=False)
        return [r for r in results if r is not None]

    def snapshot(self) -> list[ProviderHealthRecord]:
        records: list[ProviderHealthRecord] = []
        for name, prov in self._providers.items():
            state = self._states[name]
            records.append(state.to_record(configured=prov.is_configured))
        return records

    async def start(self) -> None:
        """Start periodic background provider health monitoring loop if enabled."""
        if not self._enabled or self.is_running:
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(self._monitor_loop(), name="llm-provider-health-monitor")
        logger.info("llm_health_monitor_started", interval_seconds=self._interval)

    async def stop(self) -> None:
        """Stop background monitor task gracefully."""
        if self._task is None:
            return
        self._stop_event.set()
        self._task.cancel()
        with suppress(asyncio.CancelledError):
            await self._task
        self._task = None
        logger.info("llm_health_monitor_stopped")

    async def _monitor_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await self.check_all()
            except Exception as exc:
                logger.warning("llm_health_monitor_tick_error", error=str(exc))
            with suppress(TimeoutError):
                await asyncio.wait_for(self._stop_event.wait(), timeout=self._interval)
