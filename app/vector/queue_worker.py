"""On-demand indexing job queue worker with exponential retry and Dead Letter Queue (DLQ).

Intentionally contains NO scheduler or background polling daemon loop. Jobs are enqueued and
drained explicitly via service calls or REST endpoints.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
import uuid
from datetime import UTC, datetime
from typing import Any

from app.core.exceptions import NotFoundError
from app.core.logging import get_logger, log_ai_event
from app.models.schemas.knowledge import IndexJobResponse, RebuildIndexRequest, ReindexRequest
from app.repositories.knowledge import KnowledgeRepository
from app.vector.indexer import KnowledgeIndexer

logger = get_logger("agricom.ai.queue")


def _to_job_response(job: Any) -> IndexJobResponse:
    return IndexJobResponse(
        id=job.id,
        job_type=job.job_type,
        module=job.module,
        company_id=job.company_id,
        document_id=job.document_id,
        status=job.status,
        attempts=job.attempts,
        max_attempts=job.max_attempts,
        error_message=job.error_message,
        created_at=job.created_at,
        completed_at=job.completed_at,
    )


class IndexQueueWorker:
    """Executes queued `ai.index_jobs` asynchronously with retry, DLQ, and live event sync."""

    def __init__(
        self,
        *,
        repository: KnowledgeRepository,
        indexer: KnowledgeIndexer,
        base_retry_seconds: float = 15.0,
        poll_interval_seconds: float = 5.0,
        auto_sync_interval_seconds: float = 300.0,
        enabled: bool = True,
    ) -> None:
        self._repo = repository
        self._indexer = indexer
        self._base_retry_seconds = base_retry_seconds
        self._poll_interval = poll_interval_seconds
        self._auto_sync_interval = auto_sync_interval_seconds
        self._enabled = enabled
        self._task: asyncio.Task[None] | None = None
        self._running = False
        self._last_tick_at: str | None = None
        self._last_auto_sync_at: str | None = None
        self._last_auto_sync_monotonic: float = time.monotonic()
        self._last_error: str | None = None
        self._processed_total: int = 0

    async def start_background_worker(self) -> None:
        if not self._enabled or self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._worker_loop(), name="ai-knowledge-worker")
        logger.info("knowledge_background_worker_started", poll_interval=self._poll_interval)

    async def stop_background_worker(self) -> None:
        self._running = False
        if self._task is not None and not self._task.done():
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        self._task = None

    async def _worker_loop(self) -> None:
        while self._running:
            try:
                self._last_tick_at = datetime.now(UTC).isoformat()
                res = await self.process_pending_batch(limit=10)
                self._processed_total += int(res.get("completed", 0))
                if (
                    self._auto_sync_interval > 0
                    and (time.monotonic() - self._last_auto_sync_monotonic)
                    >= self._auto_sync_interval
                ):
                    await self.run_incremental_auto_sync()
                self._last_error = None
            except asyncio.CancelledError:
                break
            except Exception as exc:
                self._last_error = f"{type(exc).__name__}: {exc}"
            await asyncio.sleep(self._poll_interval)

    async def run_incremental_auto_sync(self, *, limit: int = 100) -> dict[str, Any]:
        """Run automatic incremental ERP sync across built-in and discovered modules."""
        self._last_auto_sync_monotonic = time.monotonic()
        self._last_auto_sync_at = datetime.now(UTC).isoformat()
        return await self._indexer.reindex(
            ReindexRequest(mode="incremental", enqueue_only=False, limit=limit)
        )

    def worker_health(self) -> dict[str, Any]:
        return {
            "enabled": self._enabled,
            "running": self._running,
            "last_tick_at": self._last_tick_at,
            "last_auto_sync_at": self._last_auto_sync_at,
            "auto_sync_interval_seconds": self._auto_sync_interval,
            "processed_total": self._processed_total,
            "last_error": self._last_error,
        }

    async def handle_erp_change_event(
        self,
        *,
        module: str,
        entity_id: str,
        action: str = "updated",
        company_id: int | None = None,
    ) -> IndexJobResponse:
        """Enqueue non-blocking incremental indexing job whenever any ERP record changes."""
        return await self.enqueue(
            job_type="incremental",
            module=module,
            company_id=company_id,
            payload={"entity_id": entity_id, "action": action, "limit": 25},
        )

    async def enqueue(
        self,
        *,
        job_type: str,
        module: str | None = None,
        company_id: int | None = None,
        document_id: uuid.UUID | None = None,
        payload: dict[str, Any] | None = None,
        max_attempts: int = 3,
    ) -> IndexJobResponse:
        job = await self._repo.create_job(
            job_type=job_type,
            module=module,
            company_id=company_id,
            document_id=document_id,
            payload=payload,
            max_attempts=max_attempts,
        )
        return _to_job_response(job)

    async def process_pending_batch(self, *, limit: int = 10) -> dict[str, Any]:
        """Claim and execute up to `limit` queued jobs whose retry window has arrived."""
        jobs = await self._repo.claim_due_jobs(limit=limit)
        completed = 0
        retried = 0
        dead_lettered = 0
        results: list[IndexJobResponse] = []

        for job in jobs:
            try:
                await self._execute_job(job)
                done_job = await self._repo.mark_job_completed(job.id)
                completed += 1
                if done_job is not None:
                    results.append(_to_job_response(done_job))
            except Exception as exc:
                delay = self._base_retry_seconds * (2 ** max(0, job.attempts - 1))
                failed_job = await self._repo.mark_job_failed(
                    job.id,
                    error_message=f"{type(exc).__name__}: {exc}",
                    retry_delay_seconds=delay,
                )
                if failed_job is not None:
                    results.append(_to_job_response(failed_job))
                    if failed_job.status == "dead_letter":
                        dead_lettered += 1
                        log_ai_event(
                            event_name="knowledge.job.dead_lettered",
                            category="indexing_queue",
                            status="dead_letter",
                            metadata={"job_id": str(job.id), "job_type": job.job_type},
                        )
                    else:
                        retried += 1
                        logger.warning(
                            "knowledge_job_scheduled_retry",
                            job_id=str(job.id),
                            attempt=failed_job.attempts,
                            max_attempts=failed_job.max_attempts,
                        )

        return {
            "claimed": len(jobs),
            "completed": completed,
            "retried": retried,
            "dead_lettered": dead_lettered,
            "jobs": [j.model_dump(mode="json") for j in results],
        }

    async def _execute_job(self, job: Any) -> None:
        payload = dict(getattr(job, "payload_json", None) or {})
        if job.job_type == "rebuild":
            await self._indexer.rebuild_index(
                RebuildIndexRequest(
                    index_type=payload.get("index_type"),
                    reembed_all=bool(payload.get("reembed_all", False)),
                    company_id=job.company_id,
                )
            )
            return

        mode = (
            job.job_type
            if job.job_type in {"single", "incremental", "full"}
            else "incremental"
        )
        await self._indexer.reindex(
            ReindexRequest(
                mode=mode,
                document_id=job.document_id,
                module=job.module,
                company_id=job.company_id,
                enqueue_only=False,
                limit=int(payload.get("limit", 50)),
            )
        )

    async def retry_dead_letter_job(self, job_id: uuid.UUID) -> IndexJobResponse:
        job = await self._repo.requeue_dead_letter_job(job_id)
        if job is None:
            raise NotFoundError(
                f"Dead-letter job {job_id} not found.",
                error_code="DLQ_JOB_NOT_FOUND",
            )
        return _to_job_response(job)

    async def list_jobs(
        self,
        *,
        status: str | None = None,
        limit: int = 50,
    ) -> list[IndexJobResponse]:
        jobs = await self._repo.list_jobs(status=status, limit=limit)
        return [_to_job_response(j) for j in jobs]
