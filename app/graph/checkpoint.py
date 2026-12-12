"""Resumable LangGraph Checkpointer with thread history, crash recovery & human approval."""

from __future__ import annotations

import asyncio
import uuid
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

CheckpointStatus = Literal[
    "running",
    "awaiting_approval",
    "approved",
    "rejected",
    "completed",
    "failed",
]


@dataclass(slots=True)
class GraphCheckpoint:
    """Immutable snapshot of graph execution at a specific node boundary."""

    checkpoint_id: str
    thread_id: str
    step_index: int
    last_node: str
    next_node: str | None
    status: CheckpointStatus
    state_snapshot: Any
    pending_action: dict[str, Any] | None = None
    error: str | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def summary(self) -> dict[str, Any]:
        return {
            "checkpoint_id": self.checkpoint_id,
            "thread_id": self.thread_id,
            "step_index": self.step_index,
            "last_node": self.last_node,
            "next_node": self.next_node,
            "status": self.status,
            "pending_action": self.pending_action,
            "error": self.error,
            "created_at": self.created_at.isoformat(),
        }


class InMemoryGraphCheckpointer:
    """Thread-safe bounded checkpointer enabling pause/resume & crash recovery."""

    def __init__(self, *, max_threads: int = 500, max_per_thread: int = 30) -> None:
        self._max_threads = max(10, max_threads)
        self._max_per_thread = max(5, max_per_thread)
        self._threads: OrderedDict[str, list[GraphCheckpoint]] = OrderedDict()
        self._by_id: dict[str, GraphCheckpoint] = {}
        self._lock = asyncio.Lock()

    async def save(
        self,
        *,
        thread_id: str,
        step_index: int,
        last_node: str,
        next_node: str | None,
        status: CheckpointStatus,
        state: Any,
        pending_action: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> GraphCheckpoint:
        cp_id = f"cp-{uuid.uuid4().hex[:12]}"
        snap = deepcopy(state)
        if hasattr(snap, "checkpoint_id"):
            snap.checkpoint_id = cp_id
        cp = GraphCheckpoint(
            checkpoint_id=cp_id,
            thread_id=thread_id,
            step_index=step_index,
            last_node=last_node,
            next_node=next_node,
            status=status,
            state_snapshot=snap,
            pending_action=deepcopy(pending_action) if pending_action else None,
            error=error,
        )
        async with self._lock:
            if thread_id not in self._threads and len(self._threads) >= self._max_threads:
                evicted_tid, evicted_cps = self._threads.popitem(last=False)
                for old in evicted_cps:
                    self._by_id.pop(old.checkpoint_id, None)
            history = self._threads.setdefault(thread_id, [])
            history.append(cp)
            self._by_id[cp_id] = cp
            self._threads.move_to_end(thread_id)
            while len(history) > self._max_per_thread:
                removed = history.pop(0)
                self._by_id.pop(removed.checkpoint_id, None)
        return cp

    async def get_latest(self, thread_id: str) -> GraphCheckpoint | None:
        async with self._lock:
            history = self._threads.get(thread_id)
            if not history:
                return None
            return deepcopy(history[-1])

    async def get_by_id(self, checkpoint_id: str) -> GraphCheckpoint | None:
        async with self._lock:
            cp = self._by_id.get(checkpoint_id)
            return deepcopy(cp) if cp is not None else None

    async def list_history(self, thread_id: str) -> list[GraphCheckpoint]:
        async with self._lock:
            return [deepcopy(cp) for cp in self._threads.get(thread_id, ())]

    async def mark_approval_decision(
        self,
        thread_id: str,
        *,
        approved: bool,
        reviewer: str | None = None,
    ) -> GraphCheckpoint | None:
        async with self._lock:
            history = self._threads.get(thread_id)
            if not history:
                return None
            latest = history[-1]
            if latest.status != "awaiting_approval":
                return deepcopy(latest)
            snap = deepcopy(latest.state_snapshot)
            if hasattr(snap, "approval_status"):
                snap.approval_status = "approved" if approved else "rejected"
            if isinstance(latest.pending_action, dict):
                latest.pending_action["reviewed_by"] = reviewer or "human"
                latest.pending_action["decision"] = "approved" if approved else "rejected"
            new_status: CheckpointStatus = "approved" if approved else "rejected"
            next_cp = GraphCheckpoint(
                checkpoint_id=f"cp-{uuid.uuid4().hex[:12]}",
                thread_id=thread_id,
                step_index=latest.step_index,
                last_node=latest.last_node,
                next_node=latest.next_node,
                status=new_status,
                state_snapshot=snap,
                pending_action=deepcopy(latest.pending_action),
            )
            history.append(next_cp)
            self._by_id[next_cp.checkpoint_id] = next_cp
            return deepcopy(next_cp)
