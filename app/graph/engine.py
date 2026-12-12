"""Async Stateful Graph Engine implementing LangGraph semantics cleanly without heavy lock-in."""

from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import AsyncIterator, Callable, Coroutine
from dataclasses import dataclass, field
from typing import Any

from app.core.logging import get_logger

START = "__start__"
END = "__end__"

logger = get_logger("agricom.ai.graph")


@dataclass(slots=True)
class GraphStepEvent[StateT]:
    """Telemetry event yielded after every graph node or parallel fan-out step."""

    node: str
    state: StateT
    elapsed_ms: float
    next_node: str | None = None
    interrupted: bool = False
    checkpoint_id: str | None = None
    status: str = "running"
    detail: dict[str, Any] = field(default_factory=dict)


class CompiledStateGraph[StateT]:
    """Executable compiled graph supporting edges, conditional branching, loops, and streaming."""

    def __init__(
        self,
        *,
        entry_point: str,
        nodes: dict[str, Callable[[StateT], Any]],
        parallel_groups: dict[str, tuple[list[str], str]],
        edges: dict[str, str],
        conditional_edges: dict[str, tuple[Callable[[StateT], Any], dict[str, str]]],
        max_steps: int = 24,
    ) -> None:
        self._entry_point = entry_point
        self._nodes = nodes
        self._parallel_groups = parallel_groups
        self._edges = edges
        self._conditional_edges = conditional_edges
        self._max_steps = max_steps

    async def _invoke_callable(self, fn: Callable[[StateT], Any], state: StateT) -> Any:
        res = fn(state)
        if inspect.isawaitable(res):
            return await res
        return res

    async def _run_node(self, node_name: str, state: StateT) -> tuple[str, float]:
        t0 = time.perf_counter()
        if node_name in self._parallel_groups:
            branches, join_next = self._parallel_groups[node_name]
            await asyncio.gather(
                *(self._invoke_callable(self._nodes[b], state) for b in branches)
            )
            elapsed = round((time.perf_counter() - t0) * 1000, 2)
            self._record_step(state, f"parallel({','.join(branches)})", elapsed)
            return join_next, elapsed

        fn = self._nodes[node_name]
        update = await self._invoke_callable(fn, state)
        if isinstance(update, dict):
            for k, v in update.items():
                if hasattr(state, k):
                    setattr(state, k, v)
        elapsed = round((time.perf_counter() - t0) * 1000, 2)
        self._record_step(state, node_name, elapsed)

        # Determine next node via conditional edge or static edge
        if node_name in self._conditional_edges:
            router_fn, mapping = self._conditional_edges[node_name]
            route_key = str(await self._invoke_callable(router_fn, state))
            nxt = mapping.get(route_key, mapping.get("default", END))
            return nxt, elapsed

        return self._edges.get(node_name, END), elapsed

    @staticmethod
    def _record_step(state: Any, label: str, elapsed_ms: float) -> None:
        if hasattr(state, "node_history") and isinstance(state.node_history, list):
            state.node_history.append(label)
        if hasattr(state, "execution_graph") and isinstance(state.execution_graph, list):
            state.execution_graph.append({"node": label, "elapsed_ms": elapsed_ms})

    async def ainvoke(
        self,
        initial_state: StateT,
        *,
        checkpointer: Any | None = None,
        thread_id: str | None = None,
        start_node: str | None = None,
    ) -> StateT:
        state = initial_state
        async for _ in self.astream(
            state,
            checkpointer=checkpointer,
            thread_id=thread_id,
            start_node=start_node,
        ):
            pass
        return state

    async def astream(
        self,
        initial_state: StateT,
        *,
        checkpointer: Any | None = None,
        thread_id: str | None = None,
        start_node: str | None = None,
    ) -> AsyncIterator[GraphStepEvent[StateT]]:
        state = initial_state
        current = start_node or self._entry_point
        steps = 0
        eff_thread_id = thread_id or getattr(state, "thread_id", None) or getattr(
            state, "conversation_id", None
        )
        if hasattr(state, "thread_id") and eff_thread_id:
            state.thread_id = eff_thread_id

        while current and current != END:
            steps += 1
            if steps > self._max_steps:
                logger.warning("langgraph_max_steps_reached", max_steps=self._max_steps)
                break
            try:
                nxt, elapsed = await self._run_node(current, state)
            except Exception as exc:
                if checkpointer is not None and eff_thread_id:
                    await checkpointer.save(
                        thread_id=eff_thread_id,
                        step_index=steps,
                        last_node=current,
                        next_node=current,
                        status="failed",
                        state=state,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                raise

            approval_pending = getattr(state, "approval_status", "none") == "pending"
            cp_id: str | None = None
            step_status = (
                "awaiting_approval"
                if approval_pending
                else ("completed" if nxt == END else "running")
            )
            resume_target = (
                getattr(state, "resume_next_node", None) or nxt if approval_pending else nxt
            )
            if checkpointer is not None and eff_thread_id:
                cp = await checkpointer.save(
                    thread_id=eff_thread_id,
                    step_index=steps,
                    last_node=current,
                    next_node=resume_target,
                    status=step_status,
                    state=state,
                    pending_action=getattr(state, "pending_action", None),
                )
                cp_id = cp.checkpoint_id
                if hasattr(state, "checkpoint_id"):
                    state.checkpoint_id = cp_id

            yield GraphStepEvent(
                node=current,
                state=state,
                elapsed_ms=elapsed,
                next_node=END if approval_pending else nxt,
                interrupted=approval_pending,
                checkpoint_id=cp_id,
                status=step_status,
                detail={
                    "records_count": len(getattr(state, "records", []) or []),
                    "tools_executed": list(getattr(state, "tools_executed", []) or []),
                    "rag_hits": int(getattr(state, "rag_hits", 0) or 0),
                },
            )
            if approval_pending:
                break
            current = nxt

    async def aresume(
        self,
        *,
        checkpointer: Any,
        thread_id: str,
    ) -> StateT:
        """Resume execution from the latest saved checkpoint (after approval or crash)."""
        latest = await checkpointer.get_latest(thread_id)
        if latest is None:
            raise ValueError(f"No checkpoint found for thread '{thread_id}'.")
        state = latest.state_snapshot
        start_at = latest.next_node or END
        if start_at == END:
            return state
        return await self.ainvoke(
            state,
            checkpointer=checkpointer,
            thread_id=thread_id,
            start_node=start_at,
        )


class StateGraph[StateT]:
    """Builder for async LangGraph workflows with conditional edges, loops, and parallel fan-out."""

    def __init__(self) -> None:
        self._entry_point: str = START
        self._nodes: dict[str, Callable[[StateT], Coroutine[Any, Any, Any] | Any]] = {}
        self._parallel_groups: dict[str, tuple[list[str], str]] = {}
        self._edges: dict[str, str] = {}
        self._conditional_edges: dict[str, tuple[Callable[[StateT], Any], dict[str, str]]] = {}

    def add_node(
        self,
        name: str,
        fn: Callable[[StateT], Coroutine[Any, Any, Any] | Any],
    ) -> StateGraph[StateT]:
        self._nodes[name] = fn
        return self

    def add_parallel_nodes(
        self,
        group_name: str,
        branches: list[str],
        join_next: str,
    ) -> StateGraph[StateT]:
        for b in branches:
            if b not in self._nodes:
                raise ValueError(f"Parallel branch node '{b}' must be registered first.")
        self._parallel_groups[group_name] = (list(branches), join_next)
        return self

    def set_entry_point(self, name: str) -> StateGraph[StateT]:
        self._entry_point = name
        return self

    def add_edge(self, src: str, dst: str) -> StateGraph[StateT]:
        self._edges[src] = dst
        return self

    def add_conditional_edges(
        self,
        src: str,
        router: Callable[[StateT], Any],
        mapping: dict[str, str],
    ) -> StateGraph[StateT]:
        self._conditional_edges[src] = (router, mapping)
        return self

    def compile(self, *, max_steps: int = 24) -> CompiledStateGraph[StateT]:
        entry = self._entry_point if self._entry_point != START else self._edges.get(START, END)
        if entry == END:
            raise ValueError("StateGraph has no entry point configured.")
        return CompiledStateGraph(
            entry_point=entry,
            nodes=dict(self._nodes),
            parallel_groups=dict(self._parallel_groups),
            edges=dict(self._edges),
            conditional_edges=dict(self._conditional_edges),
            max_steps=max_steps,
        )
