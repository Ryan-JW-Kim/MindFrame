"""Outer agent loop: drive Agent → Cortex alternation with persistent state snapshots.

Day-3 design: ``Harness`` wraps an ``Agent`` + ``Cortex`` pair plus a
``StateStore`` and runs the regeneration loop until either the Agent
calls ``finish`` or ``max_turns`` is reached. Initializer is NOT owned
by the harness — the caller runs Initializer separately (or skips it)
and passes ``initial_state`` into ``Harness.run``. This keeps each agent
class independently usable from CLI / scripted / test entry points.

Day 6 added an ``on_turn_complete`` callback fired after each completed
Agent→Cortex→save cycle. The harness imports nothing from logging; the
callback is a generic ``Callable[[], None]`` the caller wires.

Errors propagate. The library takes no stance on retry: callers wrap
``Harness.run`` in try/except if they want recovery, and the StateStore
is the resumption point — the last persisted row is the most recent
known-good state.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from mindframe.agents import Agent, Cortex
from mindframe.persistence import StateStore
from mindframe.state import MindState


@dataclass(frozen=True)
class HarnessResult:
    """Outcome of one complete ``Harness.run`` invocation.

    ``final_state`` is the last state the harness saw at end-of-run. If
    the run ended via Agent.finish, this is the state Agent was acting
    on (i.e., the most recently saved StateStore row). If the run hit
    ``max_turns`` it is the state from the last completed Cortex
    regeneration.

    ``finish_summary`` is the string Agent passed to ``finish``, or
    ``None`` if ``max_turns`` was hit instead.

    ``step_count`` is the number of completed Agent → Cortex → save
    cycles. Zero if Agent's first call was ``finish``; equal to
    ``max_turns`` if the cap was hit.
    """

    final_state: MindState
    finish_summary: str | None
    step_count: int


class Harness:
    """Outer loop: Agent → Cortex alternation with per-turn StateStore persistence.

    Constructor takes a configured ``Agent``, a configured ``Cortex``, a
    ``StateStore``, and a ``run_id`` that namespaces this run's snapshots
    in the store. ``max_turns`` caps the outer loop independently of the
    per-agent step caps from Day 2.

    Each call to ``run`` saves the initial state at step 0, then iterates
    Agent → (finish? return : Cortex → save) up to ``max_turns``. Errors
    from either agent or the store propagate; the last persisted row is
    always a clean resumption point.
    """

    def __init__(
        self,
        *,
        agent: Agent,
        cortex: Cortex,
        store: StateStore,
        run_id: str,
        max_turns: int = 50,
        on_turn_complete: Callable[[], None] | None = None,
    ) -> None:
        self._agent = agent
        self._cortex = cortex
        self._store = store
        self._run_id = run_id
        self._max_turns = max_turns
        self._on_turn_complete = on_turn_complete

    def run(self, initial_state: MindState) -> HarnessResult:
        """Drive the loop. Returns ``HarnessResult`` with run outcome."""
        self._store.save(self._run_id, 0, initial_state)
        current = initial_state

        for step in range(1, self._max_turns + 1):
            turn = self._agent.run(current)
            if turn.terminal_tool == "finish":
                return HarnessResult(
                    final_state=current,
                    finish_summary=turn.terminal_result,
                    step_count=step - 1,
                )
            current = self._cortex.run(current, turn)
            self._store.save(self._run_id, step, current)
            if self._on_turn_complete is not None:
                self._on_turn_complete()

        return HarnessResult(
            final_state=current,
            finish_summary=None,
            step_count=self._max_turns,
        )
