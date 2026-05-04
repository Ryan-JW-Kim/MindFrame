"""Baseline ReAct variant: conversation-history outer loop without Cortex.

Day-5 design: ``BaselineHarness`` drives an ``Agent`` whose user-message
content accumulates as the trajectory grows, instead of being
regenerated from a Cortex-synthesized ``MindState``. The system prompt
stays the Day-2 ``_AGENT_BASE_PROMPT`` (Agent's stable instructions);
only the user-message slot changes — that's the seam Day 3's
``RenderContext`` design opened.

No Cortex involvement, no ``StateStore`` writes, no persistence. The
trajectory lives in a list owned by the harness and is captured by the
renderer's closure. mindframe-side state (``state.mindstate``) is
intentionally ignored — the trajectory IS the history in baseline mode.

Day 6 added an ``on_turn_complete`` callback fired after each non-finish
Agent turn is appended to history. The harness imports nothing from
logging; the callback is a generic ``Callable[[], None]`` the caller wires.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from mindframe.agents import Agent, AppTool
from mindframe.brain import Brain
from mindframe.context import RenderContext
from mindframe.state import MindState
from mindframe.types import AgentTurn, LLMClient


def make_trajectory_renderer(history: list[AgentTurn]) -> RenderContext:
    """Build a ``RenderContext`` that closes over a mutable list of turns.

    The harness mutates ``history`` between Agent turns; the closure
    sees those mutations because lists are mutable. Each Agent.run
    call invokes the renderer at most once at the start of its inner
    tool-use loop, so each turn reads the trajectory as it stood when
    that turn began.

    Output shape:

    - Empty history: ``<goal>{goal}</goal>\\n\\nPick your first action now.``
    - With history:  ``<goal>{goal}</goal>\\n\\n<history>\\n{turns}\\n</history>\\n\\nPick your next action now.``

    Each turn is rendered as::

        Turn N:
          reasoning: <reasoning>
          brain_reads: <comma-joined "tool(args) -> result"> | (none)
          action: <terminal_tool>(<terminal_input>) -> <terminal_result>

    ``state.mindstate`` is intentionally ignored.
    """

    def renderer(state: MindState) -> str:
        goal_block = f"<goal>{state.goal}</goal>"
        if not history:
            return f"{goal_block}\n\nPick your first action now."

        turn_blocks: list[str] = []
        for index, turn in enumerate(history, start=1):
            if turn.brain_reads:
                brain_reads = ", ".join(
                    f"{record.tool}({record.arguments}) -> {record.result!r}"
                    for record in turn.brain_reads
                )
            else:
                brain_reads = "(none)"
            turn_blocks.append(
                f"Turn {index}:\n"
                f"  reasoning: {turn.reasoning}\n"
                f"  brain_reads: {brain_reads}\n"
                f"  action: {turn.terminal_tool}({turn.terminal_input}) "
                f"-> {turn.terminal_result!r}"
            )
        history_block = "<history>\n" + "\n\n".join(turn_blocks) + "\n</history>"
        return f"{goal_block}\n\n{history_block}\n\nPick your next action now."

    return renderer


@dataclass(frozen=True)
class BaselineResult:
    """Outcome of one ``BaselineHarness.run`` invocation.

    ``history`` is the immutable snapshot of every non-finish turn the
    Agent completed, in order. The trailing ``finish`` turn is NOT
    included — it informs no future render call and carries its summary
    via ``finish_summary``.

    ``finish_summary`` is the string Agent passed to ``finish``, or
    ``None`` if ``max_turns`` was hit instead.

    ``step_count`` matches Day-3 ``HarnessResult`` semantics: ``0`` if
    Agent's first call was ``finish``; ``N`` if N turns ran before
    finish on turn N+1; equal to ``max_turns`` if the cap was hit.
    """

    history: tuple[AgentTurn, ...]
    finish_summary: str | None
    step_count: int


class BaselineHarness:
    """Outer loop: drives ``Agent`` against a closure-captured trajectory.

    Constructor mirrors the inputs an ``Agent`` needs (``llm``, ``brain``,
    ``app_tools``, ``max_agent_steps``) plus the outer-loop cap
    (``max_turns``). The harness builds the trajectory list, the renderer
    closure, and the Agent in ``__init__``-time setup; each ``run(...)``
    drives the loop until ``finish`` or ``max_turns``.

    No Cortex. No StateStore. The library takes no stance on persistence
    — Day 6 logging owns that.
    """

    def __init__(
        self,
        *,
        llm: LLMClient,
        brain: Brain,
        app_tools: list[AppTool],
        max_turns: int = 50,
        max_agent_steps: int = 10,
        on_turn_complete: Callable[[], None] | None = None,
    ) -> None:
        self._llm = llm
        self._brain = brain
        self._app_tools = list(app_tools)
        self._max_turns = max_turns
        self._max_agent_steps = max_agent_steps
        self._on_turn_complete = on_turn_complete

    def run(self, initial_state: MindState) -> BaselineResult:
        """Drive the conversation-history ReAct loop. Returns ``BaselineResult``."""
        history: list[AgentTurn] = []
        renderer = make_trajectory_renderer(history)
        agent = Agent(
            llm=self._llm,
            brain=self._brain,
            app_tools=self._app_tools,
            max_steps=self._max_agent_steps,
            render_context=renderer,
        )

        for step in range(1, self._max_turns + 1):
            turn = agent.run(initial_state)
            if turn.terminal_tool == "finish":
                return BaselineResult(
                    history=tuple(history),
                    finish_summary=turn.terminal_result,
                    step_count=step - 1,
                )
            history.append(turn)
            if self._on_turn_complete is not None:
                self._on_turn_complete()

        return BaselineResult(
            history=tuple(history),
            finish_summary=None,
            step_count=self._max_turns,
        )
