# Day 5 — Baseline ReAct variant (mindframe) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Land Day 5 of the 14-day mindframe build: the conversation-history ReAct baseline that mindframe is benchmarked against. After this commit a caller can construct `BaselineHarness(...)` and run it side-by-side with the Day-3 `Harness` on the same goal.

**Architecture:** One new module `src/mindframe/baseline.py` with three public symbols — `make_trajectory_renderer` (factory returning a closure-captured `RenderContext`), `BaselineResult` (frozen outcome dataclass), and `BaselineHarness` (outer-loop class). The harness constructs an `Agent` with a custom renderer that closes over a mutable history list. No Cortex, no StateStore. The trajectory closure exercises Day 3's `RenderContext = Callable[[MindState], str]` design as its second consumer.

**Tech Stack:** Python 3.11, pydantic v2 (for `MindState`), pytest. No new deps.

**Standing constraints (read once, hold throughout):**
- Single `Day 5: baseline ReAct variant` commit at the end.
- Domain-generic — NO `pareto`, `nsga`, `smote`, `imbalanced`, `minority class` in any code/tests/docs.
- `MindState{goal, mindstate}` schema v1 stays frozen (untouched here).
- No new dependencies beyond the locked set.
- All 79 Day-4 tests must still pass unchanged (78 pass + 1 skipped).
- `ruff` clean (line length 100), `mypy --strict src tests` clean (target: 20 source files), ~87 tests collected (~86 pass + 1 skip), domain-leak grep clean.
- Architectural seam honored: system prompt stays the Day-2 `_AGENT_BASE_PROMPT` (untouched); the trajectory closure-renderer produces ONLY the user-message string; the renderer ignores `state.mindstate`.

---

## File Structure

**New:**
- `src/mindframe/baseline.py` — `make_trajectory_renderer` factory, `BaselineResult` dataclass, `BaselineHarness` class. Single responsibility: drive a conversation-history ReAct loop using the existing `Agent` class.
- `tests/test_baseline.py` — eight tests for the renderer, the result dataclass, and the harness loop.

**Modified:**
- `src/mindframe/__init__.py` — export the three new public symbols.

**Unchanged:**
- `src/mindframe/agents.py`, `harness.py`, `context.py`, `state.py`, `persistence.py`, `brain.py`, `tools.py`, `types.py`, `llm.py` — Day 5 doesn't touch any consumer.
- `tests/conftest.py`, `tests/test_agents.py`, `tests/test_harness.py`, `tests/test_brain.py`, `tests/test_smoke.py`, `tests/test_llm.py`.

---

## Task 1: `make_trajectory_renderer` factory (TDD)

Lay down the renderer that closes over a mutable `list[AgentTurn]`, plus three tests pinning its output shape.

**Files:**
- Create: `src/mindframe/baseline.py` (skeleton with just the factory for this task)
- Create: `tests/test_baseline.py`

- [ ] **Step 1: Create the failing tests**

Create `tests/test_baseline.py`:

```python
"""End-to-end tests for the BaselineHarness conversation-history ReAct variant."""

from __future__ import annotations

from typing import Any

import pytest

from tests.conftest import StubLLM

from mindframe import (
    AgentTurn,
    Brain,
    BrainReadRecord,
    LLMResponse,
    MindState,
    ToolCall,
)
from mindframe.agents import AppTool


# ------------------------------------------------------------------
# make_trajectory_renderer
# ------------------------------------------------------------------


def _turn(
    *,
    reasoning: str = "I considered options",
    brain_reads: tuple[BrainReadRecord, ...] = (),
    terminal_tool: str = "echo",
    terminal_input: dict[str, Any] | None = None,
    terminal_result: str = "echoed: x",
) -> AgentTurn:
    """Helper: build an AgentTurn with sensible defaults for tests."""
    return AgentTurn(
        reasoning=reasoning,
        brain_reads=brain_reads,
        terminal_tool=terminal_tool,
        terminal_input=terminal_input if terminal_input is not None else {"text": "x"},
        terminal_result=terminal_result,
    )


def test_make_trajectory_renderer_empty_history() -> None:
    """Empty history → goal + first-action cue, no <history> block."""
    from mindframe import make_trajectory_renderer

    history: list[AgentTurn] = []
    renderer = make_trajectory_renderer(history)
    output = renderer(MindState(goal="solve X", mindstate="ignored"))

    assert output == "<goal>solve X</goal>\n\nPick your first action now."
    assert "<history>" not in output


def test_make_trajectory_renderer_with_turns() -> None:
    """Non-empty history → <history> block with Turn N entries; trailing cue."""
    from mindframe import make_trajectory_renderer

    history: list[AgentTurn] = [
        _turn(
            reasoning="first thought",
            terminal_tool="echo",
            terminal_input={"text": "a"},
            terminal_result="echoed: a",
        ),
        _turn(
            reasoning="second thought",
            brain_reads=(
                BrainReadRecord(tool="read_memory", arguments={"path": "x.md"}, result="contents"),
            ),
            terminal_tool="echo",
            terminal_input={"text": "b"},
            terminal_result="echoed: b",
        ),
    ]
    renderer = make_trajectory_renderer(history)
    output = renderer(MindState(goal="solve Y", mindstate="ignored"))

    assert "<goal>solve Y</goal>" in output
    assert "<history>" in output
    assert "Turn 1:" in output
    assert "Turn 2:" in output
    assert "first thought" in output
    assert "second thought" in output
    assert "echo" in output
    assert "echoed: a" in output
    assert "echoed: b" in output
    assert "read_memory" in output
    assert output.rstrip().endswith("Pick your next action now.")


def test_make_trajectory_renderer_ignores_mindstate() -> None:
    """The trajectory IS the history in baseline mode; state.mindstate must not leak in."""
    from mindframe import make_trajectory_renderer

    history: list[AgentTurn] = [_turn(reasoning="r", terminal_result="x")]
    renderer = make_trajectory_renderer(history)

    out_a = renderer(MindState(goal="g", mindstate="ALPHA_MARKER"))
    out_b = renderer(MindState(goal="g", mindstate="BETA_MARKER"))

    assert out_a == out_b
    assert "ALPHA_MARKER" not in out_a
    assert "BETA_MARKER" not in out_b
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_baseline.py -v`
Expected: 3 failures with `ImportError: cannot import name 'make_trajectory_renderer' from 'mindframe'`.

- [ ] **Step 3: Create `src/mindframe/baseline.py` with just the factory**

```python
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
"""

from __future__ import annotations

from mindframe.context import RenderContext
from mindframe.state import MindState
from mindframe.types import AgentTurn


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
```

- [ ] **Step 4: Wire the factory through `src/mindframe/__init__.py`**

Replace the current `__init__.py` with:

```python
"""mindframe: state-regeneration agent harness (domain-generic)."""

from mindframe.agents import Agent, AppTool, Cortex, Initializer
from mindframe.baseline import make_trajectory_renderer
from mindframe.brain import Brain
from mindframe.context import RenderContext, state_regeneration_renderer
from mindframe.harness import Harness, HarnessResult
from mindframe.llm import AnthropicLLMClient
from mindframe.persistence import StateStore
from mindframe.state import MindState
from mindframe.types import (
    AgentTurn,
    BrainReadRecord,
    LLMClient,
    LLMResponse,
    ToolCall,
)

__all__ = [
    "Agent",
    "AgentTurn",
    "AnthropicLLMClient",
    "AppTool",
    "Brain",
    "BrainReadRecord",
    "Cortex",
    "Harness",
    "HarnessResult",
    "Initializer",
    "LLMClient",
    "LLMResponse",
    "MindState",
    "RenderContext",
    "StateStore",
    "ToolCall",
    "make_trajectory_renderer",
    "state_regeneration_renderer",
]
```

(`BaselineHarness` and `BaselineResult` are added by Tasks 2 and 3 — leave them out for now so this task's tests stay green without forward references.)

- [ ] **Step 5: Run the renderer tests to verify they pass**

Run: `uv run pytest tests/test_baseline.py -v`
Expected: 3 PASS.

- [ ] **Step 6: Run full suite + ruff + mypy**

Run: `uv run pytest -q && uv run ruff check . && uv run mypy --strict src tests`
Expected: clean. 82 collected (78 prior pass + 1 skip + 3 new = 82, or 81 pass + 1 skip).

---

## Task 2: `BaselineResult` dataclass (TDD)

**Files:**
- Modify: `src/mindframe/baseline.py` (add `BaselineResult`)
- Modify: `src/mindframe/__init__.py` (add `BaselineResult` export)
- Modify: `tests/test_baseline.py` (append the dataclass test)

- [ ] **Step 1: Append the failing test**

Append to `tests/test_baseline.py`:

```python
# ------------------------------------------------------------------
# BaselineResult
# ------------------------------------------------------------------


def test_baseline_result_is_frozen_dataclass() -> None:
    """BaselineResult is a frozen dataclass with three fields:
    history, finish_summary, step_count."""
    from dataclasses import fields, is_dataclass

    from mindframe import BaselineResult

    assert is_dataclass(BaselineResult)
    field_names = {f.name for f in fields(BaselineResult)}
    assert field_names == {"history", "finish_summary", "step_count"}

    result = BaselineResult(
        history=(_turn(),),
        finish_summary="done",
        step_count=1,
    )
    with pytest.raises(Exception):
        result.step_count = 99  # type: ignore[misc]
```

- [ ] **Step 2: Run the new test to verify it fails**

Run: `uv run pytest tests/test_baseline.py::test_baseline_result_is_frozen_dataclass -v`
Expected: FAIL with `ImportError: cannot import name 'BaselineResult' from 'mindframe'`.

- [ ] **Step 3: Add `BaselineResult` to `src/mindframe/baseline.py`**

Insert these imports near the top of `src/mindframe/baseline.py` (after the existing `from __future__ import annotations` and before the `mindframe.context` import):

```python
from dataclasses import dataclass
```

Then append `BaselineResult` to the module (after `make_trajectory_renderer`):

```python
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
```

- [ ] **Step 4: Add `BaselineResult` to `src/mindframe/__init__.py`**

Update the imports and `__all__` to include `BaselineResult` alongside `make_trajectory_renderer`. Final state:

```python
"""mindframe: state-regeneration agent harness (domain-generic)."""

from mindframe.agents import Agent, AppTool, Cortex, Initializer
from mindframe.baseline import BaselineResult, make_trajectory_renderer
from mindframe.brain import Brain
from mindframe.context import RenderContext, state_regeneration_renderer
from mindframe.harness import Harness, HarnessResult
from mindframe.llm import AnthropicLLMClient
from mindframe.persistence import StateStore
from mindframe.state import MindState
from mindframe.types import (
    AgentTurn,
    BrainReadRecord,
    LLMClient,
    LLMResponse,
    ToolCall,
)

__all__ = [
    "Agent",
    "AgentTurn",
    "AnthropicLLMClient",
    "AppTool",
    "BaselineResult",
    "Brain",
    "BrainReadRecord",
    "Cortex",
    "Harness",
    "HarnessResult",
    "Initializer",
    "LLMClient",
    "LLMResponse",
    "MindState",
    "RenderContext",
    "StateStore",
    "ToolCall",
    "make_trajectory_renderer",
    "state_regeneration_renderer",
]
```

(`BaselineResult` slots between `AppTool` and `Brain` because `Bas...` < `Br...`.)

- [ ] **Step 5: Run the test to verify it passes**

Run: `uv run pytest tests/test_baseline.py::test_baseline_result_is_frozen_dataclass -v`
Expected: PASS.

- [ ] **Step 6: Run full suite + ruff + mypy**

Run: `uv run pytest -q && uv run ruff check . && uv run mypy --strict src tests`
Expected: clean. 83 collected (82 pass + 1 skip).

---

## Task 3: `BaselineHarness` class with `run()` (TDD)

The meat of Day 5. Five tests cover happy path, accumulation, max_turns, error propagation, and the no-Cortex invariant.

**Files:**
- Modify: `src/mindframe/baseline.py` (add `BaselineHarness`)
- Modify: `src/mindframe/__init__.py` (add `BaselineHarness` export)
- Modify: `tests/test_baseline.py` (append five tests)

- [ ] **Step 1: Append all five harness tests as failing**

Append to `tests/test_baseline.py`:

```python
# ------------------------------------------------------------------
# BaselineHarness
# ------------------------------------------------------------------


def _echo_tool() -> AppTool:
    """Local AppTool builder. Doesn't reuse the conftest.echo_tool fixture
    because BaselineHarness constructs Agent internally — tests build the
    AppTool directly so they can pass it through the harness constructor."""

    def handler(args: dict[str, Any]) -> str:
        return f"echoed: {args.get('text', '')}"

    schema = {
        "name": "echo",
        "description": "Echo text back.",
        "input_schema": {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
    }
    return AppTool(schema=schema, handler=handler)


def test_baseline_first_turn_finish(tmp_path: Any) -> None:
    """Agent's first call is finish → step_count=0, history=(), finish_summary populated."""
    from mindframe import BaselineHarness, BaselineResult

    brain = Brain(tmp_path / "brain")
    stub = StubLLM(
        responses=[
            LLMResponse(
                text="",
                tool_calls=(ToolCall(id="f", name="finish", arguments={"summary": "trivial"}),),
                stop_reason="tool_use",
            )
        ]
    )
    harness = BaselineHarness(llm=stub, brain=brain, app_tools=[_echo_tool()])

    result = harness.run(MindState(goal="g", mindstate=""))

    assert isinstance(result, BaselineResult)
    assert result.step_count == 0
    assert result.history == ()
    assert result.finish_summary == "trivial"


def test_baseline_accumulates_trajectory_across_turns(tmp_path: Any) -> None:
    """Three turns: echo / echo / finish. The renderer's view of history grows
    each turn, and the second/third LLM calls see the prior turns in their
    user-message content."""
    from mindframe import BaselineHarness

    brain = Brain(tmp_path / "brain")
    stub = StubLLM(
        responses=[
            LLMResponse(
                text="acting 1",
                tool_calls=(ToolCall(id="e1", name="echo", arguments={"text": "a"}),),
                stop_reason="tool_use",
            ),
            LLMResponse(
                text="acting 2",
                tool_calls=(ToolCall(id="e2", name="echo", arguments={"text": "b"}),),
                stop_reason="tool_use",
            ),
            LLMResponse(
                text="done",
                tool_calls=(ToolCall(id="f", name="finish", arguments={"summary": "wrap"}),),
                stop_reason="tool_use",
            ),
        ]
    )
    harness = BaselineHarness(llm=stub, brain=brain, app_tools=[_echo_tool()])

    result = harness.run(MindState(goal="g", mindstate=""))

    assert result.step_count == 2
    assert result.finish_summary == "wrap"
    assert len(result.history) == 2
    assert result.history[0].terminal_tool == "echo"
    assert result.history[1].terminal_tool == "echo"

    # Second LLM call's user message must contain Turn 1.
    second_call_user_msg = stub.calls[1]["messages"][0]
    assert second_call_user_msg["role"] == "user"
    assert "Turn 1:" in second_call_user_msg["content"]
    assert "acting 1" in second_call_user_msg["content"]

    # Third LLM call's user message must contain Turn 1 and Turn 2.
    third_call_user_msg = stub.calls[2]["messages"][0]
    assert "Turn 1:" in third_call_user_msg["content"]
    assert "Turn 2:" in third_call_user_msg["content"]
    assert "acting 2" in third_call_user_msg["content"]


def test_baseline_max_turns_returns_none_summary(tmp_path: Any) -> None:
    """max_turns=3 with a never-finish stream → finish_summary=None, step_count=3."""
    from mindframe import BaselineHarness

    brain = Brain(tmp_path / "brain")

    def echo_response(label: str) -> LLMResponse:
        return LLMResponse(
            text="",
            tool_calls=(ToolCall(id=f"e_{label}", name="echo", arguments={"text": label}),),
            stop_reason="tool_use",
        )

    stub = StubLLM(responses=[echo_response("a"), echo_response("b"), echo_response("c")])
    harness = BaselineHarness(
        llm=stub, brain=brain, app_tools=[_echo_tool()], max_turns=3
    )

    result = harness.run(MindState(goal="g", mindstate=""))

    assert result.finish_summary is None
    assert result.step_count == 3
    assert len(result.history) == 3


def test_baseline_propagates_agent_runtime_error(tmp_path: Any) -> None:
    """If Agent.run raises, the exception bubbles out of BaselineHarness.run."""
    from mindframe import BaselineHarness

    brain = Brain(tmp_path / "brain")
    # Agent emits no tool calls → RuntimeError per Day 2.
    stub = StubLLM(
        responses=[LLMResponse(text="thinking", tool_calls=(), stop_reason="end_turn")]
    )
    harness = BaselineHarness(llm=stub, brain=brain, app_tools=[_echo_tool()])

    with pytest.raises(RuntimeError):
        harness.run(MindState(goal="g", mindstate=""))


def test_baseline_does_not_use_cortex(tmp_path: Any) -> None:
    """Two-turn run (echo → finish) calls the LLM exactly twice — no Cortex turn between.
    A Cortex-using harness would show 3 LLM calls for the same scripted setup."""
    from mindframe import BaselineHarness

    brain = Brain(tmp_path / "brain")
    stub = StubLLM(
        responses=[
            LLMResponse(
                text="",
                tool_calls=(ToolCall(id="e", name="echo", arguments={"text": "x"}),),
                stop_reason="tool_use",
            ),
            LLMResponse(
                text="",
                tool_calls=(ToolCall(id="f", name="finish", arguments={"summary": "ok"}),),
                stop_reason="tool_use",
            ),
        ]
    )
    harness = BaselineHarness(llm=stub, brain=brain, app_tools=[_echo_tool()])

    result = harness.run(MindState(goal="g", mindstate=""))

    assert result.step_count == 1
    assert result.finish_summary == "ok"
    assert len(stub.calls) == 2  # one Agent turn that echoed + one Agent turn that finished.
```

- [ ] **Step 2: Run the harness tests to verify they fail**

Run: `uv run pytest tests/test_baseline.py -v`
Expected: 4 prior pass; 5 new fail with `ImportError: cannot import name 'BaselineHarness' from 'mindframe'`.

- [ ] **Step 3: Add `BaselineHarness` to `src/mindframe/baseline.py`**

Add these imports near the top of `src/mindframe/baseline.py` (after the existing `dataclass` import):

```python
from mindframe.agents import Agent, AppTool
from mindframe.brain import Brain
from mindframe.types import LLMClient
```

Then append `BaselineHarness` to the module (after `BaselineResult`):

```python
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
    ) -> None:
        self._llm = llm
        self._brain = brain
        self._app_tools = list(app_tools)
        self._max_turns = max_turns
        self._max_agent_steps = max_agent_steps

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

        return BaselineResult(
            history=tuple(history),
            finish_summary=None,
            step_count=self._max_turns,
        )
```

- [ ] **Step 4: Add `BaselineHarness` to `src/mindframe/__init__.py`**

Update the imports and `__all__`:

```python
"""mindframe: state-regeneration agent harness (domain-generic)."""

from mindframe.agents import Agent, AppTool, Cortex, Initializer
from mindframe.baseline import BaselineHarness, BaselineResult, make_trajectory_renderer
from mindframe.brain import Brain
from mindframe.context import RenderContext, state_regeneration_renderer
from mindframe.harness import Harness, HarnessResult
from mindframe.llm import AnthropicLLMClient
from mindframe.persistence import StateStore
from mindframe.state import MindState
from mindframe.types import (
    AgentTurn,
    BrainReadRecord,
    LLMClient,
    LLMResponse,
    ToolCall,
)

__all__ = [
    "Agent",
    "AgentTurn",
    "AnthropicLLMClient",
    "AppTool",
    "BaselineHarness",
    "BaselineResult",
    "Brain",
    "BrainReadRecord",
    "Cortex",
    "Harness",
    "HarnessResult",
    "Initializer",
    "LLMClient",
    "LLMResponse",
    "MindState",
    "RenderContext",
    "StateStore",
    "ToolCall",
    "make_trajectory_renderer",
    "state_regeneration_renderer",
]
```

(`BaselineHarness` slots between `AppTool` and `BaselineResult` because `BaselineH...` < `BaselineR...`.)

- [ ] **Step 5: Run the harness tests to verify they pass**

Run: `uv run pytest tests/test_baseline.py -v`
Expected: 9 PASS.

- [ ] **Step 6: Run full suite + ruff + mypy**

Run: `uv run pytest -q && uv run ruff check . && uv run mypy --strict src tests`
Expected: clean. 88 collected (87 pass + 1 skip).

---

## Task 4: Final verification + single Day-5 commit

**Files:** none (read-only verification + git).

- [ ] **Step 1: Confirm the test count matches the spec**

Run: `uv run pytest -q --tb=short`
Expected: 87 passed + 1 skipped (or 88 passed if `ANTHROPIC_API_KEY` is set in your environment).

Sanity:
Run: `uv run pytest --collect-only -q | tail -5`
Expected: 88 tests collected total (79 prior + 9 new).

- [ ] **Step 2: Domain-leak grep**

Run: `git grep -iE 'pareto|nsga|smote|imbalanced|minority class' -- src/ tests/ docs/superpowers/specs/2026-04-22-baseline-react-design.md docs/superpowers/plans/2026-04-22-baseline-react-day5.md README.md 2>&1; echo "exit=$?"`
Expected: no matches; `exit=1`.

- [ ] **Step 3: Day-1 sanity grep — old AgentState terminology must stay absent**

Run: `git grep -iE 'AgentState|Evidence|agent_state' -- src/ tests/ README.md 2>&1; echo "exit=$?"`
Expected: no matches; `exit=1`.

- [ ] **Step 4: ruff + mypy --strict**

Run: `uv run ruff check . && uv run mypy --strict src tests`
Expected: `All checks passed!` (ruff) and `Success: no issues found in 20 source files` (mypy — one more file than Day 4 because of `src/mindframe/baseline.py`).

- [ ] **Step 5: Confirm git status is exactly the expected diff**

Run: `git status && git diff --stat`
Expected:
- New: `src/mindframe/baseline.py`, `tests/test_baseline.py`, `docs/superpowers/specs/2026-04-22-baseline-react-design.md`, `docs/superpowers/plans/2026-04-22-baseline-react-day5.md`.
- Modified: `src/mindframe/__init__.py`.
- Nothing else.

- [ ] **Step 6: Stage and commit**

```bash
git add \
  src/mindframe/baseline.py \
  src/mindframe/__init__.py \
  tests/test_baseline.py \
  docs/superpowers/specs/2026-04-22-baseline-react-design.md \
  docs/superpowers/plans/2026-04-22-baseline-react-day5.md

git commit -m "$(cat <<'EOF'
Day 5: baseline ReAct variant

BaselineHarness in src/mindframe/baseline.py drives the conversation-
history ReAct loop that mindframe is benchmarked against. Reuses the
existing Agent class with a custom RenderContext that closes over a
mutable list[AgentTurn] — the trajectory grows each turn instead of
being regenerated from a Cortex-synthesized MindState. The system
prompt stays the Day-2 _AGENT_BASE_PROMPT; only the user-message slot
changes, exercising Day 3's renderer-as-callable design as its second
consumer. No Cortex, no StateStore — the library takes no stance on
persistence; Day 6 logging owns that.
EOF
)"
```

- [ ] **Step 7: Verify the commit landed cleanly**

Run: `git log --oneline -5 && git status`
Expected: top commit is `Day 5: baseline ReAct variant`; working tree clean.

---

## Verification (end-to-end)

- 79 Day-4 tests still pass unchanged (`baseline.py` is purely additive — it imports `Agent`, `Brain`, `LLMClient`, `MindState`, `RenderContext`, `AgentTurn`, `AppTool` but mutates none of them).
- `tests/test_baseline.py` covers: empty-history render, multi-turn render, mindstate-ignored invariant, `BaselineResult` frozen-dataclass shape, first-turn-finish, multi-turn accumulation with closure-mutation propagation, `max_turns` cap, RuntimeError propagation, no-Cortex invariant.
- `ruff` clean (line length 100), `mypy --strict` clean across `src/` + `tests/` (20 source files).
- Domain-leak grep clean.
- Day-1 `AgentState`/`Evidence` grep clean.
- Single `Day 5: baseline ReAct variant` commit landed.

---

## Self-review notes

- **Spec coverage:** `make_trajectory_renderer` factory + closure semantics (Task 1), `BaselineResult` dataclass (Task 2), `BaselineHarness` class with `run()` algorithm + invariants (Task 3), error-propagate-not-catch (Task 3 — `test_baseline_propagates_agent_runtime_error`), no-Cortex invariant (Task 3 — `test_baseline_does_not_use_cortex`), exports through Tasks 1/2/3, architectural seam (system prompt unchanged — confirmed by reusing `Agent` which hardcodes `_AGENT_BASE_PROMPT`), domain genericity (Task 4 grep step), verification gates (Task 4).
- **Placeholder scan:** every code step contains the actual code; every command shows the exact invocation; no "TBD" / "implement later" / "similar to Task N" patterns.
- **Type consistency:** `make_trajectory_renderer(history: list[AgentTurn]) -> RenderContext` matches across plan tasks. `BaselineResult` field names (`history`, `finish_summary`, `step_count`) and types (`tuple[AgentTurn, ...]`, `str | None`, `int`) match across the dataclass definition, the construction calls in `BaselineHarness.run`, and the test assertions. `BaselineHarness.__init__` kwargs (`llm`, `brain`, `app_tools`, `max_turns=50`, `max_agent_steps=10`) match the spec. The `Agent` constructor call inside `BaselineHarness.run` correctly uses `render_context=renderer` (the kwarg name added in Day 3) and `max_steps=self._max_agent_steps` (Day-2 Agent kwarg).
