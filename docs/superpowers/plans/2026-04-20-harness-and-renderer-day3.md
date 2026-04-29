# Day 3 — Harness + context renderer (mindframe) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Land Day 3 of the 14-day mindframe build: an outer `Harness` loop that drives Agent → Cortex alternation with persistent `MindState` snapshots, plus a callable-based context renderer that decouples Agent's prompt composition from its class.

**Architecture:** The renderer is a `Callable[[MindState], str]` (no class) in a new `src/mindframe/context.py`; Agent gains an optional `render_context` kwarg defaulting to the library-shipped `state_regeneration_renderer`. The `Harness` in `src/mindframe/harness.py` owns the outer loop only (Initializer is the caller's choice), saves step 0 immediately, then iterates Agent → (finish? return : Cortex → save) up to `max_turns`. Errors propagate; the StateStore is the resumption point.

**Tech Stack:** Python 3.11, pydantic v2, stdlib `sqlite3`, pytest. No new runtime deps. uv-only env management.

**Standing constraints (read once, hold throughout):**
- Single `Day 3: harness + context renderer` commit at the end.
- Domain-generic — NO `pareto`, `nsga`, `smote`, `imbalanced`, `minority class` in code/tests/docs.
- `MindState{goal, mindstate}` schema v1 stays frozen.
- No new dependencies beyond the locked set (anthropic, pydantic, duckdb, pyarrow, python-dotenv; dev: pytest, pytest-cov, ruff, mypy).
- All 53 Day-2 tests must still pass unchanged.
- `ruff` clean, `mypy --strict` clean, ~60 tests green, domain-leak grep clean.

---

## File Structure

**New:**
- `src/mindframe/context.py` — `RenderContext` type alias and `state_regeneration_renderer` callable. Single-responsibility: turn `MindState` into the Agent prompt string.
- `src/mindframe/harness.py` — `Harness` class and `HarnessResult` frozen dataclass. Single-responsibility: outer Agent ↔ Cortex loop with StateStore persistence.
- `tests/conftest.py` — pytest shared fixtures: `StubLLM` (extracted from `tests/test_agents.py`) and `echo_tool` factory. Lets `test_harness.py` reuse the same scripted-LLM pattern without import gymnastics across test files.
- `tests/test_harness.py` — end-to-end `Harness.run` tests via `StubLLM` driving a real `Agent` + `Cortex`.

**Modified:**
- `src/mindframe/agents.py` — `Agent.__init__` adds `render_context: RenderContext | None = None`. `Agent._format_state` is removed; the call site uses `self._render_context(state)`. Strictly additive to public API.
- `src/mindframe/__init__.py` — export `Harness`, `HarnessResult`, `RenderContext`, `state_regeneration_renderer`.
- `tests/test_agents.py` — remove the local `StubLLM` definition (now in conftest); add three new tests for renderer injection.

**Unchanged (sanity-check after the refactor):**
- `src/mindframe/state.py`, `persistence.py`, `brain.py`, `tools.py`, `types.py`.
- `Cortex` and `Initializer` (Cortex's prompt formatting stays internal — the renderer replaces only Agent's `_format_state`).

---

## Task 1: Extract `StubLLM` to `tests/conftest.py`

DRY refactor of test infrastructure. `tests/test_harness.py` will reuse the same scripted-LLM pattern and the echo app tool — putting them in conftest avoids duplication and avoids cross-file test imports.

**Files:**
- Create: `tests/conftest.py`
- Modify: `tests/test_agents.py:1-50, 137-176, 397-413` (remove local `StubLLM`; remove local `_echo_tool`; replace usages with the conftest fixtures)

- [ ] **Step 1: Create `tests/conftest.py` with the shared `StubLLM` dataclass and `echo_tool` factory**

```python
"""Shared pytest fixtures for the mindframe test suite."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest

from mindframe import LLMResponse
from mindframe.agents import AppTool


@dataclass
class StubLLM:
    """Scripted LLM client for unit tests. Returns queued responses in order."""

    responses: list[LLMResponse]
    calls: list[dict[str, Any]] = field(default_factory=list)

    def call(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        self.calls.append({"system": system, "messages": messages, "tools": tools})
        if not self.responses:
            raise AssertionError("StubLLM ran out of scripted responses")
        return self.responses.pop(0)


@pytest.fixture
def echo_tool() -> AppTool:
    """A trivial app tool that echoes its `text` argument back. Used by Agent + Harness tests."""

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
```

- [ ] **Step 2: Strip the local `StubLLM` and `_echo_tool` definitions out of `tests/test_agents.py`**

In `tests/test_agents.py`:
1. Delete the `StubLLM` dataclass (lines ~136-153 of the existing file).
2. Delete the `_echo_tool()` helper (lines ~397-412).
3. Add `from tests.conftest import StubLLM` at the top — actually, **don't** import directly; pytest's conftest is auto-discovered. Replace the import-time symbol references: keep `StubLLM` name usages inline (pytest will pick the conftest one only if it's imported). Since `StubLLM` is not a fixture but a class, **import it explicitly**:

```python
from .conftest import StubLLM  # at top of test_agents.py, after the existing imports
```

If the existing `tests/` directory has no `__init__.py`, the relative import will fail. Verify with `ls tests/__init__.py` — if missing, create an empty `tests/__init__.py` first OR use `from conftest import StubLLM` (pytest adds conftest's dir to sys.path).

**Recommended approach (avoids the import-path fragility):** keep `StubLLM` directly in `conftest.py` AND have test files import it via `from conftest import StubLLM`. Pytest's rootdir inserts the conftest directory onto `sys.path`, so this works without an `__init__.py`. Do this in both `test_agents.py` and `test_harness.py`.

4. Replace every `_echo_tool()` call with the `echo_tool` pytest fixture parameter. Tests that need the echo tool become e.g. `def test_agent_finish_path(tmp_path, echo_tool):` and the body uses `echo_tool` directly (no parens — it's already an `AppTool`).

- [ ] **Step 3: Run the full test suite to confirm Day 2 tests still pass after the refactor**

Run: `uv run pytest -q`
Expected: all 53 Day-2 tests pass; no regressions, no import errors.

- [ ] **Step 4: Run ruff + mypy to catch any drift from the refactor**

Run: `uv run ruff check . && uv run mypy --strict src tests`
Expected: clean.

---

## Task 2: `RenderContext` type alias + `state_regeneration_renderer` (TDD)

**Files:**
- Create: `src/mindframe/context.py`
- Test: `tests/test_agents.py` (new tests appended near the Agent section)

- [ ] **Step 1: Write the failing test for the default renderer's output shape**

Append to `tests/test_agents.py`:

```python
# ------------------------------------------------------------------
# Context renderer
# ------------------------------------------------------------------


def test_state_regeneration_renderer_default_output() -> None:
    """The shipped renderer wraps goal/mindstate in tagged sections and ends with a cue."""
    from mindframe import MindState, state_regeneration_renderer

    rendered = state_regeneration_renderer(
        MindState(goal="solve X", mindstate="step 1: gather inputs")
    )

    assert "<goal>solve X</goal>" in rendered
    assert "<mindstate>\nstep 1: gather inputs\n</mindstate>" in rendered
    assert rendered.rstrip().endswith("Pick your next action now.")


def test_render_context_type_alias_exported() -> None:
    """RenderContext is exported and callable-shaped."""
    from mindframe import RenderContext

    # It's a type alias for Callable[[MindState], str]; just verify it imports.
    assert RenderContext is not None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_agents.py::test_state_regeneration_renderer_default_output -v`
Expected: FAIL with `ImportError` (no `state_regeneration_renderer` in `mindframe`).

- [ ] **Step 3: Create `src/mindframe/context.py`**

```python
"""Agent's prompt composition: callable that turns MindState into the prompt string.

Day-3 design: Agent's prompt-building is just a function from ``MindState``
to ``str``. The library ships ``state_regeneration_renderer`` as the
default — it wraps ``goal`` and ``mindstate`` in tagged sections and ends
with a "pick your next action" cue. Downstream variants (e.g., the Day-5
baseline ReAct mode that closes over a running trajectory) provide their
own callable matching the ``RenderContext`` type.

The renderer is intentionally NOT a class: a free function is the
narrowest interface that does the job, and it composes cleanly with
closures for stateful variants.
"""

from __future__ import annotations

from collections.abc import Callable

from mindframe.state import MindState

RenderContext = Callable[[MindState], str]
"""Type alias for any callable that builds the Agent's prompt string from a MindState."""


def state_regeneration_renderer(state: MindState) -> str:
    """Default Agent renderer: pin the goal, include the mindstate, cue the next action.

    The output has three regions joined by blank lines:
    1. ``<goal>...</goal>`` — the immutable run goal.
    2. ``<mindstate>\\n...\\n</mindstate>`` — Cortex's latest synthesis.
    3. ``Pick your next action now.`` — terminal cue biasing toward a tool call.

    Tagged sections let downstream consumers scrape the rendered prompt
    deterministically; the cue ensures the LLM doesn't drift into open
    chat when no obvious tool jumps out.
    """
    return (
        f"<goal>{state.goal}</goal>\n\n"
        f"<mindstate>\n{state.mindstate}\n</mindstate>\n\n"
        f"Pick your next action now."
    )
```

- [ ] **Step 4: Wire the new exports through `src/mindframe/__init__.py`**

Replace the existing `__init__.py` content with:

```python
"""mindframe: state-regeneration agent harness (domain-generic)."""

from mindframe.agents import Agent, AppTool, Cortex, Initializer
from mindframe.brain import Brain
from mindframe.context import RenderContext, state_regeneration_renderer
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
    "AppTool",
    "Brain",
    "BrainReadRecord",
    "Cortex",
    "Initializer",
    "LLMClient",
    "LLMResponse",
    "MindState",
    "RenderContext",
    "StateStore",
    "ToolCall",
    "state_regeneration_renderer",
]
```

(`Harness` and `HarnessResult` get added in Task 5 — leave them out for now so this task's tests stay green without forward references.)

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/test_agents.py::test_state_regeneration_renderer_default_output tests/test_agents.py::test_render_context_type_alias_exported -v`
Expected: PASS.

- [ ] **Step 6: Run the full suite + ruff + mypy**

Run: `uv run pytest -q && uv run ruff check . && uv run mypy --strict src tests`
Expected: clean.

---

## Task 3: Agent gains `render_context` kwarg; remove `_format_state` (TDD)

**Files:**
- Modify: `src/mindframe/agents.py:235-361`
- Test: `tests/test_agents.py` (append)

- [ ] **Step 1: Write the failing tests for Agent renderer injection**

Append to `tests/test_agents.py`:

```python
def test_agent_uses_default_renderer_when_render_context_omitted(tmp_path: Any, echo_tool) -> None:
    """If render_context is not passed, Agent uses state_regeneration_renderer — the
    rendered user message must contain the default renderer's tagged sections."""
    from mindframe import Brain, LLMResponse, MindState, ToolCall
    from mindframe.agents import Agent

    brain = Brain(tmp_path / "brain")
    stub = StubLLM(
        responses=[
            LLMResponse(
                text="",
                tool_calls=(ToolCall(id="f", name="finish", arguments={"summary": "ok"}),),
                stop_reason="tool_use",
            )
        ]
    )
    agent = Agent(llm=stub, brain=brain, app_tools=[echo_tool])
    agent.run(MindState(goal="G", mindstate="M"))

    user_msg = stub.calls[0]["messages"][0]
    assert user_msg["role"] == "user"
    assert "<goal>G</goal>" in user_msg["content"]
    assert "<mindstate>\nM\n</mindstate>" in user_msg["content"]


def test_agent_honors_custom_render_context(tmp_path: Any, echo_tool) -> None:
    """A caller-provided RenderContext overrides the default — its output is what the LLM sees."""
    from mindframe import Brain, LLMResponse, MindState, ToolCall
    from mindframe.agents import Agent

    brain = Brain(tmp_path / "brain")

    def custom_renderer(state: MindState) -> str:
        return f"CUSTOM::{state.goal}::{state.mindstate}"

    stub = StubLLM(
        responses=[
            LLMResponse(
                text="",
                tool_calls=(ToolCall(id="f", name="finish", arguments={"summary": "ok"}),),
                stop_reason="tool_use",
            )
        ]
    )
    agent = Agent(
        llm=stub,
        brain=brain,
        app_tools=[echo_tool],
        render_context=custom_renderer,
    )
    agent.run(MindState(goal="G", mindstate="M"))

    user_msg = stub.calls[0]["messages"][0]
    assert user_msg["content"] == "CUSTOM::G::M"


def test_agent_format_state_method_removed() -> None:
    """_format_state is gone — the renderer subsumes its job."""
    from mindframe.agents import Agent

    assert not hasattr(Agent, "_format_state")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_agents.py::test_agent_honors_custom_render_context tests/test_agents.py::test_agent_format_state_method_removed -v`
Expected: FAIL — `Agent.__init__` rejects `render_context`; `_format_state` still defined.

- [ ] **Step 3: Modify `src/mindframe/agents.py`**

In the imports block (after the existing `from mindframe.brain import Brain` line), add:

```python
from mindframe.context import RenderContext, state_regeneration_renderer
```

Modify `Agent.__init__` (currently `src/mindframe/agents.py:246-260`) to:

```python
def __init__(
    self,
    *,
    llm: LLMClient,
    brain: Brain,
    app_tools: list[AppTool],
    max_steps: int = 10,
    render_context: RenderContext | None = None,
) -> None:
    self._llm = llm
    self._brain = brain
    self._app_tools = list(app_tools)
    self._max_steps = max_steps
    self._render_context: RenderContext = render_context or state_regeneration_renderer
    self._app_tool_handlers: dict[str, Callable[[dict[str, Any]], str]] = {
        t.schema["name"]: t.handler for t in self._app_tools
    }
```

In `Agent.run` (currently `src/mindframe/agents.py:265`), replace:

```python
messages: list[dict[str, Any]] = [{"role": "user", "content": self._format_state(state)}]
```

with:

```python
messages: list[dict[str, Any]] = [{"role": "user", "content": self._render_context(state)}]
```

Delete the `_format_state` method entirely (currently `src/mindframe/agents.py:356-361`).

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_agents.py -v`
Expected: all Agent tests pass — both old (default behaviour preserved) and new (renderer injection works).

- [ ] **Step 5: Full suite + ruff + mypy**

Run: `uv run pytest -q && uv run ruff check . && uv run mypy --strict src tests`
Expected: clean.

---

## Task 4: `HarnessResult` dataclass (TDD)

**Files:**
- Create: `src/mindframe/harness.py` (skeleton with just `HarnessResult` for this task)
- Test: `tests/test_harness.py`

- [ ] **Step 1: Write the failing test for `HarnessResult` shape**

Create `tests/test_harness.py`:

```python
"""End-to-end tests for the Harness outer loop."""

from __future__ import annotations

from typing import Any

import pytest

from conftest import StubLLM  # pytest's rootdir puts conftest's dir on sys.path

from mindframe import (
    Brain,
    LLMResponse,
    MindState,
    StateStore,
    ToolCall,
)
from mindframe.agents import Agent, Cortex


def test_harness_result_is_frozen_dataclass() -> None:
    """HarnessResult is a frozen dataclass with three fields: final_state, finish_summary, step_count."""
    from dataclasses import fields, is_dataclass

    from mindframe import HarnessResult, MindState

    assert is_dataclass(HarnessResult)
    field_names = {f.name for f in fields(HarnessResult)}
    assert field_names == {"final_state", "finish_summary", "step_count"}

    result = HarnessResult(
        final_state=MindState(goal="g", mindstate="m"),
        finish_summary="done",
        step_count=3,
    )
    with pytest.raises(Exception):
        result.step_count = 99  # type: ignore[misc]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_harness.py::test_harness_result_is_frozen_dataclass -v`
Expected: FAIL — `HarnessResult` does not exist.

- [ ] **Step 3: Create `src/mindframe/harness.py` with just `HarnessResult` for now**

```python
"""Outer agent loop: drive Agent → Cortex alternation with persistent state snapshots.

Day-3 design: ``Harness`` wraps an ``Agent`` + ``Cortex`` pair plus a
``StateStore`` and runs the regeneration loop until either the Agent
calls ``finish`` or ``max_turns`` is reached. Initializer is NOT owned
by the harness — the caller runs Initializer separately (or skips it)
and passes ``initial_state`` into ``Harness.run``. This keeps each agent
class independently usable from CLI / scripted / test entry points.

Errors propagate. The library takes no stance on retry: callers wrap
``Harness.run`` in try/except if they want recovery, and the StateStore
is the resumption point — the last persisted row is the most recent
known-good state.
"""

from __future__ import annotations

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
```

- [ ] **Step 4: Add `HarnessResult` to `__init__.py` exports**

Edit `src/mindframe/__init__.py` to add:

```python
from mindframe.harness import HarnessResult
```

and include `"HarnessResult"` in the alphabetised `__all__`. (Leave `Harness` itself out until Task 5.)

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/test_harness.py::test_harness_result_is_frozen_dataclass -v`
Expected: PASS.

---

## Task 5: `Harness` class with `run()` (TDD)

The meat of Day 3. Each scenario is one test. Implementation lands once after all tests are written and failing — that lets the implementation be checked against the whole behavior matrix at once. (TDD-purist version: red-green-refactor each test sequentially. The compromise here is fine because the algorithm is small and self-contained.)

**Files:**
- Modify: `src/mindframe/harness.py`
- Modify: `src/mindframe/__init__.py`
- Test: `tests/test_harness.py`

- [ ] **Step 1: Write all six failing harness tests**

Append to `tests/test_harness.py`:

```python
def test_harness_persists_initial_state_at_step_zero(tmp_path: Any, echo_tool) -> None:
    """Step 0 in StateStore is the initial state, saved before any agent calls."""
    from mindframe import Harness, HarnessResult

    brain = Brain(tmp_path / "brain")
    store = StateStore(tmp_path / "store.db")
    # Agent's first call is finish — no Cortex turn happens, but step 0 still persists.
    stub = StubLLM(
        responses=[
            LLMResponse(
                text="",
                tool_calls=(ToolCall(id="f", name="finish", arguments={"summary": "trivial"}),),
                stop_reason="tool_use",
            )
        ]
    )
    agent = Agent(llm=stub, brain=brain, app_tools=[echo_tool])
    cortex = Cortex(llm=stub, brain=brain)
    harness = Harness(agent=agent, cortex=cortex, store=store, run_id="r1")

    initial = MindState(goal="g", mindstate="initial")
    result = harness.run(initial)

    assert isinstance(result, HarnessResult)
    assert result.step_count == 0
    assert result.finish_summary == "trivial"
    assert result.final_state == initial
    assert store.history("r1") == [(0, initial)]


def test_harness_alternates_agent_and_cortex_with_step_indexed_saves(
    tmp_path: Any, echo_tool
) -> None:
    """Each completed turn = one Agent call + one Cortex call + one save at step N."""
    from mindframe import Harness

    brain = Brain(tmp_path / "brain")
    store = StateStore(tmp_path / "store.db")
    stub = StubLLM(
        responses=[
            # Turn 1 — Agent calls echo
            LLMResponse(
                text="acting 1",
                tool_calls=(ToolCall(id="e1", name="echo", arguments={"text": "a"}),),
                stop_reason="tool_use",
            ),
            # Turn 1 — Cortex submits new mindstate
            LLMResponse(
                text="reflecting 1",
                tool_calls=(
                    ToolCall(
                        id="m1",
                        name="submit_mindstate",
                        arguments={"mindstate": "after turn 1"},
                    ),
                ),
                stop_reason="tool_use",
            ),
            # Turn 2 — Agent calls echo again
            LLMResponse(
                text="acting 2",
                tool_calls=(ToolCall(id="e2", name="echo", arguments={"text": "b"}),),
                stop_reason="tool_use",
            ),
            # Turn 2 — Cortex submits new mindstate
            LLMResponse(
                text="reflecting 2",
                tool_calls=(
                    ToolCall(
                        id="m2",
                        name="submit_mindstate",
                        arguments={"mindstate": "after turn 2"},
                    ),
                ),
                stop_reason="tool_use",
            ),
            # Turn 3 — Agent finishes
            LLMResponse(
                text="done",
                tool_calls=(ToolCall(id="f", name="finish", arguments={"summary": "wrap"}),),
                stop_reason="tool_use",
            ),
        ]
    )
    agent = Agent(llm=stub, brain=brain, app_tools=[echo_tool])
    cortex = Cortex(llm=stub, brain=brain)
    harness = Harness(agent=agent, cortex=cortex, store=store, run_id="r1")

    initial = MindState(goal="g", mindstate="initial")
    result = harness.run(initial)

    assert result.step_count == 2
    assert result.finish_summary == "wrap"
    assert result.final_state == MindState(goal="g", mindstate="after turn 2")

    history = store.history("r1")
    assert history == [
        (0, initial),
        (1, MindState(goal="g", mindstate="after turn 1")),
        (2, MindState(goal="g", mindstate="after turn 2")),
    ]


def test_harness_finish_skips_cortex_for_terminal_turn(tmp_path: Any, echo_tool) -> None:
    """When Agent calls finish, Cortex is NOT invoked for that turn — no new StateStore row."""
    from mindframe import Harness

    brain = Brain(tmp_path / "brain")
    store = StateStore(tmp_path / "store.db")
    stub = StubLLM(
        responses=[
            # Turn 1 — Agent echo
            LLMResponse(
                text="",
                tool_calls=(ToolCall(id="e", name="echo", arguments={"text": "x"}),),
                stop_reason="tool_use",
            ),
            # Turn 1 — Cortex submits
            LLMResponse(
                text="",
                tool_calls=(
                    ToolCall(
                        id="m",
                        name="submit_mindstate",
                        arguments={"mindstate": "post-1"},
                    ),
                ),
                stop_reason="tool_use",
            ),
            # Turn 2 — Agent finishes
            LLMResponse(
                text="",
                tool_calls=(ToolCall(id="f", name="finish", arguments={"summary": "ok"}),),
                stop_reason="tool_use",
            ),
            # Sentinel — if Cortex got called after finish, this would be popped and the
            # earlier responses would have been mis-paired. Including it ensures the test
            # fails noisily if the loop incorrectly runs a Cortex turn after finish.
            LLMResponse(
                text="should_not_be_used",
                tool_calls=(),
                stop_reason="end_turn",
            ),
        ]
    )
    agent = Agent(llm=stub, brain=brain, app_tools=[echo_tool])
    cortex = Cortex(llm=stub, brain=brain)
    harness = Harness(agent=agent, cortex=cortex, store=store, run_id="r1")

    result = harness.run(MindState(goal="g", mindstate="i"))

    assert result.step_count == 1
    assert result.finish_summary == "ok"
    # StateStore has step 0 (initial) and step 1 (post-Cortex from turn 1) — nothing for turn 2.
    assert [step for step, _ in store.history("r1")] == [0, 1]
    # And one scripted response remains unused, confirming Cortex was not called for the finish turn.
    assert len(stub.responses) == 1


def test_harness_max_turns_returns_none_summary(tmp_path: Any, echo_tool) -> None:
    """When max_turns is hit without finish, finish_summary is None and step_count == max_turns."""
    from mindframe import Harness

    brain = Brain(tmp_path / "brain")
    store = StateStore(tmp_path / "store.db")

    # Each turn: Agent echo + Cortex submit. With max_turns=2 we need exactly 4 responses.
    def turn_responses(label: str) -> list[LLMResponse]:
        return [
            LLMResponse(
                text="",
                tool_calls=(ToolCall(id=f"e_{label}", name="echo", arguments={"text": label}),),
                stop_reason="tool_use",
            ),
            LLMResponse(
                text="",
                tool_calls=(
                    ToolCall(
                        id=f"m_{label}",
                        name="submit_mindstate",
                        arguments={"mindstate": f"post-{label}"},
                    ),
                ),
                stop_reason="tool_use",
            ),
        ]

    stub = StubLLM(responses=turn_responses("a") + turn_responses("b"))
    agent = Agent(llm=stub, brain=brain, app_tools=[echo_tool])
    cortex = Cortex(llm=stub, brain=brain)
    harness = Harness(agent=agent, cortex=cortex, store=store, run_id="r1", max_turns=2)

    result = harness.run(MindState(goal="g", mindstate="initial"))

    assert result.finish_summary is None
    assert result.step_count == 2
    assert result.final_state == MindState(goal="g", mindstate="post-b")
    # Steps 0, 1, 2 in StateStore.
    assert [step for step, _ in store.history("r1")] == [0, 1, 2]


def test_harness_propagates_agent_runtime_error(tmp_path: Any, echo_tool) -> None:
    """If Agent.run raises, the exception bubbles out of Harness.run with the StateStore intact."""
    from mindframe import Harness

    brain = Brain(tmp_path / "brain")
    store = StateStore(tmp_path / "store.db")
    # Agent emits no tool calls — raises RuntimeError per Day 2.
    stub = StubLLM(
        responses=[LLMResponse(text="thinking", tool_calls=(), stop_reason="end_turn")]
    )
    agent = Agent(llm=stub, brain=brain, app_tools=[echo_tool])
    cortex = Cortex(llm=stub, brain=brain)
    harness = Harness(agent=agent, cortex=cortex, store=store, run_id="r1")

    initial = MindState(goal="g", mindstate="i")
    with pytest.raises(RuntimeError):
        harness.run(initial)

    # Step 0 was persisted before Agent ran; that's the resumption point.
    assert store.history("r1") == [(0, initial)]


def test_harness_propagates_cortex_runtime_error(tmp_path: Any, echo_tool) -> None:
    """If Cortex.run raises, prior persisted state survives and the error propagates."""
    from mindframe import Harness

    brain = Brain(tmp_path / "brain")
    store = StateStore(tmp_path / "store.db")
    stub = StubLLM(
        responses=[
            # Agent turn 1: echo (succeeds)
            LLMResponse(
                text="",
                tool_calls=(ToolCall(id="e", name="echo", arguments={"text": "x"}),),
                stop_reason="tool_use",
            ),
            # Cortex turn 1: emits no tool calls — raises RuntimeError per Day 2.
            LLMResponse(text="", tool_calls=(), stop_reason="end_turn"),
        ]
    )
    agent = Agent(llm=stub, brain=brain, app_tools=[echo_tool])
    cortex = Cortex(llm=stub, brain=brain)
    harness = Harness(agent=agent, cortex=cortex, store=store, run_id="r1")

    initial = MindState(goal="g", mindstate="i")
    with pytest.raises(RuntimeError):
        harness.run(initial)

    # Step 0 was saved; step 1 was not (Cortex failed before save).
    assert store.history("r1") == [(0, initial)]
```

- [ ] **Step 2: Run tests to verify they all fail**

Run: `uv run pytest tests/test_harness.py -v`
Expected: 6 failures — `Harness` does not exist.

- [ ] **Step 3: Implement `Harness` in `src/mindframe/harness.py`**

Append to `src/mindframe/harness.py` (after the `HarnessResult` definition):

```python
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
    ) -> None:
        self._agent = agent
        self._cortex = cortex
        self._store = store
        self._run_id = run_id
        self._max_turns = max_turns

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

        return HarnessResult(
            final_state=current,
            finish_summary=None,
            step_count=self._max_turns,
        )
```

- [ ] **Step 4: Wire `Harness` into `src/mindframe/__init__.py`**

Update the `mindframe.harness` import line:

```python
from mindframe.harness import Harness, HarnessResult
```

Add `"Harness"` to `__all__` (alphabetised — between `"Cortex"` and `"HarnessResult"`).

Final state of `src/mindframe/__init__.py`:

```python
"""mindframe: state-regeneration agent harness (domain-generic)."""

from mindframe.agents import Agent, AppTool, Cortex, Initializer
from mindframe.brain import Brain
from mindframe.context import RenderContext, state_regeneration_renderer
from mindframe.harness import Harness, HarnessResult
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
    "state_regeneration_renderer",
]
```

- [ ] **Step 5: Run all harness tests to verify they pass**

Run: `uv run pytest tests/test_harness.py -v`
Expected: 7 PASS (the dataclass test from Task 4 + 6 new ones).

- [ ] **Step 6: Run full suite + ruff + mypy**

Run: `uv run pytest -q && uv run ruff check . && uv run mypy --strict src tests`
Expected: ~60 tests pass, ruff clean, mypy clean.

---

## Task 6: Final verification + commit

**Files:** none (read-only verification + git).

- [ ] **Step 1: Confirm all 53 Day-2 tests still pass alongside the new ones**

Run: `uv run pytest tests/test_agents.py -v --tb=short`
Expected: every Day-2 test name passes (renderer-injection tests are net-new; the rest match Day 2 exactly).

Quick count check:
Run: `uv run pytest -q --collect-only | tail -5`
Expected: ~60 tests total (53 Day-2 + 3 renderer + ~7 harness).

- [ ] **Step 2: Domain-leak grep**

Run: `git grep -iE 'pareto|nsga|smote|imbalanced|minority class' -- src/ tests/ docs/superpowers/specs/2026-04-20-harness-and-renderer-design.md docs/superpowers/plans/2026-04-20-harness-and-renderer-day3.md README.md 2>/dev/null; echo "exit=$?"`
Expected: no matches; exit=1 from grep (no hits).

- [ ] **Step 3: Day-1 sanity grep — old AgentState terminology must stay absent**

Run: `git grep -iE 'AgentState|Evidence|agent_state' -- src/ tests/ README.md 2>/dev/null; echo "exit=$?"`
Expected: no matches; exit=1.

- [ ] **Step 4: ruff + mypy --strict**

Run: `uv run ruff check . && uv run mypy --strict src tests`
Expected: `All checks passed!` (ruff) and `Success: no issues found in N source files` (mypy).

- [ ] **Step 5: Full test suite**

Run: `uv run pytest -q`
Expected: all green, ~60 tests in under a few seconds.

- [ ] **Step 6: Inspect the staged diff before committing**

Run: `git status && git diff --stat`
Expected:
- New: `src/mindframe/context.py`, `src/mindframe/harness.py`, `tests/conftest.py`, `tests/test_harness.py`, `docs/superpowers/specs/2026-04-20-harness-and-renderer-design.md`, `docs/superpowers/plans/2026-04-20-harness-and-renderer-day3.md`.
- Modified: `src/mindframe/agents.py`, `src/mindframe/__init__.py`, `tests/test_agents.py`.
- No other files touched.

- [ ] **Step 7: Stage and commit**

```bash
git add \
  src/mindframe/context.py \
  src/mindframe/harness.py \
  src/mindframe/agents.py \
  src/mindframe/__init__.py \
  tests/conftest.py \
  tests/test_harness.py \
  tests/test_agents.py \
  docs/superpowers/specs/2026-04-20-harness-and-renderer-design.md \
  docs/superpowers/plans/2026-04-20-harness-and-renderer-day3.md

git commit -m "$(cat <<'EOF'
Day 3: harness + context renderer

Outer Agent ↔ Cortex loop in src/mindframe/harness.py with per-turn
StateStore snapshots and a HarnessResult outcome dataclass. Agent's
prompt composition is now an injectable Callable[[MindState], str]
(src/mindframe/context.py); the library ships state_regeneration_renderer
as the default. Initializer is intentionally not owned by Harness —
callers wire it themselves.
EOF
)"
```

- [ ] **Step 8: Verify the commit landed cleanly**

Run: `git log --oneline -3 && git status`
Expected: top commit is `Day 3: harness + context renderer`; working tree clean.

---

## Verification (end-to-end)

- 53 Day-2 tests still pass (renderer is opt-in; defaults preserve old behavior).
- New `tests/test_harness.py` covers: step-0 persistence; Agent → Cortex alternation with step-indexed saves; finish skipping Cortex for the terminal turn; max_turns returning `finish_summary=None`; Agent and Cortex RuntimeError propagation without StateStore corruption.
- New tests in `tests/test_agents.py`: default renderer used when no `render_context` passed; default output contains `<goal>` / `<mindstate>` sections; custom renderer overrides cleanly; `_format_state` removed.
- `ruff` clean, `mypy --strict` clean across `src/` and `tests/`.
- Domain-leak grep clean.
- Day-1 `AgentState`/`Evidence` grep clean.
- Single `Day 3: harness + context renderer` commit landed.

---

## Self-review notes

- **Spec coverage:** Renderer-as-callable (Task 2), Agent integration (Task 3), `HarnessResult` (Task 4), `Harness` algorithm + invariants (Task 5), error propagation (Task 5 step 1 — agent + cortex error tests), exports (Tasks 2/4/5), test list from spec § Verification (Task 5 step 1 covers each bullet). Out-of-scope items (Initializer-in-Harness, LLM client, baseline, logging, resume API) are not in any task — correct.
- **Placeholder scan:** every code step contains the actual code; every command shows the exact invocation; no "TBD" / "implement later" / "similar to Task N" patterns.
- **Type consistency:** `RenderContext` is `Callable[[MindState], str]` everywhere it appears (context.py definition + agents.py kwarg annotation). `Harness.__init__` and `Harness.run` signatures match the spec. `HarnessResult` field names (`final_state`, `finish_summary`, `step_count`) match across the dataclass, the construction calls in `run`, and the test assertions.
