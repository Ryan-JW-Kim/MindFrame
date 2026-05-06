# Day 8 — Run-comparison orchestrator (mindframe) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Land Day 8 of the 14-day mindframe build: a single `run_comparison(...)` function that drives mindframe and baseline back-to-back on the same initial state, with both runs wired into one shared `TrajectoryLogger`. After this commit, "given a goal, here's the head-to-head" is one function call.

**Architecture:** New module `src/mindframe/orchestration.py` with a `RunComparison` frozen dataclass and a `run_comparison(...)` free function. Function constructs Agent + Cortex (mindframe) and BaselineHarness (baseline) with `LoggingLLMClient` wrappings keyed by derived run_ids, runs mindframe first then baseline, calls `compare_runs` for the analytics dict, and returns the `RunComparison`. Errors propagate; mindframe-first ordering means a failing mindframe path doesn't burn baseline tokens.

**Tech Stack:** Python 3.11. No new deps.

**Standing constraints:**
- Single `Day 8: run-comparison orchestrator` commit at the end.
- Domain-generic — no `pareto`/`nsga`/`smote`/`imbalanced`/`minority class` in any file.
- `MindState{goal, mindstate}` schema v1 stays frozen.
- All 116 Day-7 tests must still pass unchanged (115 pass + 1 skipped).
- `ruff` clean (line length 100), `mypy --strict src tests` clean across 25 source files.
- 122 collected (121 pass + 1 skip).

---

## File Structure

**New:**
- `src/mindframe/orchestration.py` — `RunComparison` dataclass + `run_comparison` function.
- `tests/test_orchestration.py` — six tests.

**Modified:**
- `src/mindframe/__init__.py` — export `RunComparison` and `run_comparison`.

**Unchanged:**
- `src/mindframe/agents.py`, `analytics.py`, `baseline.py`, `brain.py`, `context.py`, `harness.py`, `llm.py`, `logging.py`, `persistence.py`, `state.py`, `tools.py`, `types.py`.

---

## Task 1: `RunComparison` dataclass + `run_comparison` skeleton (TDD)

**Files:**
- Create: `src/mindframe/orchestration.py`
- Create: `tests/test_orchestration.py`
- Modify: `src/mindframe/__init__.py`

- [ ] **Step 1: Create `tests/test_orchestration.py` with the dataclass and basic-run tests**

```python
"""Tests for the Day-8 run-comparison orchestrator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.conftest import StubLLM

from mindframe import (
    Brain,
    LLMResponse,
    MindState,
    StateStore,
    ToolCall,
    TrajectoryLogger,
)
from mindframe.agents import AppTool


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


def _echo_tool() -> AppTool:
    """Local AppTool builder; matches the helper used in test_baseline.py."""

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


def _finish_response(summary: str = "ok") -> LLMResponse:
    return LLMResponse(
        text="",
        tool_calls=(ToolCall(id="f", name="finish", arguments={"summary": summary}),),
        stop_reason="tool_use",
    )


# ------------------------------------------------------------------
# RunComparison dataclass shape
# ------------------------------------------------------------------


def test_run_comparison_is_frozen_dataclass(tmp_path: Path) -> None:
    """RunComparison is a frozen dataclass with mindframe, baseline, comparison fields."""
    from dataclasses import fields, is_dataclass

    from mindframe import RunComparison

    assert is_dataclass(RunComparison)
    field_names = {f.name for f in fields(RunComparison)}
    assert field_names == {"mindframe", "baseline", "comparison"}


def test_run_comparison_returns_both_results_and_comparison(tmp_path: Path) -> None:
    """Both runs finish on first turn; verify both results and the comparison dict."""
    from mindframe import RunComparison, run_comparison

    brain = Brain(tmp_path / "brain")
    store = StateStore(tmp_path / "store.db")
    logger = TrajectoryLogger(tmp_path / "trajectory.duckdb")
    # Mindframe path: Agent finishes on first call (no Cortex turn happens).
    # Baseline path: Agent finishes on first call.
    stub = StubLLM(responses=[_finish_response("mf-done"), _finish_response("bl-done")])

    result = run_comparison(
        MindState(goal="g", mindstate=""),
        llm=stub, brain=brain, app_tools=[_echo_tool()],
        store=store, logger=logger, run_id="rid",
    )
    logger.close()

    assert isinstance(result, RunComparison)
    assert result.mindframe.finish_summary == "mf-done"
    assert result.baseline.finish_summary == "bl-done"
    assert set(result.comparison.keys()) == {"a", "b", "deltas"}
    assert result.comparison["a"]["run_id"] == "rid-mindframe"
    assert result.comparison["b"]["run_id"] == "rid-baseline"
```

- [ ] **Step 2: Run, confirm both fail with `ImportError: cannot import name 'RunComparison' / 'run_comparison'`**

Run: `uv run pytest tests/test_orchestration.py -v`

- [ ] **Step 3: Create `src/mindframe/orchestration.py`**

```python
"""Run-comparison orchestrator: drive mindframe and baseline back-to-back.

Day-8 design: one ``run_comparison(...)`` function constructs Agent +
Cortex (for mindframe) and BaselineHarness (for baseline) with logging
LLM clients wired into a shared ``TrajectoryLogger``. Mindframe runs
first; if it raises, baseline does not run. After both runs succeed,
calls ``compare_runs`` to produce the head-to-head analytics dict.

The orchestrator does not own the logger or state store — the caller
passes them in and is responsible for their lifecycle. The same ``llm``
instance is wrapped multiple times (once per ``(run_id, agent_role)``
combination) by ``LoggingLLMClient``; calls are sequential through the
harness loops, so the wrappings do not contend.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from mindframe.agents import Agent, AppTool, Cortex
from mindframe.analytics import compare_runs
from mindframe.baseline import BaselineHarness, BaselineResult
from mindframe.brain import Brain
from mindframe.harness import Harness, HarnessResult
from mindframe.logging import LoggingLLMClient, TrajectoryLogger
from mindframe.persistence import StateStore
from mindframe.state import MindState
from mindframe.types import LLMClient


@dataclass(frozen=True)
class RunComparison:
    """Outcome of one ``run_comparison`` invocation.

    ``mindframe`` is the ``HarnessResult`` from the state-regeneration
    side. ``baseline`` is the ``BaselineResult`` from the
    conversation-history side. ``comparison`` is the
    ``compare_runs(logger, "{run_id}-mindframe", "{run_id}-baseline")``
    dict — caller can pull totals, deltas, or per-role breakdowns from
    here without re-querying the logger.
    """

    mindframe: HarnessResult
    baseline: BaselineResult
    comparison: dict[str, Any]


def run_comparison(
    initial_state: MindState,
    *,
    llm: LLMClient,
    brain: Brain,
    app_tools: list[AppTool],
    store: StateStore,
    logger: TrajectoryLogger,
    run_id: str,
    domain_addendum: str = "",
    max_turns: int = 50,
    max_agent_steps: int = 10,
    max_cortex_steps: int = 15,
) -> RunComparison:
    """Drive mindframe then baseline on ``initial_state``; return both results + comparison.

    The ``run_id`` kwarg is used as a base; the per-side run_ids written
    to the logger are ``f"{run_id}-mindframe"`` and ``f"{run_id}-baseline"``.

    Mindframe runs first. If it raises, baseline does NOT run — the
    error propagates, and whatever rows landed in the logger before the
    error are preserved.

    The ``store`` is used only by the mindframe path (per-turn
    ``MindState`` snapshots); baseline keeps its trajectory in memory.
    """
    mindframe_run_id = f"{run_id}-mindframe"
    baseline_run_id = f"{run_id}-baseline"

    mf_agent_llm = LoggingLLMClient(
        inner=llm, sink=logger, run_id=mindframe_run_id, agent_role="agent",
    )
    mf_cortex_llm = LoggingLLMClient(
        inner=llm, sink=logger, run_id=mindframe_run_id, agent_role="cortex",
    )
    agent = Agent(
        llm=mf_agent_llm, brain=brain, app_tools=app_tools, max_steps=max_agent_steps,
    )
    cortex = Cortex(
        llm=mf_cortex_llm, brain=brain,
        domain_addendum=domain_addendum, max_steps=max_cortex_steps,
    )

    def _mf_on_turn_complete() -> None:
        mf_agent_llm.bump_turn()
        mf_cortex_llm.bump_turn()

    harness = Harness(
        agent=agent, cortex=cortex, store=store, run_id=mindframe_run_id,
        max_turns=max_turns, on_turn_complete=_mf_on_turn_complete,
    )
    mf_result = harness.run(initial_state)

    bl_agent_llm = LoggingLLMClient(
        inner=llm, sink=logger, run_id=baseline_run_id, agent_role="agent",
    )
    baseline = BaselineHarness(
        llm=bl_agent_llm, brain=brain, app_tools=app_tools,
        max_turns=max_turns, max_agent_steps=max_agent_steps,
        on_turn_complete=bl_agent_llm.bump_turn,
    )
    bl_result = baseline.run(initial_state)

    comparison_dict = compare_runs(logger, mindframe_run_id, baseline_run_id)

    return RunComparison(
        mindframe=mf_result, baseline=bl_result, comparison=comparison_dict,
    )
```

- [ ] **Step 4: Update `src/mindframe/__init__.py`**

Final state:

```python
"""mindframe: state-regeneration agent harness (domain-generic)."""

from mindframe.agents import Agent, AppTool, Cortex, Initializer
from mindframe.analytics import compare_runs, load_calls, summarize_run
from mindframe.baseline import BaselineHarness, BaselineResult, make_trajectory_renderer
from mindframe.brain import Brain
from mindframe.context import RenderContext, state_regeneration_renderer
from mindframe.harness import Harness, HarnessResult
from mindframe.llm import AnthropicLLMClient
from mindframe.logging import LoggingLLMClient, TrajectoryLogger
from mindframe.orchestration import RunComparison, run_comparison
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
    "LoggingLLMClient",
    "MindState",
    "RenderContext",
    "RunComparison",
    "StateStore",
    "ToolCall",
    "TrajectoryLogger",
    "compare_runs",
    "load_calls",
    "make_trajectory_renderer",
    "run_comparison",
    "state_regeneration_renderer",
    "summarize_run",
]
```

- [ ] **Step 5: Run, confirm 2 PASS; full suite + ruff + mypy clean**

Run: `uv run pytest -q && uv run ruff check . && uv run mypy --strict src tests`
Expected: 118 collected (116 prior + 2 new = 118; 117 pass + 1 skip).

---

## Task 2: Remaining four orchestration tests (TDD)

These tests verify the harder invariants: derived run_ids in the logger, mindframe-first ordering with error propagation, baseline error propagation, role recording, and `domain_addendum` threading.

**Files:**
- Modify: `tests/test_orchestration.py` (append four tests)

- [ ] **Step 1: Append the four tests**

```python
def test_run_comparison_uses_derived_run_ids(tmp_path: Path) -> None:
    """The logger gets rows tagged with `{run_id}-mindframe` and `{run_id}-baseline`,
    not the bare run_id."""
    from mindframe import load_calls, run_comparison

    brain = Brain(tmp_path / "brain")
    store = StateStore(tmp_path / "store.db")
    logger = TrajectoryLogger(tmp_path / "trajectory.duckdb")
    stub = StubLLM(responses=[_finish_response("mf"), _finish_response("bl")])

    run_comparison(
        MindState(goal="g", mindstate=""),
        llm=stub, brain=brain, app_tools=[_echo_tool()],
        store=store, logger=logger, run_id="rid",
    )
    logger.close()

    assert len(load_calls(logger, "rid-mindframe")) == 1
    assert len(load_calls(logger, "rid-baseline")) == 1
    assert load_calls(logger, "rid") == []  # bare base id has no rows


def test_run_comparison_runs_mindframe_first(tmp_path: Path) -> None:
    """Mindframe error stops the orchestrator before baseline runs.

    Setup: 1 LLM response total. Mindframe's Agent gets it (text-only response with no
    tool calls → Agent raises RuntimeError). Baseline never gets to consume any responses.
    If baseline had run, it would have raised an `AssertionError: ran out of scripted
    responses` — but we get a RuntimeError from Agent's no-tool-calls branch instead,
    proving baseline didn't run.
    """
    from mindframe import run_comparison

    brain = Brain(tmp_path / "brain")
    store = StateStore(tmp_path / "store.db")
    logger = TrajectoryLogger(tmp_path / "trajectory.duckdb")
    stub = StubLLM(
        responses=[LLMResponse(text="thinking", tool_calls=(), stop_reason="end_turn")]
    )

    with pytest.raises(RuntimeError):
        run_comparison(
            MindState(goal="g", mindstate=""),
            llm=stub, brain=brain, app_tools=[_echo_tool()],
            store=store, logger=logger, run_id="rid",
        )
    logger.close()

    # Confirm baseline never ran: zero stub responses were consumed beyond the first one.
    # The original list had 1 response; after the failed mindframe call it's empty.
    assert len(stub.responses) == 0


def test_run_comparison_propagates_baseline_error(tmp_path: Path) -> None:
    """Mindframe finishes; baseline's first call has no tool calls → RuntimeError.
    Confirm the orchestrator raises and the mindframe state is fully persisted."""
    from mindframe import run_comparison

    brain = Brain(tmp_path / "brain")
    store = StateStore(tmp_path / "store.db")
    logger = TrajectoryLogger(tmp_path / "trajectory.duckdb")
    stub = StubLLM(
        responses=[
            _finish_response("mf-done"),  # mindframe Agent finishes first turn.
            LLMResponse(text="thinking", tool_calls=(), stop_reason="end_turn"),  # baseline boom.
        ]
    )

    with pytest.raises(RuntimeError):
        run_comparison(
            MindState(goal="g", mindstate=""),
            llm=stub, brain=brain, app_tools=[_echo_tool()],
            store=store, logger=logger, run_id="rid",
        )
    logger.close()

    # Mindframe persisted its initial state at step 0.
    history = store.history("rid-mindframe")
    assert len(history) == 1
    assert history[0][0] == 0


def test_run_comparison_logs_correct_agent_roles(tmp_path: Path) -> None:
    """Mindframe one-turn-then-finish run produces both 'agent' and 'cortex' rows;
    baseline produces only 'agent' rows."""
    from mindframe import run_comparison, summarize_run

    brain = Brain(tmp_path / "brain")
    store = StateStore(tmp_path / "store.db")
    logger = TrajectoryLogger(tmp_path / "trajectory.duckdb")
    stub = StubLLM(
        responses=[
            # Mindframe turn 1: Agent echo
            LLMResponse(
                text="",
                tool_calls=(ToolCall(id="e1", name="echo", arguments={"text": "a"}),),
                stop_reason="tool_use",
            ),
            # Mindframe turn 1: Cortex submits
            LLMResponse(
                text="",
                tool_calls=(
                    ToolCall(id="m1", name="submit_mindstate",
                             arguments={"mindstate": "post-1"}),
                ),
                stop_reason="tool_use",
            ),
            # Mindframe turn 2: Agent finishes
            _finish_response("mf-done"),
            # Baseline: Agent finishes immediately
            _finish_response("bl-done"),
        ]
    )

    run_comparison(
        MindState(goal="g", mindstate=""),
        llm=stub, brain=brain, app_tools=[_echo_tool()],
        store=store, logger=logger, run_id="rid",
    )
    logger.close()

    mf_summary = summarize_run(logger, "rid-mindframe")
    bl_summary = summarize_run(logger, "rid-baseline")

    assert set(mf_summary["by_role"].keys()) == {"agent", "cortex"}
    assert set(bl_summary["by_role"].keys()) == {"agent"}


def test_run_comparison_threads_domain_addendum_to_cortex(tmp_path: Path) -> None:
    """domain_addendum lands in Cortex's system prompt; not in Agent's or Baseline's."""
    from mindframe import run_comparison

    brain = Brain(tmp_path / "brain")
    store = StateStore(tmp_path / "store.db")
    logger = TrajectoryLogger(tmp_path / "trajectory.duckdb")
    stub = StubLLM(
        responses=[
            # Mindframe turn 1: Agent echo
            LLMResponse(
                text="",
                tool_calls=(ToolCall(id="e1", name="echo", arguments={"text": "a"}),),
                stop_reason="tool_use",
            ),
            # Mindframe turn 1: Cortex submits
            LLMResponse(
                text="",
                tool_calls=(
                    ToolCall(id="m1", name="submit_mindstate",
                             arguments={"mindstate": "post-1"}),
                ),
                stop_reason="tool_use",
            ),
            # Mindframe turn 2: finish
            _finish_response("mf-done"),
            # Baseline: finish immediately
            _finish_response("bl-done"),
        ]
    )

    run_comparison(
        MindState(goal="g", mindstate=""),
        llm=stub, brain=brain, app_tools=[_echo_tool()],
        store=store, logger=logger, run_id="rid",
        domain_addendum="DOMAIN_MARKER",
    )
    logger.close()

    # Inspect captured system strings in stub.calls.
    # Order: [agent_call_1, cortex_call_1, agent_call_2 (finish), baseline_call_1 (finish)]
    systems = [call["system"] for call in stub.calls]
    assert "DOMAIN_MARKER" not in systems[0]   # Agent turn 1
    assert "DOMAIN_MARKER" in systems[1]       # Cortex turn 1
    assert "DOMAIN_MARKER" not in systems[2]   # Agent turn 2 (finish)
    assert "DOMAIN_MARKER" not in systems[3]   # Baseline call
```

- [ ] **Step 2: Run, confirm all four pass**

Run: `uv run pytest tests/test_orchestration.py -v`
Expected: 6 PASS.

- [ ] **Step 3: Run full suite + ruff + mypy**

Run: `uv run pytest -q && uv run ruff check . && uv run mypy --strict src tests`
Expected: clean. 122 collected (121 pass + 1 skip).

---

## Task 3: Final verification + single Day-8 commit

**Files:** none (read-only verification + git).

- [ ] **Step 1: Confirm test count + clean ruff/mypy**

Run:
```
uv run pytest -q && uv run ruff check . && uv run mypy --strict src tests
```
Expected: 121 passed + 1 skipped (or 122 passed if `ANTHROPIC_API_KEY` is set); ruff clean; mypy clean (25 source files).

- [ ] **Step 2: Domain-leak grep**

Run: `git grep -iE 'pareto|nsga|smote|imbalanced|minority class' -- src/ tests/ docs/superpowers/specs/2026-04-25-run-comparison-orchestrator-design.md docs/superpowers/plans/2026-04-25-run-comparison-orchestrator-day8.md README.md 2>&1; echo "exit=$?"`
Expected: no matches; `exit=1`.

- [ ] **Step 3: Stage and commit**

```bash
git add \
  src/mindframe/orchestration.py \
  src/mindframe/__init__.py \
  tests/test_orchestration.py \
  docs/superpowers/specs/2026-04-25-run-comparison-orchestrator-design.md \
  docs/superpowers/plans/2026-04-25-run-comparison-orchestrator-day8.md

git commit -m "$(cat <<'EOF'
Day 8: run-comparison orchestrator

run_comparison in src/mindframe/orchestration.py drives mindframe and
baseline back-to-back on the same initial state with both runs wired
into one shared TrajectoryLogger, then calls compare_runs to produce
the head-to-head analytics dict. Returns a RunComparison frozen
dataclass holding mindframe HarnessResult, baseline BaselineResult,
and the comparison dict.

The orchestrator wraps the same LLMClient three times (agent + cortex
for mindframe, agent for baseline) with derived run_ids. Mindframe
runs first; if it fails, baseline does not run. Errors propagate;
caller owns logger and store lifecycles. After this commit, the
library answers "is mindframe cheaper / faster / more cached than
baseline on this goal?" in one function call.
EOF
)"
```

- [ ] **Step 4: Verify the commit landed cleanly**

Run: `git log --oneline -8 && git status`
Expected: top commit is `Day 8: run-comparison orchestrator`; working tree clean.

---

## Self-review notes

- **Spec coverage:** `RunComparison` dataclass (Task 1), `run_comparison` algorithm (Task 1), derived run_ids (Task 2), mindframe-first ordering (Task 2), baseline error propagation (Task 2), role recording (Task 2), `domain_addendum` threading (Task 2), exports (Task 1).
- **Placeholder scan:** every code step has actual code; every command shows the exact invocation; no "TBD" / "implement later" patterns.
- **Type consistency:** `RunComparison` field names (`mindframe`, `baseline`, `comparison`) match across the dataclass definition (Task 1) and the test assertions (Task 1, Task 2). The `run_id` derivation pattern (`f"{run_id}-mindframe"`, `f"{run_id}-baseline"`) is consistent across the function body (Task 1) and the tests (Task 2). `domain_addendum` is a kwarg on `run_comparison` (Task 1) and threaded into `Cortex.__init__` only — verified by Task 2's domain-marker test.
