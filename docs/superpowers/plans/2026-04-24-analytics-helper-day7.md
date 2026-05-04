# Day 7 — Analytics helper (mindframe) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Land Day 7 of the 14-day mindframe build: three free functions (`summarize_run`, `compare_runs`, `load_calls`) that read from a Day-6 `TrajectoryLogger` duckdb file and return Python data structures suitable for ad-hoc analysis and head-to-head run comparison. After this commit a caller can answer "is mindframe cheaper / faster / more cached than baseline?" with one function call.

**Architecture:** One new module `src/mindframe/analytics.py` with three public free functions plus a private `_open_read_only` helper. Functions take a `TrajectoryLogger` instance, read its `_path`, and open their own fresh read-only duckdb connection per call (decoupled from the writer's connection state). `summarize_run` uses a single SQL with `GROUP BY GROUPING SETS ((), (agent_role))` to produce totals + per-role breakdown in one pass; `compare_runs` calls it twice and computes `b - a` deltas; `load_calls` returns plain dicts with the three JSON columns deserialized.

**Tech Stack:** Python 3.11, duckdb (already in deps), pytest. No new deps.

**Standing constraints:**
- Single `Day 7: analytics helper` commit at the end.
- Domain-generic — no `pareto`/`nsga`/`smote`/`imbalanced`/`minority class` in any file.
- `MindState{goal, mindstate}` schema v1 stays frozen.
- No new dependencies beyond the locked set.
- All 104 Day-6 tests must still pass unchanged (103 pass + 1 skipped).
- `ruff` clean (line length 100), `mypy --strict src tests` clean across 23 source files.
- 115 collected (114 pass + 1 skip).
- Domain-leak grep clean.

---

## File Structure

**New:**
- `src/mindframe/analytics.py` — three public free functions (`summarize_run`, `compare_runs`, `load_calls`) plus private helpers (`_open_read_only`, `_compute_deltas`, derived-field calculators). Single responsibility: read-only analytics over the duckdb trajectory file.
- `tests/test_analytics.py` — eleven tests covering empty runs, totals, derived fields, NULL coalescing, role filtering, and JSON deserialization.

**Modified:**
- `src/mindframe/__init__.py` — export `summarize_run`, `compare_runs`, `load_calls`.

**Unchanged:**
- `src/mindframe/agents.py`, `baseline.py`, `brain.py`, `context.py`, `harness.py`, `llm.py`, `logging.py`, `persistence.py`, `state.py`, `tools.py`, `types.py`.
- `tests/conftest.py`, `tests/test_agents.py`, `tests/test_baseline.py`, `tests/test_brain.py`, `tests/test_harness.py`, `tests/test_llm.py`, `tests/test_logging.py`, `tests/test_smoke.py`.

---

## Task 1: `_open_read_only` + `summarize_run` empty-run case (TDD)

Lay down the read-only connection helper and the simplest summary case (no rows for the run_id).

**Files:**
- Create: `src/mindframe/analytics.py`
- Create: `tests/test_analytics.py`
- Modify: `src/mindframe/__init__.py`

- [ ] **Step 1: Create `tests/test_analytics.py` with the empty-run test**

```python
"""Tests for the Day-7 analytics helpers (summarize_run, compare_runs, load_calls)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from mindframe import LLMResponse, ToolCall, TrajectoryLogger


# ------------------------------------------------------------------
# Test helpers
# ------------------------------------------------------------------


def _record(
    logger: TrajectoryLogger,
    *,
    run_id: str = "r1",
    agent_role: str = "agent",
    turn_index: int = 0,
    step_index: int = 0,
    system: str = "sys",
    messages: list[dict[str, Any]] | None = None,
    tools: list[dict[str, Any]] | None = None,
    response_text: str = "",
    tool_calls: tuple[ToolCall, ...] = (),
    stop_reason: str = "end_turn",
    usage: dict[str, Any] | None = None,
    latency_ms: int = 100,
) -> None:
    """Write one row to the logger via record_call. Defaults are minimal but valid."""
    logger.record_call(
        run_id=run_id,
        agent_role=agent_role,
        turn_index=turn_index,
        step_index=step_index,
        system=system,
        messages=messages if messages is not None else [{"role": "user", "content": "x"}],
        tools=tools if tools is not None else [],
        response=LLMResponse(text=response_text, tool_calls=tool_calls, stop_reason=stop_reason),
        usage=usage,
        latency_ms=latency_ms,
    )


# ------------------------------------------------------------------
# summarize_run — empty run
# ------------------------------------------------------------------


def test_summarize_empty_run_returns_zeros_and_nones(tmp_path: Path) -> None:
    """summarize_run on a run_id with no rows returns zero totals, None ratios, empty by_role."""
    from mindframe import summarize_run

    db_path = tmp_path / "trajectory.duckdb"
    logger = TrajectoryLogger(db_path)
    logger.close()

    summary = summarize_run(logger, "nonexistent")

    assert summary == {
        "run_id": "nonexistent",
        "total_calls": 0,
        "total_latency_ms": 0,
        "mean_latency_ms": None,
        "total_input_tokens": 0,
        "total_output_tokens": 0,
        "total_cache_creation_input_tokens": 0,
        "total_cache_read_input_tokens": 0,
        "cache_hit_ratio": None,
        "by_role": {},
    }
```

- [ ] **Step 2: Run the test, confirm it fails with `ImportError: cannot import name 'summarize_run' from 'mindframe'`**

Run: `uv run pytest tests/test_analytics.py -v`
Expected: 1 failure with import error.

- [ ] **Step 3: Create `src/mindframe/analytics.py` with `_open_read_only` and `summarize_run`**

```python
"""Day-7 analytics helpers for the trajectory logging duckdb file.

Three public free functions read from a ``TrajectoryLogger`` and return
plain Python data structures suitable for ad-hoc analysis and
head-to-head run comparison. None of them mutate the database; each
opens its own fresh read-only duckdb connection per call so analytics
is decoupled from the writer's connection state and works whether the
logger is open or closed.

``summarize_run`` aggregates totals and per-role breakdowns in a single
SQL pass via ``GROUP BY GROUPING SETS ((), (agent_role))``.
``compare_runs`` calls ``summarize_run`` twice and computes ``b - a``
deltas. ``load_calls`` returns one dict per row with the three JSON
columns deserialized; an optional ``agent_role`` filter narrows the
result.
"""

from __future__ import annotations

import json
from typing import Any

import duckdb

from mindframe.logging import TrajectoryLogger


def _open_read_only(logger: TrajectoryLogger) -> duckdb.DuckDBPyConnection:
    """Open a fresh read-only duckdb connection on the logger's path.

    Caller is responsible for closing the connection.
    """
    return duckdb.connect(str(logger._path), read_only=True)


def _mean_latency(total_latency_ms: int, calls: int) -> float | None:
    """``total / calls`` or ``None`` when ``calls == 0``."""
    if calls == 0:
        return None
    return total_latency_ms / calls


def _cache_hit_ratio(cache_read: int, cache_creation: int) -> float | None:
    """``cache_read / (cache_read + cache_creation)`` or ``None`` when the sum is 0."""
    denom = cache_read + cache_creation
    if denom == 0:
        return None
    return cache_read / denom


def _scope_block(
    *,
    calls: int,
    total_latency_ms: int,
    input_tokens: int,
    output_tokens: int,
    cache_creation: int,
    cache_read: int,
) -> dict[str, Any]:
    """Per-role block: token totals, latency totals, derived ratios."""
    return {
        "calls": calls,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_creation_input_tokens": cache_creation,
        "cache_read_input_tokens": cache_read,
        "total_latency_ms": total_latency_ms,
        "mean_latency_ms": _mean_latency(total_latency_ms, calls),
        "cache_hit_ratio": _cache_hit_ratio(cache_read, cache_creation),
    }


_SUMMARIZE_SQL = """
SELECT
    agent_role,
    COUNT(*)                                                  AS calls,
    COALESCE(SUM(latency_ms), 0)                              AS total_latency_ms,
    COALESCE(SUM(input_tokens), 0)                            AS input_tokens,
    COALESCE(SUM(output_tokens), 0)                           AS output_tokens,
    COALESCE(SUM(cache_creation_input_tokens), 0)             AS cache_creation,
    COALESCE(SUM(cache_read_input_tokens), 0)                 AS cache_read
FROM llm_calls
WHERE run_id = ?
GROUP BY GROUPING SETS ((), (agent_role))
"""


def summarize_run(logger: TrajectoryLogger, run_id: str) -> dict[str, Any]:
    """Per-run aggregations: totals, derived ratios, per-role breakdown.

    Returns a dict with run-level totals (``total_calls``,
    ``total_latency_ms``, ``mean_latency_ms``, four token totals,
    ``cache_hit_ratio``) plus a ``by_role`` mapping populated only for
    roles present in the run.

    Edge cases:
    - Run with no rows: every total is ``0``, ratios are ``None``,
      ``by_role`` is empty.
    - All-NULL token columns (e.g., ``StubLLM`` inner): token totals
      coalesce to ``0`` and ``cache_hit_ratio`` is ``None``.
    """
    conn = _open_read_only(logger)
    try:
        rows = conn.execute(_SUMMARIZE_SQL, [run_id]).fetchall()
    finally:
        conn.close()

    total_calls = 0
    total_latency_ms = 0
    total_input = 0
    total_output = 0
    total_cache_creation = 0
    total_cache_read = 0
    by_role: dict[str, dict[str, Any]] = {}

    for row in rows:
        (role, calls, latency, input_t, output_t, cache_creation, cache_read) = row
        if role is None:
            total_calls = calls
            total_latency_ms = latency
            total_input = input_t
            total_output = output_t
            total_cache_creation = cache_creation
            total_cache_read = cache_read
        else:
            by_role[role] = _scope_block(
                calls=calls,
                total_latency_ms=latency,
                input_tokens=input_t,
                output_tokens=output_t,
                cache_creation=cache_creation,
                cache_read=cache_read,
            )

    return {
        "run_id": run_id,
        "total_calls": total_calls,
        "total_latency_ms": total_latency_ms,
        "mean_latency_ms": _mean_latency(total_latency_ms, total_calls),
        "total_input_tokens": total_input,
        "total_output_tokens": total_output,
        "total_cache_creation_input_tokens": total_cache_creation,
        "total_cache_read_input_tokens": total_cache_read,
        "cache_hit_ratio": _cache_hit_ratio(total_cache_read, total_cache_creation),
        "by_role": by_role,
    }
```

- [ ] **Step 4: Update `src/mindframe/__init__.py` to export `summarize_run`**

Replace the `from mindframe.logging import ...` line with the new structure that adds an analytics import:

```python
"""mindframe: state-regeneration agent harness (domain-generic)."""

from mindframe.agents import Agent, AppTool, Cortex, Initializer
from mindframe.analytics import summarize_run
from mindframe.baseline import BaselineHarness, BaselineResult, make_trajectory_renderer
from mindframe.brain import Brain
from mindframe.context import RenderContext, state_regeneration_renderer
from mindframe.harness import Harness, HarnessResult
from mindframe.llm import AnthropicLLMClient
from mindframe.logging import LoggingLLMClient, TrajectoryLogger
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
    "StateStore",
    "ToolCall",
    "TrajectoryLogger",
    "make_trajectory_renderer",
    "state_regeneration_renderer",
    "summarize_run",
]
```

(`compare_runs` and `load_calls` are added by Tasks 2 and 3 — leave them out for now so this task's tests stay green without forward references.)

- [ ] **Step 5: Run the test, confirm it passes**

Run: `uv run pytest tests/test_analytics.py -v`
Expected: 1 PASS.

- [ ] **Step 6: Run full suite + ruff + mypy**

Run: `uv run pytest -q && uv run ruff check . && uv run mypy --strict src tests`
Expected: clean. 105 collected (104 prior + 1 new = 105).

---

## Task 2: `summarize_run` totals + derived fields + role breakdown (TDD)

Now exercise the code path with actual rows: totals, derived ratios, NULL coalescing, role filtering.

**Files:**
- Modify: `tests/test_analytics.py` (append six tests)

- [ ] **Step 1: Append the six tests to `tests/test_analytics.py`**

```python
# ------------------------------------------------------------------
# summarize_run — populated runs
# ------------------------------------------------------------------


def test_summarize_run_totals_match_hand_computed(tmp_path: Path) -> None:
    """Three rows with known token / latency values; verify each total equals the hand sum."""
    from mindframe import summarize_run

    db_path = tmp_path / "trajectory.duckdb"
    logger = TrajectoryLogger(db_path)
    _record(
        logger, run_id="r1", agent_role="agent", turn_index=0, step_index=0,
        latency_ms=100,
        usage={"input_tokens": 10, "output_tokens": 5,
               "cache_creation_input_tokens": 2, "cache_read_input_tokens": 1},
    )
    _record(
        logger, run_id="r1", agent_role="agent", turn_index=0, step_index=1,
        latency_ms=200,
        usage={"input_tokens": 20, "output_tokens": 8,
               "cache_creation_input_tokens": 4, "cache_read_input_tokens": 3},
    )
    _record(
        logger, run_id="r1", agent_role="cortex", turn_index=0, step_index=0,
        latency_ms=300,
        usage={"input_tokens": 30, "output_tokens": 12,
               "cache_creation_input_tokens": 6, "cache_read_input_tokens": 5},
    )
    logger.close()

    summary = summarize_run(logger, "r1")

    assert summary["total_calls"] == 3
    assert summary["total_latency_ms"] == 600
    assert summary["total_input_tokens"] == 60
    assert summary["total_output_tokens"] == 25
    assert summary["total_cache_creation_input_tokens"] == 12
    assert summary["total_cache_read_input_tokens"] == 9


def test_summarize_run_mean_latency_ms_computed(tmp_path: Path) -> None:
    """Three rows with latencies [100, 200, 300] → total=600, mean=200.0."""
    from mindframe import summarize_run

    db_path = tmp_path / "trajectory.duckdb"
    logger = TrajectoryLogger(db_path)
    _record(logger, run_id="r1", turn_index=0, step_index=0, latency_ms=100)
    _record(logger, run_id="r1", turn_index=0, step_index=1, latency_ms=200)
    _record(logger, run_id="r1", turn_index=0, step_index=2, latency_ms=300)
    logger.close()

    summary = summarize_run(logger, "r1")
    assert summary["total_latency_ms"] == 600
    assert summary["mean_latency_ms"] == 200.0


def test_summarize_run_cache_hit_ratio_computed(tmp_path: Path) -> None:
    """cache_creation=100, cache_read=300 → ratio = 0.75."""
    from mindframe import summarize_run

    db_path = tmp_path / "trajectory.duckdb"
    logger = TrajectoryLogger(db_path)
    _record(
        logger, run_id="r1", turn_index=0, step_index=0,
        usage={"input_tokens": 0, "output_tokens": 0,
               "cache_creation_input_tokens": 100, "cache_read_input_tokens": 300},
    )
    logger.close()

    summary = summarize_run(logger, "r1")
    assert summary["cache_hit_ratio"] == 0.75


def test_summarize_run_cache_hit_ratio_none_when_both_zero(tmp_path: Path) -> None:
    """All-NULL token columns (StubLLM-style) → cache_hit_ratio is None."""
    from mindframe import summarize_run

    db_path = tmp_path / "trajectory.duckdb"
    logger = TrajectoryLogger(db_path)
    # No usage dict → token columns are NULL.
    _record(logger, run_id="r1", turn_index=0, step_index=0)
    _record(logger, run_id="r1", turn_index=0, step_index=1)
    logger.close()

    summary = summarize_run(logger, "r1")
    assert summary["cache_hit_ratio"] is None


def test_summarize_run_token_nulls_coalesce_to_zero(tmp_path: Path) -> None:
    """Three rows with NULL token columns → totals are 0, not None."""
    from mindframe import summarize_run

    db_path = tmp_path / "trajectory.duckdb"
    logger = TrajectoryLogger(db_path)
    _record(logger, run_id="r1", turn_index=0, step_index=0)
    _record(logger, run_id="r1", turn_index=0, step_index=1)
    _record(logger, run_id="r1", turn_index=0, step_index=2)
    logger.close()

    summary = summarize_run(logger, "r1")
    assert summary["total_input_tokens"] == 0
    assert summary["total_output_tokens"] == 0
    assert summary["total_cache_creation_input_tokens"] == 0
    assert summary["total_cache_read_input_tokens"] == 0


def test_summarize_run_by_role_populated_only_for_present_roles(tmp_path: Path) -> None:
    """by_role contains only the roles that appeared in the run."""
    from mindframe import summarize_run

    db_path = tmp_path / "trajectory.duckdb"
    logger = TrajectoryLogger(db_path)
    _record(logger, run_id="r_agent_only", agent_role="agent",
            turn_index=0, step_index=0, latency_ms=100)
    _record(logger, run_id="r_both", agent_role="agent",
            turn_index=0, step_index=0, latency_ms=100)
    _record(logger, run_id="r_both", agent_role="cortex",
            turn_index=0, step_index=0, latency_ms=200)
    logger.close()

    agent_only = summarize_run(logger, "r_agent_only")
    assert set(agent_only["by_role"].keys()) == {"agent"}
    assert agent_only["by_role"]["agent"]["calls"] == 1
    assert agent_only["by_role"]["agent"]["total_latency_ms"] == 100

    both = summarize_run(logger, "r_both")
    assert set(both["by_role"].keys()) == {"agent", "cortex"}
    assert both["by_role"]["cortex"]["total_latency_ms"] == 200
```

- [ ] **Step 2: Run the new tests, confirm all pass**

Run: `uv run pytest tests/test_analytics.py -v`
Expected: 7 PASS (the empty-run test from Task 1 + 6 new).

- [ ] **Step 3: Run full suite + ruff + mypy**

Run: `uv run pytest -q && uv run ruff check . && uv run mypy --strict src tests`
Expected: clean. 111 collected.

---

## Task 3: `compare_runs` (TDD)

**Files:**
- Modify: `src/mindframe/analytics.py` (add `compare_runs` + `_compute_deltas`)
- Modify: `src/mindframe/__init__.py` (add export)
- Modify: `tests/test_analytics.py` (append two tests)

- [ ] **Step 1: Append two failing tests to `tests/test_analytics.py`**

```python
# ------------------------------------------------------------------
# compare_runs
# ------------------------------------------------------------------


def test_compare_runs_deltas_are_b_minus_a(tmp_path: Path) -> None:
    """Each delta key matches b - a; both summaries are returned in full."""
    from mindframe import compare_runs

    db_path = tmp_path / "trajectory.duckdb"
    logger = TrajectoryLogger(db_path)
    _record(
        logger, run_id="A", agent_role="agent", turn_index=0, step_index=0,
        latency_ms=100,
        usage={"input_tokens": 10, "output_tokens": 5,
               "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0},
    )
    _record(
        logger, run_id="B", agent_role="agent", turn_index=0, step_index=0,
        latency_ms=300,
        usage={"input_tokens": 30, "output_tokens": 15,
               "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0},
    )
    _record(
        logger, run_id="B", agent_role="agent", turn_index=0, step_index=1,
        latency_ms=200,
        usage={"input_tokens": 20, "output_tokens": 10,
               "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0},
    )
    logger.close()

    result = compare_runs(logger, "A", "B")

    assert result["a"]["run_id"] == "A"
    assert result["b"]["run_id"] == "B"
    assert result["deltas"]["total_calls"] == 2 - 1
    assert result["deltas"]["total_latency_ms"] == 500 - 100
    assert result["deltas"]["total_input_tokens"] == 50 - 10
    assert result["deltas"]["total_output_tokens"] == 25 - 5
    assert result["deltas"]["total_cache_creation_input_tokens"] == 0
    assert result["deltas"]["total_cache_read_input_tokens"] == 0
    # mean_latency: B = 250.0, A = 100.0, delta = 150.0
    assert result["deltas"]["mean_latency_ms"] == 150.0


def test_compare_runs_derived_deltas_none_when_either_side_none(tmp_path: Path) -> None:
    """A is empty (mean_latency_ms None) → delta for mean_latency_ms and cache_hit_ratio is None."""
    from mindframe import compare_runs

    db_path = tmp_path / "trajectory.duckdb"
    logger = TrajectoryLogger(db_path)
    _record(
        logger, run_id="B", agent_role="agent", turn_index=0, step_index=0,
        latency_ms=100,
        usage={"input_tokens": 10, "output_tokens": 5,
               "cache_creation_input_tokens": 50, "cache_read_input_tokens": 50},
    )
    logger.close()

    # A doesn't exist → empty summary with None ratios
    result = compare_runs(logger, "A", "B")

    assert result["a"]["mean_latency_ms"] is None
    assert result["b"]["mean_latency_ms"] == 100.0
    assert result["deltas"]["mean_latency_ms"] is None
    assert result["a"]["cache_hit_ratio"] is None
    assert result["b"]["cache_hit_ratio"] == 0.5
    assert result["deltas"]["cache_hit_ratio"] is None
```

- [ ] **Step 2: Run the new tests, confirm they fail with ImportError**

Run: `uv run pytest tests/test_analytics.py::test_compare_runs_deltas_are_b_minus_a tests/test_analytics.py::test_compare_runs_derived_deltas_none_when_either_side_none -v`
Expected: 2 failures with `ImportError: cannot import name 'compare_runs' from 'mindframe'`.

- [ ] **Step 3: Add `compare_runs` and `_compute_deltas` to `src/mindframe/analytics.py`**

Append after `summarize_run`:

```python
_DELTA_KEYS_INT = (
    "total_calls",
    "total_latency_ms",
    "total_input_tokens",
    "total_output_tokens",
    "total_cache_creation_input_tokens",
    "total_cache_read_input_tokens",
)

_DELTA_KEYS_OPTIONAL_FLOAT = (
    "mean_latency_ms",
    "cache_hit_ratio",
)


def _compute_deltas(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Per-metric ``b - a`` deltas. Optional fields produce ``None`` if either side is None."""
    deltas: dict[str, Any] = {}
    for key in _DELTA_KEYS_INT:
        deltas[key] = b[key] - a[key]
    for key in _DELTA_KEYS_OPTIONAL_FLOAT:
        a_value = a[key]
        b_value = b[key]
        deltas[key] = None if a_value is None or b_value is None else b_value - a_value
    return deltas


def compare_runs(
    logger: TrajectoryLogger, run_id_a: str, run_id_b: str
) -> dict[str, Any]:
    """Pair of summaries plus per-metric ``b - a`` deltas.

    Returns ``{"a": summary_a, "b": summary_b, "deltas": ...}``.
    Deltas for ``mean_latency_ms`` and ``cache_hit_ratio`` are ``None``
    when either side is ``None`` (e.g., one of the runs is empty or has
    all-NULL token columns).

    ``by_role`` is intentionally NOT diffed — different runs may have
    different role sets (e.g., mindframe has both ``agent`` and
    ``cortex``, baseline has only ``agent``). Caller can compute role
    deltas from ``a["by_role"]`` and ``b["by_role"]`` if needed.
    """
    a = summarize_run(logger, run_id_a)
    b = summarize_run(logger, run_id_b)
    return {"a": a, "b": b, "deltas": _compute_deltas(a, b)}
```

- [ ] **Step 4: Update `src/mindframe/__init__.py` to export `compare_runs`**

Replace `from mindframe.analytics import summarize_run` with:

```python
from mindframe.analytics import compare_runs, summarize_run
```

Add `"compare_runs"` to `__all__` between `"TrajectoryLogger"` and `"make_trajectory_renderer"`. Final `__all__`:

```python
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
    "StateStore",
    "ToolCall",
    "TrajectoryLogger",
    "compare_runs",
    "make_trajectory_renderer",
    "state_regeneration_renderer",
    "summarize_run",
]
```

- [ ] **Step 5: Run the new tests, confirm both pass**

Run: `uv run pytest tests/test_analytics.py -v`
Expected: 9 PASS.

- [ ] **Step 6: Run full suite + ruff + mypy**

Run: `uv run pytest -q && uv run ruff check . && uv run mypy --strict src tests`
Expected: clean. 113 collected.

---

## Task 4: `load_calls` (TDD)

**Files:**
- Modify: `src/mindframe/analytics.py` (add `load_calls`)
- Modify: `src/mindframe/__init__.py` (add export)
- Modify: `tests/test_analytics.py` (append two tests)

- [ ] **Step 1: Append two failing tests to `tests/test_analytics.py`**

```python
# ------------------------------------------------------------------
# load_calls
# ------------------------------------------------------------------


def test_load_calls_returns_ordered_rows_with_json_deserialized(tmp_path: Path) -> None:
    """Three rows inserted in non-monotonic insert order; returned ordered by (turn, step).
    JSON columns are deserialized to native Python types."""
    from datetime import datetime

    from mindframe import load_calls

    db_path = tmp_path / "trajectory.duckdb"
    logger = TrajectoryLogger(db_path)
    _record(
        logger, run_id="r1", agent_role="agent", turn_index=1, step_index=0,
        messages=[{"role": "user", "content": "second turn"}],
        tools=[{"name": "echo"}],
        response_text="t1s0",
        tool_calls=(ToolCall(id="x", name="echo", arguments={"text": "hi"}),),
    )
    _record(
        logger, run_id="r1", agent_role="agent", turn_index=0, step_index=1,
        messages=[{"role": "user", "content": "first turn step 1"}],
        tools=[],
        response_text="t0s1",
    )
    _record(
        logger, run_id="r1", agent_role="agent", turn_index=0, step_index=0,
        messages=[{"role": "user", "content": "first turn step 0"}],
        tools=[],
        response_text="t0s0",
    )
    logger.close()

    rows = load_calls(logger, "r1")

    assert [r["response_text"] for r in rows] == ["t0s0", "t0s1", "t1s0"]
    assert [(r["turn_index"], r["step_index"]) for r in rows] == [(0, 0), (0, 1), (1, 0)]
    assert rows[0]["messages_json"] == [{"role": "user", "content": "first turn step 0"}]
    assert rows[2]["tools_json"] == [{"name": "echo"}]
    assert rows[2]["tool_calls_json"] == [
        {"id": "x", "name": "echo", "arguments": {"text": "hi"}}
    ]
    assert isinstance(rows[0]["timestamp"], datetime)


def test_load_calls_agent_role_filter_narrows_results(tmp_path: Path) -> None:
    """Optional agent_role filter retrieves only matching rows."""
    from mindframe import load_calls

    db_path = tmp_path / "trajectory.duckdb"
    logger = TrajectoryLogger(db_path)
    _record(logger, run_id="r1", agent_role="agent",
            turn_index=0, step_index=0, response_text="agent-call")
    _record(logger, run_id="r1", agent_role="cortex",
            turn_index=0, step_index=0, response_text="cortex-call")
    logger.close()

    agent_rows = load_calls(logger, "r1", agent_role="agent")
    assert len(agent_rows) == 1
    assert agent_rows[0]["response_text"] == "agent-call"

    cortex_rows = load_calls(logger, "r1", agent_role="cortex")
    assert len(cortex_rows) == 1
    assert cortex_rows[0]["response_text"] == "cortex-call"

    all_rows = load_calls(logger, "r1")
    assert len(all_rows) == 2
```

- [ ] **Step 2: Run the new tests, confirm they fail with ImportError**

Run: `uv run pytest tests/test_analytics.py::test_load_calls_returns_ordered_rows_with_json_deserialized tests/test_analytics.py::test_load_calls_agent_role_filter_narrows_results -v`
Expected: 2 failures with `ImportError: cannot import name 'load_calls' from 'mindframe'`.

- [ ] **Step 3: Add `load_calls` to `src/mindframe/analytics.py`**

Append after `compare_runs`:

```python
_LOAD_COLUMNS = (
    "run_id", "agent_role", "turn_index", "step_index", "timestamp",
    "system", "messages_json", "tools_json", "response_text",
    "tool_calls_json", "stop_reason",
    "input_tokens", "output_tokens",
    "cache_creation_input_tokens", "cache_read_input_tokens",
    "latency_ms",
)

_JSON_COLUMNS = ("messages_json", "tools_json", "tool_calls_json")


def load_calls(
    logger: TrajectoryLogger,
    run_id: str,
    *,
    agent_role: str | None = None,
) -> list[dict[str, Any]]:
    """Return one dict per row for a run, ordered by ``(turn_index, step_index)``.

    Each dict has all 16 columns from the ``llm_calls`` table; the three
    JSON columns (``messages_json``, ``tools_json``, ``tool_calls_json``)
    are deserialized via ``json.loads`` so callers don't have to. Other
    columns (including ``timestamp``) are passed through unchanged.

    The optional ``agent_role`` filter narrows the result to one role.
    """
    column_list = ", ".join(_LOAD_COLUMNS)
    if agent_role is None:
        sql = (
            f"SELECT {column_list} FROM llm_calls "
            "WHERE run_id = ? ORDER BY turn_index ASC, step_index ASC"
        )
        params: list[Any] = [run_id]
    else:
        sql = (
            f"SELECT {column_list} FROM llm_calls "
            "WHERE run_id = ? AND agent_role = ? "
            "ORDER BY turn_index ASC, step_index ASC"
        )
        params = [run_id, agent_role]

    conn = _open_read_only(logger)
    try:
        rows = conn.execute(sql, params).fetchall()
    finally:
        conn.close()

    result: list[dict[str, Any]] = []
    for row in rows:
        record: dict[str, Any] = dict(zip(_LOAD_COLUMNS, row, strict=True))
        for json_column in _JSON_COLUMNS:
            record[json_column] = json.loads(record[json_column])
        result.append(record)
    return result
```

- [ ] **Step 4: Update `src/mindframe/__init__.py` to export `load_calls`**

Replace `from mindframe.analytics import compare_runs, summarize_run` with:

```python
from mindframe.analytics import compare_runs, load_calls, summarize_run
```

Add `"load_calls"` to `__all__` alphabetically between `"compare_runs"` and `"make_trajectory_renderer"`. Final `__all__`:

```python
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
    "StateStore",
    "ToolCall",
    "TrajectoryLogger",
    "compare_runs",
    "load_calls",
    "make_trajectory_renderer",
    "state_regeneration_renderer",
    "summarize_run",
]
```

- [ ] **Step 5: Run the new tests, confirm both pass**

Run: `uv run pytest tests/test_analytics.py -v`
Expected: 11 PASS.

- [ ] **Step 6: Run full suite + ruff + mypy**

Run: `uv run pytest -q && uv run ruff check . && uv run mypy --strict src tests`
Expected: clean. 115 collected (114 pass + 1 skip).

---

## Task 5: Final verification + single Day-7 commit

**Files:** none (read-only verification + git).

- [ ] **Step 1: Confirm test count matches the spec**

Run: `uv run pytest -q --tb=short`
Expected: 114 passed + 1 skipped (or 115 passed if `ANTHROPIC_API_KEY` is set).

Sanity:
Run: `uv run pytest --collect-only -q | tail -5`
Expected: 115 tests collected.

- [ ] **Step 2: Domain-leak grep**

Run: `git grep -iE 'pareto|nsga|smote|imbalanced|minority class' -- src/ tests/ docs/superpowers/specs/2026-04-24-analytics-helper-design.md docs/superpowers/plans/2026-04-24-analytics-helper-day7.md README.md 2>&1; echo "exit=$?"`
Expected: no matches; `exit=1`.

- [ ] **Step 3: Day-1 sanity grep**

Run: `git grep -iE 'AgentState|Evidence|agent_state' -- src/ tests/ README.md 2>&1; echo "exit=$?"`
Expected: no matches; `exit=1`.

- [ ] **Step 4: ruff + mypy --strict**

Run: `uv run ruff check . && uv run mypy --strict src tests`
Expected: `All checks passed!` (ruff) and `Success: no issues found in 23 source files` (mypy — one more file than Day 6 because of `src/mindframe/analytics.py`).

- [ ] **Step 5: Confirm git status is exactly the expected diff**

Run: `git status && git diff --stat`
Expected:
- New: `src/mindframe/analytics.py`, `tests/test_analytics.py`, `docs/superpowers/specs/2026-04-24-analytics-helper-design.md`, `docs/superpowers/plans/2026-04-24-analytics-helper-day7.md`.
- Modified: `src/mindframe/__init__.py`.
- Nothing else.

- [ ] **Step 6: Stage and commit**

```bash
git add \
  src/mindframe/analytics.py \
  src/mindframe/__init__.py \
  tests/test_analytics.py \
  docs/superpowers/specs/2026-04-24-analytics-helper-design.md \
  docs/superpowers/plans/2026-04-24-analytics-helper-day7.md

git commit -m "$(cat <<'EOF'
Day 7: analytics helper

Three free functions in src/mindframe/analytics.py read from the Day-6
TrajectoryLogger duckdb file and return Python data structures:
summarize_run aggregates totals and per-role breakdowns in one SQL
pass; compare_runs returns paired summaries with b - a deltas;
load_calls returns ordered row dicts with the three JSON columns
deserialized. Functions open their own read-only duckdb connection per
call so analytics is decoupled from the writer's connection state.
mindframe vs. baseline runs are now answerable in one function call.
EOF
)"
```

- [ ] **Step 7: Verify the commit landed cleanly**

Run: `git log --oneline -7 && git status`
Expected: top commit is `Day 7: analytics helper`; working tree clean.

---

## Verification (end-to-end)

- 104 Day-6 tests still pass unchanged (analytics is purely additive — only `__init__.py` is modified, exports only).
- `tests/test_analytics.py` covers: empty-run summary, totals, mean latency, cache hit ratio, NULL coalescing, role breakdown, b-minus-a deltas, optional-field None propagation, ordered load with JSON deserialization, agent_role filter.
- `ruff` clean (line length 100), `mypy --strict` clean across `src/` + `tests/` (23 source files).
- Domain-leak grep clean.
- Day-1 `AgentState`/`Evidence` grep clean.
- Single `Day 7: analytics helper` commit landed.

---

## Self-review notes

- **Spec coverage:**
  - `summarize_run` empty-run case (Task 1 test 1).
  - `summarize_run` totals + derived fields (Task 2 tests 2-7).
  - `compare_runs` deltas + None propagation (Task 3 tests 8-9).
  - `load_calls` ordering + JSON deserialization + role filter (Task 4 tests 10-11).
  - Read-only connection helper (`_open_read_only` in Task 1).
  - Decoupled-from-writer property (tests close the logger before calling analytics functions — Task 1, Task 2, Task 3).
  - Exports through Tasks 1/3/4.
  - Domain-genericity via Task 5 grep.
- **Placeholder scan:** every code step has actual code; every command shows the exact invocation; no "TBD" / "implement later" / "similar to Task N" / "handle edge cases" patterns.
- **Type consistency:**
  - `summarize_run` return-dict keys match across the function definition (Task 1 step 3), the empty-run test assertion (Task 1 step 1), the populated tests (Task 2 step 1), and `_compute_deltas`'s `_DELTA_KEYS_INT` / `_DELTA_KEYS_OPTIONAL_FLOAT` tuples (Task 3 step 3).
  - `_scope_block` field names (`calls`, `input_tokens`, `output_tokens`, `cache_creation_input_tokens`, `cache_read_input_tokens`, `total_latency_ms`, `mean_latency_ms`, `cache_hit_ratio`) match across the helper definition (Task 1 step 3) and the by_role role-presence test (Task 2 step 1).
  - `load_calls` column names (`_LOAD_COLUMNS` tuple) match the duckdb table schema in `src/mindframe/logging.py` (16 columns).
  - `compare_runs` `{a, b, deltas}` keys match across the function definition (Task 3 step 3) and tests (Task 3 step 1).
  - The `agent_role: str | None = None` kwarg shape matches between the function signature (Task 4 step 3) and tests (Task 4 step 1).
