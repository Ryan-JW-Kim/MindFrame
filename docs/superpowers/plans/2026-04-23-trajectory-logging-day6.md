# Day 6 — Trajectory logging (mindframe) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Land Day 6 of the 14-day mindframe build: per-LLM-call trajectory logging that captures every call from mindframe and baseline runs into a single duckdb table, including token counts and cache stats. After this commit, head-to-head comparisons become possible.

**Architecture:** One new module `src/mindframe/logging.py` with two public symbols — `TrajectoryLogger` (duckdb-backed sink) and `LoggingLLMClient` (decorator implementing the `LLMClient` Protocol). Day-4 `AnthropicLLMClient` gains a `last_usage` attribute populated from the SDK response — the logger reads it via `getattr` so non-Anthropic inners (e.g., `StubLLM`) write NULL for token columns. `Harness` and `BaselineHarness` gain an additive `on_turn_complete: Callable[[], None] | None = None` kwarg invoked at turn boundaries; harnesses do NOT import `mindframe.logging`.

**Tech Stack:** Python 3.11, duckdb (already in deps), pydantic v2, pytest. No new deps.

**Standing constraints:**
- Single `Day 6: trajectory logging` commit at the end.
- Domain-generic — no `pareto`/`nsga`/`smote`/`imbalanced`/`minority class` in any file.
- `MindState{goal, mindstate}` schema v1 stays frozen.
- No new dependencies beyond the locked set.
- All 87 Day-5 tests must still pass unchanged (86 + 1 skipped).
- `ruff` clean (line length 100), `mypy --strict src tests` clean across 22 source files (one more than Day 5 because of `src/mindframe/logging.py`).
- 99 collected (98 pass + 1 skip).
- Domain-leak grep clean.

---

## File Structure

**New:**
- `src/mindframe/logging.py` — `TrajectoryLogger` (duckdb owner + `record_call`) and `LoggingLLMClient` (Protocol decorator). Single responsibility: persist per-call records and time/wrap inner clients.
- `tests/test_logging.py` — 11 tests covering schema creation, row writes, indexing, role recording, latency capture, NULL token handling on missing usage, no-write-on-error semantics, and a duckdb integration test.

**Modified:**
- `src/mindframe/__init__.py` — export `LoggingLLMClient` and `TrajectoryLogger`.
- `src/mindframe/llm.py` — additive: `last_usage` attribute, `_extract_usage` static method, populate `last_usage` from `message.usage` after each successful call.
- `src/mindframe/harness.py` — additive: `on_turn_complete: Callable[[], None] | None = None` kwarg, single-line invocation in `run` after each Cortex+save cycle.
- `src/mindframe/baseline.py` — additive: same kwarg, single-line invocation after each non-finish turn append.
- `tests/test_llm.py` — append one test for `last_usage`.

**Unchanged:**
- `src/mindframe/agents.py`, `context.py`, `state.py`, `persistence.py`, `brain.py`, `tools.py`, `types.py`.
- `tests/conftest.py`, `tests/test_agents.py`, `tests/test_harness.py`, `tests/test_brain.py`, `tests/test_smoke.py`, `tests/test_baseline.py`.

---

## Task 1: `AnthropicLLMClient.last_usage` (TDD)

Add the additive Day-4 follow-up first because the rest of the work depends on it. One test in `tests/test_llm.py` confirming `last_usage` is populated after each successful `.call`; one test confirming it stays `None` until the first call.

**Files:**
- Modify: `src/mindframe/llm.py`
- Modify: `tests/test_llm.py` (append two tests)

- [ ] **Step 1: Append the two failing tests to `tests/test_llm.py`**

```python
# ------------------------------------------------------------------
# Day-6 follow-up: last_usage attribute
# ------------------------------------------------------------------


def test_last_usage_is_none_before_first_call(fake_anthropic_factory: Any) -> None:
    """Fresh AnthropicLLMClient has last_usage=None before any .call()."""
    from mindframe import AnthropicLLMClient

    fake_anthropic_factory()
    client = AnthropicLLMClient()
    assert client.last_usage is None


def test_call_populates_last_usage_from_sdk_response(fake_anthropic_factory: Any) -> None:
    """After a successful .call, last_usage reflects the SDK response.usage block."""
    from dataclasses import dataclass

    from mindframe import AnthropicLLMClient

    @dataclass
    class FakeUsage:
        input_tokens: int = 100
        output_tokens: int = 50
        cache_creation_input_tokens: int = 30
        cache_read_input_tokens: int = 10

    @dataclass
    class FakeMessageWithUsage:
        content: list[Any]
        stop_reason: str
        usage: FakeUsage

    holder = fake_anthropic_factory()
    client = AnthropicLLMClient()
    fake = holder()["fake"]
    fake.messages.next_response = FakeMessageWithUsage(
        content=[],
        stop_reason="end_turn",
        usage=FakeUsage(),
    )

    client.call(system="s", messages=[{"role": "user", "content": "x"}], tools=[])

    assert client.last_usage == {
        "input_tokens": 100,
        "output_tokens": 50,
        "cache_creation_input_tokens": 30,
        "cache_read_input_tokens": 10,
    }
```

- [ ] **Step 2: Run the new tests, confirm they fail**

Run: `uv run pytest tests/test_llm.py::test_last_usage_is_none_before_first_call tests/test_llm.py::test_call_populates_last_usage_from_sdk_response -v`
Expected: 2 failures with `AttributeError: 'AnthropicLLMClient' object has no attribute 'last_usage'`.

- [ ] **Step 3: Add `last_usage` attribute and `_extract_usage` to `src/mindframe/llm.py`**

Modify `src/mindframe/llm.py`. The constructor gains a `self.last_usage: dict[str, Any] | None = None` line. `call()` calls `self.last_usage = self._extract_usage(message)` after the SDK call, before block iteration. The static method extracts the four fields if `message.usage` is present, else returns `None`.

Final state of `src/mindframe/llm.py`:

```python
"""Production Anthropic LLM client implementing the Day-2 LLMClient Protocol.

Day-4 design: a single class ``AnthropicLLMClient`` that translates
``LLMClient.call(system, messages, tools)`` into the Anthropic SDK
``messages.create(...)`` shape, marks one ephemeral cache breakpoint on
the last tool so ``system + tools`` becomes one cached prefix, and
relies on the SDK's built-in retry loop (with ``max_retries`` bumped
from the SDK default of 2 to 4 for multi-turn agent runs).

Day 6 adds a ``last_usage`` attribute populated from the SDK response's
usage block after each successful call. This is read by the trajectory
logger (``mindframe.logging.LoggingLLMClient``) via ``getattr``, so
non-Anthropic inners that lack the attribute simply log NULL for token
columns. ``LLMResponse`` itself stays frozen — Day 2's interface is
unchanged.

Does NOT do: streaming, custom retry loops, ``.env`` loading. Errors
from the SDK propagate to the caller.
"""

from __future__ import annotations

import copy
from typing import Any, cast

import anthropic
from anthropic.types import MessageParam, ToolUnionParam

from mindframe.types import LLMResponse, ToolCall


class AnthropicLLMClient:
    """Anthropic SDK wrapper that implements the ``LLMClient`` Protocol."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = "claude-sonnet-4-6",
        max_tokens: int = 4096,
        max_retries: int = 4,
    ) -> None:
        self._client = anthropic.Anthropic(api_key=api_key, max_retries=max_retries)
        self._model = model
        self._max_tokens = max_tokens
        self.last_usage: dict[str, Any] | None = None

    def call(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        tools_with_cache = copy.deepcopy(tools)
        if tools_with_cache:
            tools_with_cache[-1]["cache_control"] = {"type": "ephemeral"}

        message = self._client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            system=system,
            messages=cast(list[MessageParam], messages),
            tools=cast(list[ToolUnionParam], tools_with_cache),
        )

        self.last_usage = self._extract_usage(message)

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in message.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                tool_calls.append(
                    ToolCall(id=block.id, name=block.name, arguments=dict(block.input))
                )

        return LLMResponse(
            text="\n".join(text_parts),
            tool_calls=tuple(tool_calls),
            stop_reason=cast(str, message.stop_reason),
        )

    @staticmethod
    def _extract_usage(message: Any) -> dict[str, Any] | None:
        """Pull the four token / cache fields from the SDK message.usage block.

        Returns ``None`` if the message has no ``usage`` attribute (e.g.,
        a fake test response that omits it). Missing individual fields
        are recorded as ``None`` in the returned dict.
        """
        usage = getattr(message, "usage", None)
        if usage is None:
            return None
        return {
            "input_tokens": getattr(usage, "input_tokens", None),
            "output_tokens": getattr(usage, "output_tokens", None),
            "cache_creation_input_tokens": getattr(usage, "cache_creation_input_tokens", None),
            "cache_read_input_tokens": getattr(usage, "cache_read_input_tokens", None),
        }
```

- [ ] **Step 4: Run the new tests, confirm they pass**

Run: `uv run pytest tests/test_llm.py -v`
Expected: every prior llm test still passes; the two new tests pass.

- [ ] **Step 5: Run full suite + ruff + mypy**

Run: `uv run pytest -q && uv run ruff check . && uv run mypy --strict src tests`
Expected: clean. 89 collected (87 prior + 2 new = 89; 88 pass + 1 skip).

---

## Task 2: `TrajectoryLogger` skeleton + schema (TDD)

Lay down the duckdb-backed logger with its single `llm_calls` table.

**Files:**
- Create: `src/mindframe/logging.py`
- Create: `tests/test_logging.py`
- Modify: `src/mindframe/__init__.py`

- [ ] **Step 1: Create `tests/test_logging.py` with the schema and close tests**

```python
"""Tests for TrajectoryLogger and LoggingLLMClient."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import pytest

from mindframe import LLMResponse, ToolCall


# ------------------------------------------------------------------
# Local fakes
# ------------------------------------------------------------------


@dataclass
class FakeLLMClient:
    """Inner LLMClient stand-in. Returns scripted responses; optionally exposes last_usage."""

    responses: list[LLMResponse]
    last_usage: dict[str, Any] | None = None
    sleep_seconds: float = 0.0

    def call(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        if self.sleep_seconds:
            time.sleep(self.sleep_seconds)
        if not self.responses:
            raise AssertionError("FakeLLMClient ran out of scripted responses")
        return self.responses.pop(0)


# ------------------------------------------------------------------
# TrajectoryLogger schema + lifecycle
# ------------------------------------------------------------------


def test_trajectory_logger_creates_schema_on_init(tmp_path: Path) -> None:
    """Opening a TrajectoryLogger creates the llm_calls table with expected columns."""
    from mindframe import TrajectoryLogger

    db_path = tmp_path / "trajectory.duckdb"
    logger = TrajectoryLogger(db_path)
    logger.close()

    conn = duckdb.connect(str(db_path), read_only=True)
    columns = {
        row[0] for row in conn.execute("PRAGMA table_info('llm_calls')").fetchall()
    }
    conn.close()

    expected = {
        "run_id", "agent_role", "turn_index", "step_index", "timestamp",
        "system", "messages_json", "tools_json", "response_text",
        "tool_calls_json", "stop_reason", "input_tokens", "output_tokens",
        "cache_creation_input_tokens", "cache_read_input_tokens", "latency_ms",
    }
    assert expected <= columns


def test_trajectory_logger_close_releases_handle(tmp_path: Path) -> None:
    """After close(), the file is queryable via a fresh duckdb connection."""
    from mindframe import TrajectoryLogger

    db_path = tmp_path / "trajectory.duckdb"
    logger = TrajectoryLogger(db_path)
    logger.close()

    conn = duckdb.connect(str(db_path), read_only=True)
    rows = conn.execute("SELECT COUNT(*) FROM llm_calls").fetchone()
    conn.close()
    assert rows == (0,)


def test_trajectory_logger_context_manager(tmp_path: Path) -> None:
    """TrajectoryLogger works as a context manager and closes on exit."""
    from mindframe import TrajectoryLogger

    db_path = tmp_path / "trajectory.duckdb"
    with TrajectoryLogger(db_path) as logger:
        assert logger is not None

    # Re-opening the file proves the previous handle was released.
    conn = duckdb.connect(str(db_path), read_only=True)
    conn.execute("SELECT 1").fetchone()
    conn.close()
```

- [ ] **Step 2: Run the new tests, confirm they fail**

Run: `uv run pytest tests/test_logging.py -v`
Expected: 3 failures with `ImportError: cannot import name 'TrajectoryLogger' from 'mindframe'`.

- [ ] **Step 3: Create `src/mindframe/logging.py` with `TrajectoryLogger` only (no `LoggingLLMClient` yet)**

```python
"""Trajectory logging: per-LLM-call records persisted to duckdb.

Day-6 design: ``TrajectoryLogger`` owns a duckdb connection and a single
append-only ``llm_calls`` table. ``LoggingLLMClient`` is a decorator
implementing the ``LLMClient`` Protocol that wraps any inner client,
times each call, and writes one row per call into the logger's table.
The wrapper owns its own ``step_index`` counter (incremented per call)
and ``turn_index`` counter (incremented by ``bump_turn()``); harnesses
call ``bump_turn()`` at turn boundaries via the ``on_turn_complete``
hook on ``Harness`` / ``BaselineHarness``.

When the inner client is the Day-4 ``AnthropicLLMClient``, token-count
and cache-hit fields are populated from its ``last_usage`` attribute
after each call. Other clients (e.g., ``StubLLM`` in tests) leave those
columns NULL.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb

from mindframe.types import LLMClient, LLMResponse


_SCHEMA = """
CREATE TABLE IF NOT EXISTS llm_calls (
    run_id                          TEXT      NOT NULL,
    agent_role                      TEXT      NOT NULL,
    turn_index                      INTEGER   NOT NULL,
    step_index                      INTEGER   NOT NULL,
    timestamp                       TIMESTAMP NOT NULL,
    system                          TEXT      NOT NULL,
    messages_json                   TEXT      NOT NULL,
    tools_json                      TEXT      NOT NULL,
    response_text                   TEXT      NOT NULL,
    tool_calls_json                 TEXT      NOT NULL,
    stop_reason                     TEXT      NOT NULL,
    input_tokens                    INTEGER,
    output_tokens                   INTEGER,
    cache_creation_input_tokens     INTEGER,
    cache_read_input_tokens         INTEGER,
    latency_ms                      INTEGER   NOT NULL,
    PRIMARY KEY (run_id, agent_role, turn_index, step_index)
);
"""


class TrajectoryLogger:
    """Owns a duckdb connection and the append-only ``llm_calls`` table.

    Opens the database file (creating it if absent), runs the schema
    DDL on init, and exposes ``record_call`` for the wrapper to call.
    Use as a context manager to ensure the connection is released:

        with TrajectoryLogger("runs.duckdb") as logger:
            ...
    """

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = duckdb.connect(str(self._path))
        self._conn.execute(_SCHEMA)

    def record_call(
        self,
        *,
        run_id: str,
        agent_role: str,
        turn_index: int,
        step_index: int,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        response: LLMResponse,
        usage: dict[str, Any] | None,
        latency_ms: int,
    ) -> None:
        """Persist one LLM call record. Append-only; PK collisions raise."""
        tool_calls_payload = [
            {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
            for tc in response.tool_calls
        ]
        self._conn.execute(
            """
            INSERT INTO llm_calls (
                run_id, agent_role, turn_index, step_index, timestamp,
                system, messages_json, tools_json, response_text,
                tool_calls_json, stop_reason,
                input_tokens, output_tokens,
                cache_creation_input_tokens, cache_read_input_tokens,
                latency_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                agent_role,
                turn_index,
                step_index,
                datetime.now(timezone.utc),
                system,
                json.dumps(messages),
                json.dumps(tools),
                response.text,
                json.dumps(tool_calls_payload),
                response.stop_reason,
                usage.get("input_tokens") if usage else None,
                usage.get("output_tokens") if usage else None,
                usage.get("cache_creation_input_tokens") if usage else None,
                usage.get("cache_read_input_tokens") if usage else None,
                latency_ms,
            ),
        )

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "TrajectoryLogger":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
```

- [ ] **Step 4: Update `src/mindframe/__init__.py` to export `TrajectoryLogger`**

```python
"""mindframe: state-regeneration agent harness (domain-generic)."""

from mindframe.agents import Agent, AppTool, Cortex, Initializer
from mindframe.baseline import BaselineHarness, BaselineResult, make_trajectory_renderer
from mindframe.brain import Brain
from mindframe.context import RenderContext, state_regeneration_renderer
from mindframe.harness import Harness, HarnessResult
from mindframe.llm import AnthropicLLMClient
from mindframe.logging import TrajectoryLogger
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
    "TrajectoryLogger",
    "make_trajectory_renderer",
    "state_regeneration_renderer",
]
```

(`TrajectoryLogger` slots between `ToolCall` and `make_trajectory_renderer` because `Tr...` < lowercase letters in Python's default sort.)

- [ ] **Step 5: Run the new tests, confirm they pass**

Run: `uv run pytest tests/test_logging.py -v`
Expected: 3 PASS.

- [ ] **Step 6: Run full suite + ruff + mypy**

Run: `uv run pytest -q && uv run ruff check . && uv run mypy --strict src tests`
Expected: clean. 92 collected (89 prior + 3 new = 92).

---

## Task 3: `LoggingLLMClient` decorator + record_call integration (TDD)

Lay down the wrapper and verify it writes rows correctly with all the expected behaviors.

**Files:**
- Modify: `src/mindframe/logging.py` (add `LoggingLLMClient`)
- Modify: `src/mindframe/__init__.py` (add `LoggingLLMClient` export)
- Modify: `tests/test_logging.py` (append eight tests)

- [ ] **Step 1: Append the eight failing tests to `tests/test_logging.py`**

```python
# ------------------------------------------------------------------
# LoggingLLMClient
# ------------------------------------------------------------------


def _trivial_response(text: str = "") -> LLMResponse:
    return LLMResponse(text=text, tool_calls=(), stop_reason="end_turn")


def test_logging_llm_client_writes_one_row_per_call(tmp_path: Path) -> None:
    """A single .call writes one row with all columns populated."""
    from mindframe import LoggingLLMClient, TrajectoryLogger

    db_path = tmp_path / "trajectory.duckdb"
    logger = TrajectoryLogger(db_path)
    inner = FakeLLMClient(responses=[_trivial_response("hi")])
    wrapped = LoggingLLMClient(inner=inner, sink=logger, run_id="r1", agent_role="agent")

    wrapped.call(system="sys", messages=[{"role": "user", "content": "x"}], tools=[])
    logger.close()

    conn = duckdb.connect(str(db_path), read_only=True)
    rows = conn.execute(
        "SELECT run_id, agent_role, turn_index, step_index, system, response_text, "
        "stop_reason, input_tokens, output_tokens FROM llm_calls"
    ).fetchall()
    conn.close()

    assert len(rows) == 1
    (run_id, role, turn, step, system, response_text, stop_reason,
     input_tokens, output_tokens) = rows[0]
    assert run_id == "r1"
    assert role == "agent"
    assert turn == 0
    assert step == 0
    assert system == "sys"
    assert response_text == "hi"
    assert stop_reason == "end_turn"
    # Inner has no last_usage attribute → token cols are NULL.
    assert input_tokens is None
    assert output_tokens is None


def test_logging_llm_client_increments_step_index_per_call(tmp_path: Path) -> None:
    """Three consecutive .call() invocations write rows with step_index = 0, 1, 2."""
    from mindframe import LoggingLLMClient, TrajectoryLogger

    db_path = tmp_path / "trajectory.duckdb"
    logger = TrajectoryLogger(db_path)
    inner = FakeLLMClient(
        responses=[_trivial_response("a"), _trivial_response("b"), _trivial_response("c")]
    )
    wrapped = LoggingLLMClient(inner=inner, sink=logger, run_id="r1", agent_role="agent")

    for _ in range(3):
        wrapped.call(system="s", messages=[{"role": "user", "content": "x"}], tools=[])
    logger.close()

    conn = duckdb.connect(str(db_path), read_only=True)
    rows = conn.execute(
        "SELECT step_index, response_text FROM llm_calls ORDER BY step_index"
    ).fetchall()
    conn.close()

    assert rows == [(0, "a"), (1, "b"), (2, "c")]


def test_logging_llm_client_bump_turn_advances_turn_resets_step(tmp_path: Path) -> None:
    """call, bump_turn, call → rows have (turn=0, step=0) and (turn=1, step=0)."""
    from mindframe import LoggingLLMClient, TrajectoryLogger

    db_path = tmp_path / "trajectory.duckdb"
    logger = TrajectoryLogger(db_path)
    inner = FakeLLMClient(responses=[_trivial_response("a"), _trivial_response("b")])
    wrapped = LoggingLLMClient(inner=inner, sink=logger, run_id="r1", agent_role="agent")

    wrapped.call(system="s", messages=[{"role": "user", "content": "x"}], tools=[])
    wrapped.bump_turn()
    wrapped.call(system="s", messages=[{"role": "user", "content": "x"}], tools=[])
    logger.close()

    conn = duckdb.connect(str(db_path), read_only=True)
    rows = conn.execute(
        "SELECT turn_index, step_index, response_text FROM llm_calls "
        "ORDER BY turn_index, step_index"
    ).fetchall()
    conn.close()

    assert rows == [(0, 0, "a"), (1, 0, "b")]


def test_logging_llm_client_records_agent_role(tmp_path: Path) -> None:
    """Two clients with different roles share one sink; SQL filtering retrieves matches."""
    from mindframe import LoggingLLMClient, TrajectoryLogger

    db_path = tmp_path / "trajectory.duckdb"
    logger = TrajectoryLogger(db_path)
    agent_inner = FakeLLMClient(responses=[_trivial_response("a")])
    cortex_inner = FakeLLMClient(responses=[_trivial_response("c")])
    agent_client = LoggingLLMClient(
        inner=agent_inner, sink=logger, run_id="r1", agent_role="agent"
    )
    cortex_client = LoggingLLMClient(
        inner=cortex_inner, sink=logger, run_id="r1", agent_role="cortex"
    )

    agent_client.call(system="s", messages=[{"role": "user", "content": "x"}], tools=[])
    cortex_client.call(system="s", messages=[{"role": "user", "content": "x"}], tools=[])
    logger.close()

    conn = duckdb.connect(str(db_path), read_only=True)
    agent_rows = conn.execute(
        "SELECT response_text FROM llm_calls WHERE agent_role = 'agent'"
    ).fetchall()
    cortex_rows = conn.execute(
        "SELECT response_text FROM llm_calls WHERE agent_role = 'cortex'"
    ).fetchall()
    conn.close()

    assert agent_rows == [("a",)]
    assert cortex_rows == [("c",)]


def test_logging_llm_client_captures_latency(tmp_path: Path) -> None:
    """The wrapper measures wall-clock latency around inner.call."""
    from mindframe import LoggingLLMClient, TrajectoryLogger

    db_path = tmp_path / "trajectory.duckdb"
    logger = TrajectoryLogger(db_path)
    inner = FakeLLMClient(responses=[_trivial_response("ok")], sleep_seconds=0.05)
    wrapped = LoggingLLMClient(inner=inner, sink=logger, run_id="r1", agent_role="agent")

    wrapped.call(system="s", messages=[{"role": "user", "content": "x"}], tools=[])
    logger.close()

    conn = duckdb.connect(str(db_path), read_only=True)
    (latency_ms,) = conn.execute(
        "SELECT latency_ms FROM llm_calls"
    ).fetchone()
    conn.close()

    assert latency_ms is not None
    assert latency_ms >= 50  # 0.05s sleep → >= 50ms


def test_logging_llm_client_pulls_last_usage_when_inner_has_it(tmp_path: Path) -> None:
    """When inner has last_usage set, the wrapper records the four token columns."""
    from mindframe import LoggingLLMClient, TrajectoryLogger

    db_path = tmp_path / "trajectory.duckdb"
    logger = TrajectoryLogger(db_path)
    inner = FakeLLMClient(
        responses=[_trivial_response("ok")],
        last_usage={
            "input_tokens": 200,
            "output_tokens": 75,
            "cache_creation_input_tokens": 50,
            "cache_read_input_tokens": 30,
        },
    )
    wrapped = LoggingLLMClient(inner=inner, sink=logger, run_id="r1", agent_role="agent")

    wrapped.call(system="s", messages=[{"role": "user", "content": "x"}], tools=[])
    logger.close()

    conn = duckdb.connect(str(db_path), read_only=True)
    row = conn.execute(
        "SELECT input_tokens, output_tokens, cache_creation_input_tokens, "
        "cache_read_input_tokens FROM llm_calls"
    ).fetchone()
    conn.close()

    assert row == (200, 75, 50, 30)


def test_logging_llm_client_does_not_record_on_inner_exception(tmp_path: Path) -> None:
    """If inner.call raises, no row is written and counters do not advance."""
    from mindframe import LoggingLLMClient, TrajectoryLogger

    @dataclass
    class FailingInner:
        last_usage: dict[str, Any] | None = None

        def call(
            self,
            *,
            system: str,
            messages: list[dict[str, Any]],
            tools: list[dict[str, Any]],
        ) -> LLMResponse:
            raise RuntimeError("inner failed")

    db_path = tmp_path / "trajectory.duckdb"
    logger = TrajectoryLogger(db_path)
    wrapped = LoggingLLMClient(
        inner=FailingInner(), sink=logger, run_id="r1", agent_role="agent"
    )

    with pytest.raises(RuntimeError, match="inner failed"):
        wrapped.call(system="s", messages=[{"role": "user", "content": "x"}], tools=[])
    logger.close()

    conn = duckdb.connect(str(db_path), read_only=True)
    (count,) = conn.execute("SELECT COUNT(*) FROM llm_calls").fetchone()
    conn.close()
    assert count == 0


def test_logging_llm_client_preserves_message_and_tool_payloads(tmp_path: Path) -> None:
    """messages_json and tools_json round-trip through JSON unchanged; tool_calls_json
    captures response tool_use blocks."""
    from mindframe import LoggingLLMClient, TrajectoryLogger

    db_path = tmp_path / "trajectory.duckdb"
    logger = TrajectoryLogger(db_path)
    inner = FakeLLMClient(
        responses=[
            LLMResponse(
                text="working",
                tool_calls=(
                    ToolCall(id="t1", name="echo", arguments={"text": "hi"}),
                ),
                stop_reason="tool_use",
            )
        ]
    )
    wrapped = LoggingLLMClient(inner=inner, sink=logger, run_id="r1", agent_role="agent")

    msgs = [{"role": "user", "content": "hello"}]
    tools = [
        {"name": "echo", "description": "Echo text.", "input_schema": {"type": "object"}}
    ]
    wrapped.call(system="sys", messages=msgs, tools=tools)
    logger.close()

    conn = duckdb.connect(str(db_path), read_only=True)
    row = conn.execute(
        "SELECT messages_json, tools_json, tool_calls_json FROM llm_calls"
    ).fetchone()
    conn.close()

    import json as _json
    assert _json.loads(row[0]) == msgs
    assert _json.loads(row[1]) == tools
    assert _json.loads(row[2]) == [
        {"id": "t1", "name": "echo", "arguments": {"text": "hi"}}
    ]
```

- [ ] **Step 2: Run the new tests, confirm they fail**

Run: `uv run pytest tests/test_logging.py -v`
Expected: 8 failures with `ImportError: cannot import name 'LoggingLLMClient' from 'mindframe'`.

- [ ] **Step 3: Add `LoggingLLMClient` to `src/mindframe/logging.py`**

Append to `src/mindframe/logging.py` (after the `TrajectoryLogger` class):

```python
class LoggingLLMClient:
    """Decorator implementing the ``LLMClient`` Protocol.

    Wraps any inner ``LLMClient`` (production or stub), times each call,
    and writes one row per call into the supplied ``TrajectoryLogger``.
    Owns its own ``step_index`` (incremented per call) and ``turn_index``
    (incremented by ``bump_turn()``); harnesses call ``bump_turn()`` at
    turn boundaries via the ``on_turn_complete`` hook.

    If ``inner.call`` raises, no row is recorded and counters do NOT
    advance — the next successful call lands at the same ``step_index``.

    Token-count and cache-hit fields come from ``inner.last_usage`` if
    that attribute exists (Day-4 ``AnthropicLLMClient`` sets it after
    each call); otherwise NULLs are written.
    """

    def __init__(
        self,
        *,
        inner: LLMClient,
        sink: TrajectoryLogger,
        run_id: str,
        agent_role: str,
    ) -> None:
        self._inner = inner
        self._sink = sink
        self._run_id = run_id
        self._agent_role = agent_role
        self._turn_index = 0
        self._step_index = 0

    def call(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        start = time.monotonic()
        response = self._inner.call(system=system, messages=messages, tools=tools)
        latency_ms = int((time.monotonic() - start) * 1000)
        usage = getattr(self._inner, "last_usage", None)
        self._sink.record_call(
            run_id=self._run_id,
            agent_role=self._agent_role,
            turn_index=self._turn_index,
            step_index=self._step_index,
            system=system,
            messages=messages,
            tools=tools,
            response=response,
            usage=usage,
            latency_ms=latency_ms,
        )
        self._step_index += 1
        return response

    def bump_turn(self) -> None:
        """Advance turn_index and reset step_index to 0."""
        self._turn_index += 1
        self._step_index = 0
```

- [ ] **Step 4: Update `src/mindframe/__init__.py` to export `LoggingLLMClient`**

Replace the `from mindframe.logging import TrajectoryLogger` line with:

```python
from mindframe.logging import LoggingLLMClient, TrajectoryLogger
```

Add `"LoggingLLMClient"` to `__all__` between `"LLMResponse"` and `"MindState"`. Final `__all__`:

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
    "make_trajectory_renderer",
    "state_regeneration_renderer",
]
```

- [ ] **Step 5: Run the new tests, confirm they pass**

Run: `uv run pytest tests/test_logging.py -v`
Expected: 11 PASS.

- [ ] **Step 6: Run full suite + ruff + mypy**

Run: `uv run pytest -q && uv run ruff check . && uv run mypy --strict src tests`
Expected: clean. 100 collected (89 prior + 11 new = 100; 99 pass + 1 skip).

---

## Task 4: `Harness.on_turn_complete` hook (TDD)

Add the hook to `Harness`. Two tests verify (a) the hook fires after each Agent→Cortex turn boundary, and (b) it does NOT fire on finish or max_turns exit.

**Files:**
- Modify: `src/mindframe/harness.py`
- Modify: `tests/test_harness.py` (append two tests)

- [ ] **Step 1: Append the two failing tests to `tests/test_harness.py`**

```python
def test_harness_invokes_on_turn_complete_after_each_cortex_save(
    tmp_path: Any, echo_tool: AppTool
) -> None:
    """The hook fires once per completed Agent→Cortex→save cycle."""
    from mindframe import Harness

    brain = Brain(tmp_path / "brain")
    store = StateStore(tmp_path / "store.db")
    stub = StubLLM(
        responses=[
            # Turn 1: Agent echo
            LLMResponse(
                text="",
                tool_calls=(ToolCall(id="e1", name="echo", arguments={"text": "a"}),),
                stop_reason="tool_use",
            ),
            # Turn 1: Cortex submit
            LLMResponse(
                text="",
                tool_calls=(
                    ToolCall(id="m1", name="submit_mindstate",
                             arguments={"mindstate": "post-1"}),
                ),
                stop_reason="tool_use",
            ),
            # Turn 2: Agent echo
            LLMResponse(
                text="",
                tool_calls=(ToolCall(id="e2", name="echo", arguments={"text": "b"}),),
                stop_reason="tool_use",
            ),
            # Turn 2: Cortex submit
            LLMResponse(
                text="",
                tool_calls=(
                    ToolCall(id="m2", name="submit_mindstate",
                             arguments={"mindstate": "post-2"}),
                ),
                stop_reason="tool_use",
            ),
            # Turn 3: Agent finishes (no Cortex turn → no hook fire on this iteration)
            LLMResponse(
                text="",
                tool_calls=(ToolCall(id="f", name="finish", arguments={"summary": "ok"}),),
                stop_reason="tool_use",
            ),
        ]
    )
    agent = Agent(llm=stub, brain=brain, app_tools=[echo_tool])
    cortex = Cortex(llm=stub, brain=brain)

    fire_count = [0]

    def on_complete() -> None:
        fire_count[0] += 1

    harness = Harness(
        agent=agent, cortex=cortex, store=store, run_id="r1",
        on_turn_complete=on_complete,
    )
    result = harness.run(MindState(goal="g", mindstate="i"))

    assert result.step_count == 2
    # Two cycles completed → two fires. Finish turn does NOT fire.
    assert fire_count[0] == 2


def test_harness_default_on_turn_complete_is_optional(
    tmp_path: Any, echo_tool: AppTool
) -> None:
    """Omitting on_turn_complete must keep Day-3 behavior unchanged."""
    from mindframe import Harness

    brain = Brain(tmp_path / "brain")
    store = StateStore(tmp_path / "store.db")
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
    cortex = Cortex(llm=stub, brain=brain)

    # Constructor without on_turn_complete kwarg works.
    harness = Harness(agent=agent, cortex=cortex, store=store, run_id="r1")
    result = harness.run(MindState(goal="g", mindstate="i"))

    assert result.step_count == 0
    assert result.finish_summary == "ok"
```

- [ ] **Step 2: Run the new tests, confirm one fails**

Run: `uv run pytest tests/test_harness.py::test_harness_invokes_on_turn_complete_after_each_cortex_save tests/test_harness.py::test_harness_default_on_turn_complete_is_optional -v`
Expected: `test_harness_default_on_turn_complete_is_optional` PASSES (Day-3 signature still works); `test_harness_invokes_on_turn_complete_after_each_cortex_save` FAILS with `TypeError: Harness.__init__() got an unexpected keyword argument 'on_turn_complete'`.

- [ ] **Step 3: Add `on_turn_complete` to `src/mindframe/harness.py`**

Modify imports to add `Callable`:

```python
from collections.abc import Callable
```

Modify `Harness.__init__` to accept the kwarg and store it. Final state of `src/mindframe/harness.py`:

```python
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
    """Outer loop: Agent → Cortex alternation with per-turn StateStore persistence."""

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
```

- [ ] **Step 4: Run the new tests, confirm both pass**

Run: `uv run pytest tests/test_harness.py -v`
Expected: every prior harness test still passes; both new tests pass.

- [ ] **Step 5: Run full suite + ruff + mypy**

Run: `uv run pytest -q && uv run ruff check . && uv run mypy --strict src tests`
Expected: clean. 102 collected (100 prior + 2 new = 102).

---

## Task 5: `BaselineHarness.on_turn_complete` hook (TDD)

Same shape as Task 4, but invoked after each non-finish Agent turn (no Cortex involvement).

**Files:**
- Modify: `src/mindframe/baseline.py`
- Modify: `tests/test_baseline.py` (append two tests)

- [ ] **Step 1: Append the two failing tests to `tests/test_baseline.py`**

```python
def test_baseline_invokes_on_turn_complete_after_each_non_finish_turn(
    tmp_path: Any,
) -> None:
    """The hook fires once per non-finish Agent turn appended to history."""
    from mindframe import BaselineHarness

    brain = Brain(tmp_path / "brain")
    stub = StubLLM(
        responses=[
            LLMResponse(
                text="",
                tool_calls=(ToolCall(id="e1", name="echo", arguments={"text": "a"}),),
                stop_reason="tool_use",
            ),
            LLMResponse(
                text="",
                tool_calls=(ToolCall(id="e2", name="echo", arguments={"text": "b"}),),
                stop_reason="tool_use",
            ),
            LLMResponse(
                text="",
                tool_calls=(ToolCall(id="f", name="finish", arguments={"summary": "ok"}),),
                stop_reason="tool_use",
            ),
        ]
    )

    fire_count = [0]

    def on_complete() -> None:
        fire_count[0] += 1

    harness = BaselineHarness(
        llm=stub, brain=brain, app_tools=[_echo_tool()],
        on_turn_complete=on_complete,
    )
    result = harness.run(MindState(goal="g", mindstate=""))

    assert result.step_count == 2
    # Two non-finish turns fired the hook; the finish turn did not.
    assert fire_count[0] == 2


def test_baseline_default_on_turn_complete_is_optional(tmp_path: Any) -> None:
    """Omitting on_turn_complete must keep Day-5 behavior unchanged."""
    from mindframe import BaselineHarness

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
    harness = BaselineHarness(llm=stub, brain=brain, app_tools=[_echo_tool()])
    result = harness.run(MindState(goal="g", mindstate=""))

    assert result.step_count == 0
    assert result.finish_summary == "ok"
```

- [ ] **Step 2: Run the new tests, confirm one fails**

Run: `uv run pytest tests/test_baseline.py::test_baseline_invokes_on_turn_complete_after_each_non_finish_turn tests/test_baseline.py::test_baseline_default_on_turn_complete_is_optional -v`
Expected: `test_baseline_default_on_turn_complete_is_optional` PASSES; `test_baseline_invokes_on_turn_complete_after_each_non_finish_turn` FAILS with `TypeError: BaselineHarness.__init__() got an unexpected keyword argument 'on_turn_complete'`.

- [ ] **Step 3: Add `on_turn_complete` to `src/mindframe/baseline.py`**

Modify imports to add `Callable`:

```python
from collections.abc import Callable
```

Modify `BaselineHarness.__init__` to accept the kwarg, store it, and invoke after the `history.append(turn)` line. Final state of `src/mindframe/baseline.py`:

```python
"""Baseline ReAct variant: conversation-history outer loop without Cortex.

Day-5 design: ``BaselineHarness`` drives an ``Agent`` whose user-message
content accumulates as the trajectory grows, instead of being
regenerated from a Cortex-synthesized ``MindState``. The system prompt
stays the Day-2 ``_AGENT_BASE_PROMPT`` (Agent's stable instructions);
only the user-message slot changes — that's the seam Day 3's
``RenderContext`` design opened.

Day 6 added an ``on_turn_complete`` callback fired after each non-finish
Agent turn. The harness imports nothing from logging; the callback is a
generic ``Callable[[], None]`` the caller wires.

No Cortex involvement, no ``StateStore`` writes. The trajectory lives
in a list owned by the harness and is captured by the renderer's
closure. mindframe-side state (``state.mindstate``) is intentionally
ignored — the trajectory IS the history in baseline mode.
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
    """Outer loop: drives ``Agent`` against a closure-captured trajectory."""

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
```

- [ ] **Step 4: Run the new tests, confirm both pass**

Run: `uv run pytest tests/test_baseline.py -v`
Expected: every prior baseline test still passes; both new tests pass.

- [ ] **Step 5: Run full suite + ruff + mypy**

Run: `uv run pytest -q && uv run ruff check . && uv run mypy --strict src tests`
Expected: clean. 104 collected (102 prior + 2 new = 104).

---

## Task 6: Final verification + single Day-6 commit

**Files:** none (read-only verification + git).

- [ ] **Step 1: Confirm test count matches the spec**

Run: `uv run pytest -q --tb=short`
Expected: 103 passed + 1 skipped (or 104 passed if `ANTHROPIC_API_KEY` is set).

Sanity:
Run: `uv run pytest --collect-only -q | tail -5`
Expected: 104 tests collected.

- [ ] **Step 2: Domain-leak grep**

Run: `git grep -iE 'pareto|nsga|smote|imbalanced|minority class' -- src/ tests/ docs/superpowers/specs/2026-04-23-trajectory-logging-design.md docs/superpowers/plans/2026-04-23-trajectory-logging-day6.md README.md 2>&1; echo "exit=$?"`
Expected: no matches; `exit=1`.

- [ ] **Step 3: Day-1 sanity grep**

Run: `git grep -iE 'AgentState|Evidence|agent_state' -- src/ tests/ README.md 2>&1; echo "exit=$?"`
Expected: no matches; `exit=1`.

- [ ] **Step 4: ruff + mypy --strict**

Run: `uv run ruff check . && uv run mypy --strict src tests`
Expected: `All checks passed!` (ruff) and `Success: no issues found in 22 source files` (mypy — one more file than Day 5 because of `src/mindframe/logging.py`).

- [ ] **Step 5: Confirm git status is exactly the expected diff**

Run: `git status && git diff --stat`
Expected:
- New: `src/mindframe/logging.py`, `tests/test_logging.py`, `docs/superpowers/specs/2026-04-23-trajectory-logging-design.md`, `docs/superpowers/plans/2026-04-23-trajectory-logging-day6.md`.
- Modified: `src/mindframe/__init__.py`, `src/mindframe/llm.py`, `src/mindframe/harness.py`, `src/mindframe/baseline.py`, `tests/test_llm.py`, `tests/test_harness.py`, `tests/test_baseline.py`.
- Nothing else.

- [ ] **Step 6: Stage and commit**

```bash
git add \
  src/mindframe/logging.py \
  src/mindframe/__init__.py \
  src/mindframe/llm.py \
  src/mindframe/harness.py \
  src/mindframe/baseline.py \
  tests/test_logging.py \
  tests/test_llm.py \
  tests/test_harness.py \
  tests/test_baseline.py \
  docs/superpowers/specs/2026-04-23-trajectory-logging-design.md \
  docs/superpowers/plans/2026-04-23-trajectory-logging-day6.md

git commit -m "$(cat <<'EOF'
Day 6: trajectory logging

TrajectoryLogger and LoggingLLMClient in src/mindframe/logging.py
capture per-LLM-call records into a single duckdb llm_calls table
keyed by (run_id, agent_role, turn_index, step_index). The decorator
wraps any LLMClient (production or stub) so mindframe and baseline
runs produce byte-comparable trajectory data. AnthropicLLMClient gains
a last_usage attribute populated from the SDK's response.usage block;
the logger reads it via getattr so non-Anthropic inners write NULL for
token columns. Harness and BaselineHarness gain an additive
on_turn_complete callback fired at turn boundaries; harnesses do not
import logging, keeping the seam clean.
EOF
)"
```

- [ ] **Step 7: Verify the commit landed cleanly**

Run: `git log --oneline -6 && git status`
Expected: top commit is `Day 6: trajectory logging`; working tree clean.

---

## Verification (end-to-end)

- 87 Day-5 tests still pass unchanged (the new kwargs default to `None` and `last_usage` defaults to `None`).
- `tests/test_logging.py` covers: schema creation, lifecycle (close + context manager), single-row write, step_index increment, bump_turn behavior, agent_role recording, latency capture, last_usage propagation, no-write-on-error, JSON payload round-trip.
- `tests/test_llm.py` adds: `last_usage` defaults to `None`; populated from SDK response after `.call`.
- `tests/test_harness.py` adds: `on_turn_complete` fires on cortex+save (count == step_count); default `None` works.
- `tests/test_baseline.py` adds: `on_turn_complete` fires on each non-finish turn append; default `None` works.
- `ruff` clean (line length 100), `mypy --strict` clean across `src/` + `tests/` (22 source files).
- Domain-leak grep clean.
- Day-1 `AgentState`/`Evidence` grep clean.
- Single `Day 6: trajectory logging` commit landed.

---

## Self-review notes

- **Spec coverage:** `TrajectoryLogger` schema + lifecycle (Task 2), `LoggingLLMClient` decorator + token capture + bump_turn (Task 3), `AnthropicLLMClient.last_usage` (Task 1), `Harness.on_turn_complete` (Task 4), `BaselineHarness.on_turn_complete` (Task 5), no-write-on-error semantics (Task 3 — `test_logging_llm_client_does_not_record_on_inner_exception`), JSON round-trip (Task 3 — `test_logging_llm_client_preserves_message_and_tool_payloads`), exports (Tasks 2 + 3), domain-genericity (Task 6 grep step).
- **Placeholder scan:** every code step has actual code; every command shows the exact invocation; no "TBD" / "implement later" / "similar to Task N" patterns.
- **Type consistency:** `TrajectoryLogger.record_call` keyword names match across the class definition, `LoggingLLMClient.call` site, and tests. `LoggingLLMClient.__init__` signature (`*, inner: LLMClient, sink: TrajectoryLogger, run_id: str, agent_role: str`) matches the spec. The `usage` dict keys (`input_tokens`, `output_tokens`, `cache_creation_input_tokens`, `cache_read_input_tokens`) match between `_extract_usage` (Task 1), the schema (Task 2), and `record_call` (Task 2). `on_turn_complete` kwarg name + type (`Callable[[], None] | None = None`) match across `Harness` (Task 4) and `BaselineHarness` (Task 5). `AnthropicLLMClient.last_usage` is a public attribute (no underscore prefix) so external consumers (`LoggingLLMClient`) can `getattr` it cleanly.
