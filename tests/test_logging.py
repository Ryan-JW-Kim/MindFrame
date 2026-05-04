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
        row[1] for row in conn.execute("PRAGMA table_info('llm_calls')").fetchall()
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
    inner = FakeLLMClient(responses=[_trivial_response("ok")], sleep_seconds=0.1)
    wrapped = LoggingLLMClient(inner=inner, sink=logger, run_id="r1", agent_role="agent")

    wrapped.call(system="s", messages=[{"role": "user", "content": "x"}], tools=[])
    logger.close()

    conn = duckdb.connect(str(db_path), read_only=True)
    latency_row = conn.execute("SELECT latency_ms FROM llm_calls").fetchone()
    conn.close()

    assert latency_row is not None
    (latency_ms,) = latency_row
    assert latency_ms is not None
    assert latency_ms >= 50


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
    count_row = conn.execute("SELECT COUNT(*) FROM llm_calls").fetchone()
    conn.close()
    assert count_row is not None
    (count,) = count_row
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
    assert row is not None
    assert _json.loads(row[0]) == msgs
    assert _json.loads(row[1]) == tools
    assert _json.loads(row[2]) == [
        {"id": "t1", "name": "echo", "arguments": {"text": "hi"}}
    ]
