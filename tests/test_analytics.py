"""Tests for the Day-7 analytics helpers (summarize_run, compare_runs, load_calls)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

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
    """Three rows with latencies [100, 200, 300] -> total=600, mean=200.0."""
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
    """cache_creation=100, cache_read=300 -> ratio = 0.75."""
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
    """All-NULL token columns (StubLLM-style) -> cache_hit_ratio is None."""
    from mindframe import summarize_run

    db_path = tmp_path / "trajectory.duckdb"
    logger = TrajectoryLogger(db_path)
    _record(logger, run_id="r1", turn_index=0, step_index=0)
    _record(logger, run_id="r1", turn_index=0, step_index=1)
    logger.close()

    summary = summarize_run(logger, "r1")
    assert summary["cache_hit_ratio"] is None


def test_summarize_run_token_nulls_coalesce_to_zero(tmp_path: Path) -> None:
    """Three rows with NULL token columns -> totals are 0, not None."""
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
    assert result["deltas"]["mean_latency_ms"] == 150.0


def test_compare_runs_derived_deltas_none_when_either_side_none(tmp_path: Path) -> None:
    """A is empty (mean_latency_ms None) -> delta for mean_latency_ms and cache_hit_ratio is None."""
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

    result = compare_runs(logger, "A", "B")

    assert result["a"]["mean_latency_ms"] is None
    assert result["b"]["mean_latency_ms"] == 100.0
    assert result["deltas"]["mean_latency_ms"] is None
    assert result["a"]["cache_hit_ratio"] is None
    assert result["b"]["cache_hit_ratio"] == 0.5
    assert result["deltas"]["cache_hit_ratio"] is None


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
