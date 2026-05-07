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
    assert load_calls(logger, "rid") == []


def test_run_comparison_runs_mindframe_first(tmp_path: Path) -> None:
    """Mindframe error stops the orchestrator before baseline runs."""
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

    assert len(stub.responses) == 0


def test_run_comparison_propagates_baseline_error(tmp_path: Path) -> None:
    """Mindframe finishes; baseline errors; mindframe state is fully persisted."""
    from mindframe import run_comparison

    brain = Brain(tmp_path / "brain")
    store = StateStore(tmp_path / "store.db")
    logger = TrajectoryLogger(tmp_path / "trajectory.duckdb")
    stub = StubLLM(
        responses=[
            _finish_response("mf-done"),
            LLMResponse(text="thinking", tool_calls=(), stop_reason="end_turn"),
        ]
    )

    with pytest.raises(RuntimeError):
        run_comparison(
            MindState(goal="g", mindstate=""),
            llm=stub, brain=brain, app_tools=[_echo_tool()],
            store=store, logger=logger, run_id="rid",
        )
    logger.close()

    history = store.history("rid-mindframe")
    assert len(history) == 1
    assert history[0][0] == 0


def test_run_comparison_logs_correct_agent_roles(tmp_path: Path) -> None:
    """Mindframe runs Agent + Cortex (one turn each), baseline runs Agent only."""
    from mindframe import run_comparison, summarize_run

    brain = Brain(tmp_path / "brain")
    store = StateStore(tmp_path / "store.db")
    logger = TrajectoryLogger(tmp_path / "trajectory.duckdb")
    stub = StubLLM(
        responses=[
            LLMResponse(
                text="",
                tool_calls=(ToolCall(id="e1", name="echo", arguments={"text": "a"}),),
                stop_reason="tool_use",
            ),
            LLMResponse(
                text="",
                tool_calls=(
                    ToolCall(id="m1", name="submit_mindstate",
                             arguments={"mindstate": "post-1"}),
                ),
                stop_reason="tool_use",
            ),
            _finish_response("mf-done"),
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
            LLMResponse(
                text="",
                tool_calls=(ToolCall(id="e1", name="echo", arguments={"text": "a"}),),
                stop_reason="tool_use",
            ),
            LLMResponse(
                text="",
                tool_calls=(
                    ToolCall(id="m1", name="submit_mindstate",
                             arguments={"mindstate": "post-1"}),
                ),
                stop_reason="tool_use",
            ),
            _finish_response("mf-done"),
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

    systems = [call["system"] for call in stub.calls]
    assert "DOMAIN_MARKER" not in systems[0]
    assert "DOMAIN_MARKER" in systems[1]
    assert "DOMAIN_MARKER" not in systems[2]
    assert "DOMAIN_MARKER" not in systems[3]


# ------------------------------------------------------------------
# app_tools_factory (Day 10)
# ------------------------------------------------------------------


def test_run_comparison_factory_called_per_side(tmp_path: Path) -> None:
    """Factory is invoked once per side, with each side getting a fresh list."""
    from mindframe import run_comparison

    brain = Brain(tmp_path / "brain")
    store = StateStore(tmp_path / "store.db")
    logger = TrajectoryLogger(tmp_path / "trajectory.duckdb")
    stub = StubLLM(responses=[_finish_response("mf-done"), _finish_response("bl-done")])

    built: list[list[AppTool]] = []

    def factory() -> list[AppTool]:
        tools = [_echo_tool()]
        built.append(tools)
        return tools

    run_comparison(
        MindState(goal="g", mindstate=""),
        llm=stub,
        brain=brain,
        app_tools_factory=factory,
        store=store,
        logger=logger,
        run_id="rid",
        max_turns=2,
    )
    assert len(built) == 2
    assert built[0] is not built[1]


def test_run_comparison_rejects_both_app_tools_and_factory(tmp_path: Path) -> None:
    """Passing both app_tools and app_tools_factory raises before any LLM call."""
    from mindframe import run_comparison

    brain = Brain(tmp_path / "brain")
    store = StateStore(tmp_path / "store.db")
    logger = TrajectoryLogger(tmp_path / "trajectory.duckdb")
    stub = StubLLM(responses=[])  # no responses; should never be called

    with pytest.raises(ValueError, match="exactly one"):
        run_comparison(
            MindState(goal="g", mindstate=""),
            llm=stub,
            brain=brain,
            app_tools=[_echo_tool()],
            app_tools_factory=lambda: [_echo_tool()],
            store=store,
            logger=logger,
            run_id="rid",
            max_turns=2,
        )


def test_run_comparison_rejects_neither_app_tools_nor_factory(tmp_path: Path) -> None:
    """Passing neither app_tools nor app_tools_factory raises before any LLM call."""
    from mindframe import run_comparison

    brain = Brain(tmp_path / "brain")
    store = StateStore(tmp_path / "store.db")
    logger = TrajectoryLogger(tmp_path / "trajectory.duckdb")
    stub = StubLLM(responses=[])

    with pytest.raises(ValueError, match="exactly one"):
        run_comparison(
            MindState(goal="g", mindstate=""),
            llm=stub,
            brain=brain,
            store=store,
            logger=logger,
            run_id="rid",
            max_turns=2,
        )
