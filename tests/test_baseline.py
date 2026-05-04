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
    assert len(stub.calls) == 2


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
