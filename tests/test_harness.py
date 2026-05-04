"""End-to-end tests for the Harness outer loop."""

from __future__ import annotations

from typing import Any

import pytest

from tests.conftest import StubLLM

from mindframe import (
    Brain,
    LLMResponse,
    MindState,
    StateStore,
    ToolCall,
)
from mindframe.agents import Agent, AppTool, Cortex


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


def test_harness_persists_initial_state_at_step_zero(tmp_path: Any, echo_tool: AppTool) -> None:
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
    tmp_path: Any, echo_tool: AppTool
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


def test_harness_finish_skips_cortex_for_terminal_turn(tmp_path: Any, echo_tool: AppTool) -> None:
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


def test_harness_max_turns_returns_none_summary(tmp_path: Any, echo_tool: AppTool) -> None:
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


def test_harness_propagates_agent_runtime_error(tmp_path: Any, echo_tool: AppTool) -> None:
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


def test_harness_propagates_cortex_runtime_error(tmp_path: Any, echo_tool: AppTool) -> None:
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


def test_harness_invokes_on_turn_complete_after_each_cortex_save(
    tmp_path: Any, echo_tool: AppTool
) -> None:
    """The hook fires once per completed Agent→Cortex→save cycle."""
    from mindframe import Harness

    brain = Brain(tmp_path / "brain")
    store = StateStore(tmp_path / "store.db")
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
            LLMResponse(
                text="",
                tool_calls=(ToolCall(id="e2", name="echo", arguments={"text": "b"}),),
                stop_reason="tool_use",
            ),
            LLMResponse(
                text="",
                tool_calls=(
                    ToolCall(id="m2", name="submit_mindstate",
                             arguments={"mindstate": "post-2"}),
                ),
                stop_reason="tool_use",
            ),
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

    harness = Harness(agent=agent, cortex=cortex, store=store, run_id="r1")
    result = harness.run(MindState(goal="g", mindstate="i"))

    assert result.step_count == 0
    assert result.finish_summary == "ok"
