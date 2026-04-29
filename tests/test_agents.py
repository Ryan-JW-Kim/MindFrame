"""Unit tests for Initializer / Agent / Cortex against a stub LLM client."""

from __future__ import annotations

from typing import Any, Callable

import pytest

from tests.conftest import StubLLM

from mindframe import AgentTurn, LLMResponse
from mindframe.agents import AppTool


def test_types_construct() -> None:
    from mindframe import (
        AgentTurn,
        BrainReadRecord,
        LLMResponse,
        ToolCall,
    )

    tc = ToolCall(id="t1", name="read_memory", arguments={"path": "a.md"})
    assert tc.id == "t1"
    assert tc.name == "read_memory"
    assert tc.arguments == {"path": "a.md"}

    resp = LLMResponse(text="hi", tool_calls=(tc,), stop_reason="tool_use")
    assert resp.text == "hi"
    assert resp.tool_calls == (tc,)
    assert resp.stop_reason == "tool_use"

    rec = BrainReadRecord(tool="read_memory", arguments={"path": "a.md"}, result="contents")
    turn = AgentTurn(
        reasoning="I will read the memory",
        brain_reads=(rec,),
        terminal_tool="finish",
        terminal_input={"summary": "done"},
        terminal_result="done",
    )
    assert turn.terminal_tool == "finish"
    assert turn.brain_reads == (rec,)


def test_llm_client_protocol_accepts_minimal_impl() -> None:
    from mindframe import LLMClient, LLMResponse

    class Minimal:
        def call(
            self,
            *,
            system: str,
            messages: list[dict[str, Any]],
            tools: list[dict[str, Any]],
        ) -> LLMResponse:
            return LLMResponse(text="", tool_calls=(), stop_reason="end_turn")

    client: LLMClient = Minimal()
    resp = client.call(system="x", messages=[], tools=[])
    assert resp.stop_reason == "end_turn"


def test_library_tool_schemas_valid() -> None:
    from mindframe.tools import FINISH_TOOL, SET_GOAL_TOOL, SUBMIT_MINDSTATE_TOOL

    for schema in (SET_GOAL_TOOL, SUBMIT_MINDSTATE_TOOL, FINISH_TOOL):
        assert "name" in schema
        assert "description" in schema
        assert "input_schema" in schema
        assert schema["input_schema"]["type"] == "object"
        assert set(schema["input_schema"]["required"]) <= set(
            schema["input_schema"]["properties"].keys()
        )

    assert SET_GOAL_TOOL["name"] == "set_goal"
    assert SUBMIT_MINDSTATE_TOOL["name"] == "submit_mindstate"
    assert FINISH_TOOL["name"] == "finish"


def test_brain_tool_surfaces_compose_correctly() -> None:
    from mindframe.tools import BRAIN_FULL_TOOLS, BRAIN_READ_ONLY_TOOLS

    read_names = {t["name"] for t in BRAIN_READ_ONLY_TOOLS}
    full_names = {t["name"] for t in BRAIN_FULL_TOOLS}

    assert read_names == {"read_memory", "list_memory", "grep_memory"}
    assert full_names == read_names | {"write_memory", "archive_memory"}


def test_dispatch_brain_tool_reads_and_writes(tmp_path: Any) -> None:
    from mindframe import Brain, ToolCall
    from mindframe.tools import dispatch_brain_tool

    brain = Brain(tmp_path / "brain")
    brain.write_memory("a.md", "hello")

    read = dispatch_brain_tool(
        brain, ToolCall(id="1", name="read_memory", arguments={"path": "a.md"})
    )
    assert read == "hello"

    listed = dispatch_brain_tool(brain, ToolCall(id="2", name="list_memory", arguments={}))
    assert "a.md" in listed

    write_result = dispatch_brain_tool(
        brain, ToolCall(id="3", name="write_memory", arguments={"path": "b.md", "body": "world"})
    )
    assert "b.md" in write_result
    assert brain.read_memory("b.md") == "world"

    grep_result = dispatch_brain_tool(
        brain, ToolCall(id="4", name="grep_memory", arguments={"pattern": "hello"})
    )
    assert "a.md" in grep_result

    archive_result = dispatch_brain_tool(
        brain,
        ToolCall(
            id="5",
            name="archive_memory",
            arguments={"path": "a.md", "justification": "obsolete"},
        ),
    )
    assert "a.md" in archive_result
    assert brain.list_memory() == ["b.md"]


def test_dispatch_brain_tool_rejects_unknown() -> None:
    from mindframe import Brain, ToolCall
    from mindframe.tools import dispatch_brain_tool
    from pathlib import Path

    brain = Brain(Path("."))  # won't be used; the error path short-circuits
    with pytest.raises(ValueError, match="Unknown Brain tool"):
        dispatch_brain_tool(brain, ToolCall(id="x", name="not_a_tool", arguments={}))


def test_stub_llm_returns_responses_in_order() -> None:
    from mindframe import LLMResponse, ToolCall

    r1 = LLMResponse(text="first", tool_calls=(), stop_reason="end_turn")
    r2 = LLMResponse(
        text="",
        tool_calls=(ToolCall(id="t", name="finish", arguments={"summary": "done"}),),
        stop_reason="tool_use",
    )
    stub = StubLLM(responses=[r1, r2])
    assert stub.call(system="s", messages=[], tools=[]) is r1
    assert stub.call(system="s", messages=[], tools=[]) is r2
    assert len(stub.calls) == 2
    assert stub.calls[0]["system"] == "s"


def test_stub_llm_raises_when_exhausted() -> None:
    stub = StubLLM(responses=[])
    with pytest.raises(AssertionError, match="ran out of scripted responses"):
        stub.call(system="", messages=[], tools=[])


# ------------------------------------------------------------------
# Cortex
# ------------------------------------------------------------------


def _agent_turn_stub() -> "AgentTurn":
    from mindframe import AgentTurn, BrainReadRecord

    return AgentTurn(
        reasoning="I considered X and decided to call foo",
        brain_reads=(BrainReadRecord(tool="list_memory", arguments={}, result="how_to/a.md"),),
        terminal_tool="foo",
        terminal_input={"arg": 1},
        terminal_result="foo-result",
    )


def test_cortex_happy_path(tmp_path: Any) -> None:
    from mindframe import Brain, LLMResponse, MindState, ToolCall
    from mindframe.agents import Cortex

    brain = Brain(tmp_path / "brain")
    stub = StubLLM(
        responses=[
            LLMResponse(
                text="Synthesizing...",
                tool_calls=(
                    ToolCall(
                        id="m1",
                        name="submit_mindstate",
                        arguments={"mindstate": "turn 1 done; watching for Y"},
                    ),
                ),
                stop_reason="tool_use",
            )
        ]
    )
    cortex = Cortex(llm=stub, brain=brain)

    prior = MindState(goal="g", mindstate="prior")
    new_state = cortex.run(prior, _agent_turn_stub())

    assert new_state.goal == "g"  # goal is preserved
    assert new_state.mindstate == "turn 1 done; watching for Y"
    assert len(stub.calls) == 1


def test_cortex_uses_brain_then_terminates(tmp_path: Any) -> None:
    from mindframe import Brain, LLMResponse, MindState, ToolCall
    from mindframe.agents import Cortex

    brain = Brain(tmp_path / "brain")
    brain.write_memory("how_to/x.md", "# how to x\n\nbody")

    stub = StubLLM(
        responses=[
            LLMResponse(
                text="",
                tool_calls=(
                    ToolCall(id="r1", name="read_memory", arguments={"path": "how_to/x.md"}),
                ),
                stop_reason="tool_use",
            ),
            LLMResponse(
                text="",
                tool_calls=(
                    ToolCall(
                        id="w1",
                        name="write_memory",
                        arguments={"path": "notes/x.md", "body": "note"},
                    ),
                ),
                stop_reason="tool_use",
            ),
            LLMResponse(
                text="",
                tool_calls=(
                    ToolCall(
                        id="m1",
                        name="submit_mindstate",
                        arguments={"mindstate": "see notes/x.md"},
                    ),
                ),
                stop_reason="tool_use",
            ),
        ]
    )
    cortex = Cortex(llm=stub, brain=brain)
    new_state = cortex.run(MindState(goal="g", mindstate=""), _agent_turn_stub())

    assert new_state.mindstate == "see notes/x.md"
    assert brain.read_memory("notes/x.md") == "note"
    assert len(stub.calls) == 3


def test_cortex_respects_step_cap(tmp_path: Any) -> None:
    from mindframe import Brain, LLMResponse, MindState, ToolCall
    from mindframe.agents import Cortex

    brain = Brain(tmp_path / "brain")
    brain.write_memory("a.md", "x")
    # LLM keeps calling read_memory forever; never submits.
    looping = LLMResponse(
        text="",
        tool_calls=(ToolCall(id="r", name="read_memory", arguments={"path": "a.md"}),),
        stop_reason="tool_use",
    )
    stub = StubLLM(responses=[looping, looping, looping])
    cortex = Cortex(llm=stub, brain=brain, max_steps=3)

    with pytest.raises(RuntimeError, match="max_steps=3"):
        cortex.run(MindState(goal="g", mindstate=""), _agent_turn_stub())


def test_cortex_dispatches_brain_write_co_emitted_with_submit(tmp_path: Any) -> None:
    """When a single response contains [write_memory, submit_mindstate], the write must
    execute AND the mindstate must commit — neither silently dropped."""
    from mindframe import Brain, LLMResponse, MindState, ToolCall
    from mindframe.agents import Cortex

    brain = Brain(tmp_path / "brain")
    stub = StubLLM(
        responses=[
            LLMResponse(
                text="",
                tool_calls=(
                    ToolCall(
                        id="w",
                        name="write_memory",
                        arguments={"path": "notes/x.md", "body": "persisted"},
                    ),
                    ToolCall(
                        id="m",
                        name="submit_mindstate",
                        arguments={"mindstate": "committed"},
                    ),
                ),
                stop_reason="tool_use",
            )
        ]
    )
    cortex = Cortex(llm=stub, brain=brain)
    state = cortex.run(MindState(goal="g", mindstate=""), _agent_turn_stub())

    assert state.mindstate == "committed"
    assert brain.read_memory("notes/x.md") == "persisted"


def test_cortex_rejects_no_tool_calls(tmp_path: Any) -> None:
    from mindframe import Brain, LLMResponse, MindState
    from mindframe.agents import Cortex

    brain = Brain(tmp_path / "brain")
    stub = StubLLM(
        responses=[LLMResponse(text="I'm thinking", tool_calls=(), stop_reason="end_turn")]
    )
    cortex = Cortex(llm=stub, brain=brain)

    with pytest.raises(RuntimeError, match="did not terminate"):
        cortex.run(MindState(goal="g", mindstate=""), _agent_turn_stub())


def test_cortex_system_prompt_includes_domain_addendum(tmp_path: Any) -> None:
    from mindframe import Brain, LLMResponse, MindState, ToolCall
    from mindframe.agents import Cortex

    brain = Brain(tmp_path / "brain")
    stub = StubLLM(
        responses=[
            LLMResponse(
                text="",
                tool_calls=(
                    ToolCall(id="m", name="submit_mindstate", arguments={"mindstate": "x"}),
                ),
                stop_reason="tool_use",
            )
        ]
    )
    cortex = Cortex(llm=stub, brain=brain, domain_addendum="DOMAIN_X_MARKER")
    cortex.run(MindState(goal="g", mindstate=""), _agent_turn_stub())

    assert "DOMAIN_X_MARKER" in stub.calls[0]["system"]


def test_cortex_tool_surface_is_full_brain_plus_submit(tmp_path: Any) -> None:
    from mindframe import Brain, LLMResponse, MindState, ToolCall
    from mindframe.agents import Cortex

    brain = Brain(tmp_path / "brain")
    stub = StubLLM(
        responses=[
            LLMResponse(
                text="",
                tool_calls=(
                    ToolCall(id="m", name="submit_mindstate", arguments={"mindstate": "x"}),
                ),
                stop_reason="tool_use",
            )
        ]
    )
    cortex = Cortex(llm=stub, brain=brain)
    cortex.run(MindState(goal="g", mindstate=""), _agent_turn_stub())

    tool_names = {t["name"] for t in stub.calls[0]["tools"]}
    assert tool_names == {
        "read_memory",
        "list_memory",
        "grep_memory",
        "write_memory",
        "archive_memory",
        "submit_mindstate",
    }


# ------------------------------------------------------------------
# Agent
# ------------------------------------------------------------------


def test_agent_finish_path(tmp_path: Any, echo_tool: AppTool) -> None:
    from mindframe import Brain, LLMResponse, MindState, ToolCall
    from mindframe.agents import Agent

    brain = Brain(tmp_path / "brain")
    stub = StubLLM(
        responses=[
            LLMResponse(
                text="goal achieved",
                tool_calls=(ToolCall(id="f", name="finish", arguments={"summary": "all done"}),),
                stop_reason="tool_use",
            )
        ]
    )
    agent = Agent(llm=stub, brain=brain, app_tools=[echo_tool])
    turn = agent.run(MindState(goal="g", mindstate="plan"))

    assert turn.terminal_tool == "finish"
    assert turn.terminal_input == {"summary": "all done"}
    assert turn.terminal_result == "all done"
    assert turn.reasoning == "goal achieved"
    assert turn.brain_reads == ()


def test_agent_app_tool_dispatch(tmp_path: Any, echo_tool: AppTool) -> None:
    from mindframe import Brain, LLMResponse, MindState, ToolCall
    from mindframe.agents import Agent

    brain = Brain(tmp_path / "brain")
    stub = StubLLM(
        responses=[
            LLMResponse(
                text="calling echo",
                tool_calls=(ToolCall(id="e", name="echo", arguments={"text": "hi"}),),
                stop_reason="tool_use",
            )
        ]
    )
    agent = Agent(llm=stub, brain=brain, app_tools=[echo_tool])
    turn = agent.run(MindState(goal="g", mindstate=""))

    assert turn.terminal_tool == "echo"
    assert turn.terminal_input == {"text": "hi"}
    assert turn.terminal_result == "echoed: hi"


def test_agent_brain_reads_recorded(tmp_path: Any, echo_tool: AppTool) -> None:
    from mindframe import Brain, LLMResponse, MindState, ToolCall
    from mindframe.agents import Agent

    brain = Brain(tmp_path / "brain")
    brain.write_memory("notes/plan.md", "step 1: echo")

    stub = StubLLM(
        responses=[
            LLMResponse(
                text="check the plan",
                tool_calls=(
                    ToolCall(id="r", name="read_memory", arguments={"path": "notes/plan.md"}),
                ),
                stop_reason="tool_use",
            ),
            LLMResponse(
                text="now echo",
                tool_calls=(ToolCall(id="e", name="echo", arguments={"text": "hi"}),),
                stop_reason="tool_use",
            ),
        ]
    )
    agent = Agent(llm=stub, brain=brain, app_tools=[echo_tool])
    turn = agent.run(MindState(goal="g", mindstate=""))

    assert len(turn.brain_reads) == 1
    assert turn.brain_reads[0].tool == "read_memory"
    assert turn.brain_reads[0].arguments == {"path": "notes/plan.md"}
    assert turn.brain_reads[0].result == "step 1: echo"
    assert "check the plan" in turn.reasoning
    assert "now echo" in turn.reasoning


def test_agent_records_brain_read_co_emitted_with_finish(tmp_path: Any, echo_tool: AppTool) -> None:
    """When a single response contains [read_memory, finish], the brain read must be
    recorded in AgentTurn AND finish must terminate — the read must not be silently dropped."""
    from mindframe import Brain, LLMResponse, MindState, ToolCall
    from mindframe.agents import Agent

    brain = Brain(tmp_path / "brain")
    brain.write_memory("plan.md", "plan body")

    stub = StubLLM(
        responses=[
            LLMResponse(
                text="checking plan then finishing",
                tool_calls=(
                    ToolCall(id="r", name="read_memory", arguments={"path": "plan.md"}),
                    ToolCall(id="f", name="finish", arguments={"summary": "done"}),
                ),
                stop_reason="tool_use",
            )
        ]
    )
    agent = Agent(llm=stub, brain=brain, app_tools=[echo_tool])
    turn = agent.run(MindState(goal="g", mindstate=""))

    assert turn.terminal_tool == "finish"
    assert turn.terminal_result == "done"
    assert len(turn.brain_reads) == 1
    assert turn.brain_reads[0].tool == "read_memory"
    assert turn.brain_reads[0].result == "plan body"


def test_agent_tool_surface_excludes_brain_writes(tmp_path: Any, echo_tool: AppTool) -> None:
    from mindframe import Brain, LLMResponse, MindState, ToolCall
    from mindframe.agents import Agent

    brain = Brain(tmp_path / "brain")
    stub = StubLLM(
        responses=[
            LLMResponse(
                text="",
                tool_calls=(ToolCall(id="f", name="finish", arguments={"summary": ""}),),
                stop_reason="tool_use",
            )
        ]
    )
    agent = Agent(llm=stub, brain=brain, app_tools=[echo_tool])
    agent.run(MindState(goal="g", mindstate=""))

    tool_names = {t["name"] for t in stub.calls[0]["tools"]}
    assert "write_memory" not in tool_names
    assert "archive_memory" not in tool_names
    # But read tools + echo + finish must be there
    assert {"read_memory", "list_memory", "grep_memory", "echo", "finish"} <= tool_names


def test_agent_rejects_write_attempt(tmp_path: Any, echo_tool: AppTool) -> None:
    """If the LLM tries to call a write tool despite it not being offered,
    the Agent returns a tool_result error and keeps looping."""
    from mindframe import Brain, LLMResponse, MindState, ToolCall
    from mindframe.agents import Agent

    brain = Brain(tmp_path / "brain")
    stub = StubLLM(
        responses=[
            LLMResponse(
                text="",
                tool_calls=(
                    ToolCall(id="w", name="write_memory", arguments={"path": "x", "body": ""}),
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
    turn = agent.run(MindState(goal="g", mindstate=""))
    assert turn.terminal_tool == "finish"


def test_agent_respects_step_cap(tmp_path: Any, echo_tool: AppTool) -> None:
    from mindframe import Brain, LLMResponse, MindState, ToolCall
    from mindframe.agents import Agent

    brain = Brain(tmp_path / "brain")
    brain.write_memory("x.md", "x")
    looping = LLMResponse(
        text="",
        tool_calls=(ToolCall(id="r", name="read_memory", arguments={"path": "x.md"}),),
        stop_reason="tool_use",
    )
    stub = StubLLM(responses=[looping, looping, looping])
    agent = Agent(llm=stub, brain=brain, app_tools=[echo_tool], max_steps=3)

    with pytest.raises(RuntimeError, match="max_steps=3"):
        agent.run(MindState(goal="g", mindstate=""))


def test_agent_has_no_domain_addendum_kwarg() -> None:
    """Agent's library prompt is fixed; domain context reaches Agent only via the mindstate."""
    from mindframe.agents import Agent
    import inspect

    sig = inspect.signature(Agent.__init__)
    assert "domain_addendum" not in sig.parameters


# ------------------------------------------------------------------
# Initializer
# ------------------------------------------------------------------


def _scripted_user(replies: list[str]) -> Callable[[str], str]:
    """Return a user_input callable that yields scripted replies in order."""

    iter_replies = iter(replies)

    def _input(_assistant_message: str) -> str:
        try:
            return next(iter_replies)
        except StopIteration as exc:
            raise AssertionError("user_input exhausted scripted replies") from exc

    return _input


def test_initializer_happy_path(tmp_path: Any) -> None:
    from mindframe import Brain, LLMResponse, ToolCall
    from mindframe.agents import Initializer

    brain = Brain(tmp_path / "brain")
    stub = StubLLM(
        responses=[
            LLMResponse(
                text="What's your goal?",
                tool_calls=(),
                stop_reason="end_turn",
            ),
            LLMResponse(
                text="",
                tool_calls=(ToolCall(id="g", name="set_goal", arguments={"goal": "solve X"}),),
                stop_reason="tool_use",
            ),
            LLMResponse(
                text="",
                tool_calls=(
                    ToolCall(
                        id="m",
                        name="submit_mindstate",
                        arguments={"mindstate": "ready to begin solving X"},
                    ),
                ),
                stop_reason="tool_use",
            ),
        ]
    )
    user = _scripted_user(["solve X"])

    init = Initializer(llm=stub, brain=brain, user_input=user)
    state = init.run(opening_message="hi")

    assert state.goal == "solve X"
    assert state.mindstate == "ready to begin solving X"


def test_initializer_errors_if_submit_without_set_goal(tmp_path: Any) -> None:
    from mindframe import Brain, LLMResponse, ToolCall
    from mindframe.agents import Initializer

    brain = Brain(tmp_path / "brain")
    stub = StubLLM(
        responses=[
            LLMResponse(
                text="",
                tool_calls=(
                    ToolCall(
                        id="m",
                        name="submit_mindstate",
                        arguments={"mindstate": "jumping ahead"},
                    ),
                ),
                stop_reason="tool_use",
            )
        ]
    )
    user = _scripted_user([])
    init = Initializer(llm=stub, brain=brain, user_input=user)

    with pytest.raises(RuntimeError, match="submit_mindstate before set_goal"):
        init.run(opening_message="hi")


def test_initializer_respects_max_turns(tmp_path: Any) -> None:
    from mindframe import Brain, LLMResponse
    from mindframe.agents import Initializer

    brain = Brain(tmp_path / "brain")
    looping = LLMResponse(text="tell me more", tool_calls=(), stop_reason="end_turn")
    stub = StubLLM(responses=[looping, looping, looping])
    user = _scripted_user(["more", "more"])

    init = Initializer(llm=stub, brain=brain, user_input=user, max_turns=3)
    with pytest.raises(RuntimeError, match="max_turns=3"):
        init.run(opening_message="hi")


def test_initializer_system_prompt_includes_domain_addendum(tmp_path: Any) -> None:
    from mindframe import Brain, LLMResponse, ToolCall
    from mindframe.agents import Initializer

    brain = Brain(tmp_path / "brain")
    stub = StubLLM(
        responses=[
            LLMResponse(
                text="",
                tool_calls=(ToolCall(id="g", name="set_goal", arguments={"goal": "g"}),),
                stop_reason="tool_use",
            ),
            LLMResponse(
                text="",
                tool_calls=(
                    ToolCall(
                        id="m",
                        name="submit_mindstate",
                        arguments={"mindstate": "ready"},
                    ),
                ),
                stop_reason="tool_use",
            ),
        ]
    )
    user = _scripted_user([])
    init = Initializer(llm=stub, brain=brain, user_input=user, domain_addendum="DOMAIN_INIT_MARKER")
    init.run(opening_message="hi")

    assert "DOMAIN_INIT_MARKER" in stub.calls[0]["system"]


def test_initializer_tool_surface_has_full_brain_and_set_goal(tmp_path: Any) -> None:
    from mindframe import Brain, LLMResponse, ToolCall
    from mindframe.agents import Initializer

    brain = Brain(tmp_path / "brain")
    stub = StubLLM(
        responses=[
            LLMResponse(
                text="",
                tool_calls=(ToolCall(id="g", name="set_goal", arguments={"goal": "g"}),),
                stop_reason="tool_use",
            ),
            LLMResponse(
                text="",
                tool_calls=(
                    ToolCall(id="m", name="submit_mindstate", arguments={"mindstate": "m"}),
                ),
                stop_reason="tool_use",
            ),
        ]
    )
    init = Initializer(llm=stub, brain=brain, user_input=_scripted_user([]))
    init.run(opening_message="hi")

    names = {t["name"] for t in stub.calls[0]["tools"]}
    assert names == {
        "read_memory",
        "list_memory",
        "grep_memory",
        "write_memory",
        "archive_memory",
        "set_goal",
        "submit_mindstate",
    }


def test_initializer_can_use_brain_during_alignment(tmp_path: Any) -> None:
    from mindframe import Brain, LLMResponse, ToolCall
    from mindframe.agents import Initializer

    brain = Brain(tmp_path / "brain")
    brain.write_memory("objectives/prior.md", "prior context")

    stub = StubLLM(
        responses=[
            LLMResponse(
                text="",
                tool_calls=(
                    ToolCall(id="r", name="read_memory", arguments={"path": "objectives/prior.md"}),
                ),
                stop_reason="tool_use",
            ),
            LLMResponse(
                text="",
                tool_calls=(
                    ToolCall(
                        id="w",
                        name="write_memory",
                        arguments={"path": "objectives/new.md", "body": "new plan"},
                    ),
                ),
                stop_reason="tool_use",
            ),
            LLMResponse(
                text="",
                tool_calls=(ToolCall(id="g", name="set_goal", arguments={"goal": "g"}),),
                stop_reason="tool_use",
            ),
            LLMResponse(
                text="",
                tool_calls=(
                    ToolCall(id="m", name="submit_mindstate", arguments={"mindstate": "m"}),
                ),
                stop_reason="tool_use",
            ),
        ]
    )
    init = Initializer(llm=stub, brain=brain, user_input=_scripted_user([]))
    state = init.run(opening_message="hi")

    assert state.goal == "g"
    assert brain.read_memory("objectives/new.md") == "new plan"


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


def test_agent_uses_default_renderer_when_render_context_omitted(
    tmp_path: Any, echo_tool: AppTool
) -> None:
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


def test_agent_honors_custom_render_context(tmp_path: Any, echo_tool: AppTool) -> None:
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
