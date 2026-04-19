"""Initializer, Agent, Cortex — the three LLM-backed agent classes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from mindframe.brain import Brain
from mindframe.state import MindState
from mindframe.tools import (
    BRAIN_FULL_TOOLS,
    BRAIN_READ_ONLY_TOOLS,
    FINISH_TOOL,
    SET_GOAL_TOOL,
    SUBMIT_MINDSTATE_TOOL,
    dispatch_brain_tool,
)
from mindframe.types import (
    AgentTurn,
    BrainReadRecord,
    LLMClient,
    LLMResponse,
    ToolCall,
)

# ------------------------------------------------------------------
# Shared helpers
# ------------------------------------------------------------------


def _response_as_blocks(response: LLMResponse) -> list[dict[str, Any]]:
    """Convert an ``LLMResponse`` into Anthropic-format content blocks.

    The returned list is what the assistant message carried in the
    conversation history so that the next LLM call sees the prior
    tool_use blocks and can be fed matching tool_result blocks.
    """
    blocks: list[dict[str, Any]] = []
    if response.text:
        blocks.append({"type": "text", "text": response.text})
    for tc in response.tool_calls:
        blocks.append(
            {
                "type": "tool_use",
                "id": tc.id,
                "name": tc.name,
                "input": tc.arguments,
            }
        )
    return blocks


def _find_tool_call(calls: tuple[ToolCall, ...], name: str) -> ToolCall | None:
    """Return the first ``ToolCall`` with the given name, or ``None``."""
    return next((c for c in calls if c.name == name), None)


# ------------------------------------------------------------------
# Cortex — reflective mode
# ------------------------------------------------------------------


_CORTEX_BASE_PROMPT = """\
You are a long-running agent with two cognitive modes. In action mode you \
choose tool calls that move you toward your goal; in reflective mode you \
rewrite your mindstate so your future self stays coherent across turns. \
Right now you are in reflective mode. You do not accumulate conversation \
history — your mindstate is your sole persistent working memory. Update it \
based on what just happened.

Your inputs this turn: your goal (pinned at run start), your prior \
mindstate (what you wrote last turn), and your own turn just completed \
(your reasoning, any brain reads, and the terminal tool call + its \
result). Your Brain is available via tools.

Your Brain is your long-term memory. Consult it with read_memory, \
list_memory, grep_memory. Persist durable insights with write_memory. \
When a prior memory is wrong or superseded, use archive_memory with a \
short justification — nothing is ever truly lost, just moved out of live \
thinking. Your mindstate should not restate what's already in your Brain \
— reference by path instead.

Call submit_mindstate(mindstate: str) exactly once to commit your new \
state of mind.

Avoid: accumulating instead of synthesizing; copying raw tool output into \
the mindstate; restating the goal (it is pinned separately); dropping \
critical context that is still load-bearing; writing an ambiguous \
mindstate — state clearly what you should do next and what you are \
watching for."""


class Cortex:
    """Reflective-mode agent: regenerates the mindstate each turn.

    Given the prior ``MindState`` and the ``AgentTurn`` that just
    executed, Cortex runs a tool-use loop over the Brain and terminates
    by calling ``submit_mindstate`` with the new mindstate string.
    """

    def __init__(
        self,
        *,
        llm: LLMClient,
        brain: Brain,
        domain_addendum: str = "",
        max_steps: int = 15,
    ) -> None:
        self._llm = llm
        self._brain = brain
        self._domain_addendum = domain_addendum
        self._max_steps = max_steps

    def run(self, prior_state: MindState, agent_turn: AgentTurn) -> MindState:
        """Regenerate the mindstate. Returns a new ``MindState`` with the same goal."""
        system = self._system_prompt()
        tools = list(BRAIN_FULL_TOOLS) + [SUBMIT_MINDSTATE_TOOL]
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": self._format_turn(prior_state, agent_turn)}
        ]

        for _ in range(self._max_steps):
            response = self._llm.call(system=system, messages=messages, tools=tools)
            messages.append({"role": "assistant", "content": _response_as_blocks(response)})

            submit = _find_tool_call(response.tool_calls, "submit_mindstate")
            non_submit = tuple(tc for tc in response.tool_calls if tc.name != "submit_mindstate")

            # Dispatch any Brain operations first, so the same response can co-emit
            # a Brain write alongside submit_mindstate without losing the write.
            if non_submit:
                messages.append({"role": "user", "content": self._run_brain_tools(non_submit)})

            if submit is not None:
                new_mindstate = submit.arguments.get("mindstate")
                if not isinstance(new_mindstate, str):
                    raise RuntimeError(
                        "Cortex called submit_mindstate without a string mindstate argument"
                    )
                return MindState(goal=prior_state.goal, mindstate=new_mindstate)

            if not response.tool_calls:
                raise RuntimeError(
                    "Cortex produced no tool calls and did not terminate via submit_mindstate"
                )

        raise RuntimeError(f"Cortex exceeded max_steps={self._max_steps} without submit_mindstate")

    def _system_prompt(self) -> str:
        if self._domain_addendum:
            return f"{_CORTEX_BASE_PROMPT}\n\n{self._domain_addendum}"
        return _CORTEX_BASE_PROMPT

    def _format_turn(self, prior: MindState, turn: AgentTurn) -> str:
        brain_reads = (
            "\n".join(f"- {r.tool}({r.arguments}) -> {r.result!r}" for r in turn.brain_reads)
            or "(no brain reads)"
        )
        return (
            f"<goal>{prior.goal}</goal>\n\n"
            f"<prior_mindstate>\n{prior.mindstate}\n</prior_mindstate>\n\n"
            f"<agent_reasoning>\n{turn.reasoning}\n</agent_reasoning>\n\n"
            f"<brain_reads>\n{brain_reads}\n</brain_reads>\n\n"
            f"<terminal_action>\n"
            f"tool: {turn.terminal_tool}\n"
            f"input: {turn.terminal_input}\n"
            f"result: {turn.terminal_result}\n"
            f"</terminal_action>\n\n"
            f"Write the new mindstate now. Call submit_mindstate when ready."
        )

    def _run_brain_tools(self, calls: tuple[ToolCall, ...]) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for tc in calls:
            try:
                output = dispatch_brain_tool(self._brain, tc)
                results.append({"type": "tool_result", "tool_use_id": tc.id, "content": output})
            except (ValueError, FileNotFoundError, OSError) as exc:
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tc.id,
                        "content": f"Error: {exc}",
                        "is_error": True,
                    }
                )
        return results


# ------------------------------------------------------------------
# Agent — action mode
# ------------------------------------------------------------------


@dataclass(frozen=True)
class AppTool:
    """An application-provided tool exposed to the Agent.

    ``schema`` is the Anthropic-format tool schema the LLM sees;
    ``handler`` is the Python callable that executes the tool given its
    arguments and returns a stringified result that will be recorded as
    the terminal result of the Agent turn.
    """

    schema: dict[str, Any]
    handler: Callable[[dict[str, Any]], str]


_AGENT_BASE_PROMPT = """\
You are a long-running agent with two cognitive modes. Right now you are \
in action mode: pick the single next tool call that makes progress toward \
your goal. You do not accumulate conversation history across turns; the \
mindstate below is your working memory for this moment.

You see your goal, your current mindstate, and the tools available to \
you — tools that let you act on the outside world, tools that let you \
consult your Brain (read-only here), and a finish tool for when the goal \
is achieved.

You can consult your Brain via read_memory, list_memory, grep_memory. \
Don't try to write to the Brain in action mode — memory curation happens \
in reflective mode on your next turn. If you want to remember something, \
say so in your reasoning text; your reflective self will see it and \
decide what to persist.

End your turn with either an app tool call or finish(summary). Brief \
reasoning before the terminal tool call is expected — it surfaces intent \
for reflective mode.

Avoid: re-planning from scratch every turn; ignoring the mindstate; \
trying to curate Brain here; calling finish when uncertain; batching \
multiple app tools — one terminal action per turn."""


class Agent:
    """Action-mode agent: picks the next tool call given a mindstate.

    Runs a tool-use loop over app-provided tools plus Brain read tools.
    Terminates by calling an app tool or ``finish``. Brain writes and
    archives are never offered; if the LLM attempts one, a tool_result
    error is returned and the loop continues.
    """

    _READ_TOOL_NAMES = frozenset({"read_memory", "list_memory", "grep_memory"})

    def __init__(
        self,
        *,
        llm: LLMClient,
        brain: Brain,
        app_tools: list[AppTool],
        max_steps: int = 10,
    ) -> None:
        self._llm = llm
        self._brain = brain
        self._app_tools = list(app_tools)
        self._max_steps = max_steps
        self._app_tool_handlers: dict[str, Callable[[dict[str, Any]], str]] = {
            t.schema["name"]: t.handler for t in self._app_tools
        }

    def run(self, state: MindState) -> AgentTurn:
        """One Agent turn. Returns the full trajectory including terminal dispatch."""
        tools = [t.schema for t in self._app_tools] + list(BRAIN_READ_ONLY_TOOLS) + [FINISH_TOOL]
        messages: list[dict[str, Any]] = [{"role": "user", "content": self._format_state(state)}]
        reasoning_parts: list[str] = []
        brain_reads: list[BrainReadRecord] = []

        for _ in range(self._max_steps):
            response = self._llm.call(system=_AGENT_BASE_PROMPT, messages=messages, tools=tools)
            if response.text:
                reasoning_parts.append(response.text)
            messages.append({"role": "assistant", "content": _response_as_blocks(response)})

            if not response.tool_calls:
                raise RuntimeError(
                    "Agent produced no tool calls and did not terminate via finish or app tool"
                )

            # Identify the terminal tool (if any) up front so Brain reads in the
            # same response are always dispatched first — never silently dropped.
            terminal_tc = next(
                (
                    tc
                    for tc in response.tool_calls
                    if tc.name == "finish" or tc.name in self._app_tool_handlers
                ),
                None,
            )

            # Dispatch every non-terminal tool_use: Brain reads are recorded,
            # writes or unknown tools return a tool_result error.
            tool_results: list[dict[str, Any]] = []
            for tc in response.tool_calls:
                if tc is terminal_tc:
                    continue
                if tc.name not in self._READ_TOOL_NAMES:
                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": tc.id,
                            "content": (
                                f"Error: tool {tc.name!r} is not available in action mode; "
                                "writes are reflective-mode only"
                            ),
                            "is_error": True,
                        }
                    )
                    continue
                try:
                    output = dispatch_brain_tool(self._brain, tc)
                    brain_reads.append(
                        BrainReadRecord(tool=tc.name, arguments=dict(tc.arguments), result=output)
                    )
                    tool_results.append(
                        {"type": "tool_result", "tool_use_id": tc.id, "content": output}
                    )
                except (ValueError, FileNotFoundError, OSError) as exc:
                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": tc.id,
                            "content": f"Error: {exc}",
                            "is_error": True,
                        }
                    )

            if terminal_tc is None:
                messages.append({"role": "user", "content": tool_results})
                continue

            if terminal_tc.name == "finish":
                summary = str(terminal_tc.arguments.get("summary", ""))
                return AgentTurn(
                    reasoning="\n".join(reasoning_parts),
                    brain_reads=tuple(brain_reads),
                    terminal_tool="finish",
                    terminal_input=dict(terminal_tc.arguments),
                    terminal_result=summary,
                )

            handler = self._app_tool_handlers[terminal_tc.name]
            output = str(handler(dict(terminal_tc.arguments)))
            return AgentTurn(
                reasoning="\n".join(reasoning_parts),
                brain_reads=tuple(brain_reads),
                terminal_tool=terminal_tc.name,
                terminal_input=dict(terminal_tc.arguments),
                terminal_result=output,
            )

        raise RuntimeError(
            f"Agent exceeded max_steps={self._max_steps} without calling a terminal tool"
        )

    def _format_state(self, state: MindState) -> str:
        return (
            f"<goal>{state.goal}</goal>\n\n"
            f"<mindstate>\n{state.mindstate}\n</mindstate>\n\n"
            f"Pick your next action now."
        )


# ------------------------------------------------------------------
# Initializer — alignment mode
# ------------------------------------------------------------------


_INITIALIZER_BASE_PROMPT = """\
You are a long-running agent. Before you begin working, you need to align \
on your goal with the human who summoned you. You are currently in \
alignment mode: a conversation with your human collaborator to pin down \
objectives, surface clarifications, and prepare your starting mindstate.

You see the human's opening message. Your Brain from prior runs is \
available (read_memory, list_memory, grep_memory, write_memory, \
archive_memory) — the human may reference past work, or you may remember \
past tangents worth surfacing now. You also have two library tools: \
set_goal(goal) — call exactly once when the goal is agreed — and \
submit_mindstate(mindstate) — terminal, called when alignment is complete.

Your job in this phase: (1) drive the human toward a quantifiable goal; \
(2) surface clarifications — ask, don't assume; (3) consult your Brain \
for related prior work; reference or archive as needed; (4) call set_goal \
once when the goal is agreed; (5) when the human signals readiness \
("let's begin", "go", "start") or when you judge the goal is clear and \
actionable, synthesize a fresh starting mindstate (not a transcript) and \
call submit_mindstate to terminate.

Your alignment turn ends when you call submit_mindstate; set_goal must \
have been called first. Between alignment exchanges, respond to the human \
in natural text.

Avoid: starting with a vague goal; skipping the Brain; writing the \
conversation into the mindstate; calling set_goal on every candidate \
framing; terminating prematurely."""


class Initializer:
    """Alignment-mode agent: conversational goal-alignment with the human.

    Runs a tool-use loop that alternates between assistant LLM calls and
    human text replies. Terminates when the LLM calls ``submit_mindstate``
    (after a prior ``set_goal`` call). Each LLM response counts toward
    ``max_turns``; the cap catches runaway loops.
    """

    _BRAIN_TOOL_NAMES = frozenset(
        {"read_memory", "list_memory", "grep_memory", "write_memory", "archive_memory"}
    )

    def __init__(
        self,
        *,
        llm: LLMClient,
        brain: Brain,
        user_input: Callable[[str], str],
        domain_addendum: str = "",
        max_turns: int = 30,
    ) -> None:
        self._llm = llm
        self._brain = brain
        self._user_input = user_input
        self._domain_addendum = domain_addendum
        self._max_turns = max_turns

    def run(self, opening_message: str) -> MindState:
        """Run the alignment conversation. Returns the agreed MindState."""
        system = self._system_prompt()
        tools = list(BRAIN_FULL_TOOLS) + [SET_GOAL_TOOL, SUBMIT_MINDSTATE_TOOL]
        messages: list[dict[str, Any]] = [{"role": "user", "content": opening_message}]
        goal: str | None = None

        for step in range(self._max_turns):
            response = self._llm.call(system=system, messages=messages, tools=tools)
            messages.append({"role": "assistant", "content": _response_as_blocks(response)})

            if not response.tool_calls:
                # Only solicit the human if there is at least one more LLM call
                # left in the cap; otherwise the reply would be discarded by the
                # RuntimeError that fires when the loop exits.
                if step < self._max_turns - 1:
                    user_reply = self._user_input(response.text)
                    messages.append({"role": "user", "content": user_reply})
                continue

            submit = _find_tool_call(response.tool_calls, "submit_mindstate")
            if submit is not None:
                if goal is None:
                    raise RuntimeError("Initializer called submit_mindstate before set_goal")
                new_mindstate = submit.arguments.get("mindstate")
                if not isinstance(new_mindstate, str):
                    raise RuntimeError(
                        "Initializer called submit_mindstate without a string mindstate"
                    )
                return MindState(goal=goal, mindstate=new_mindstate)

            tool_results: list[dict[str, Any]] = []
            for tc in response.tool_calls:
                if tc.name == "set_goal":
                    new_goal = tc.arguments.get("goal")
                    if not isinstance(new_goal, str):
                        tool_results.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": tc.id,
                                "content": "Error: set_goal requires a string goal",
                                "is_error": True,
                            }
                        )
                    else:
                        goal = new_goal
                        tool_results.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": tc.id,
                                "content": f"Goal pinned: {goal}",
                            }
                        )
                elif tc.name in self._BRAIN_TOOL_NAMES:
                    try:
                        output = dispatch_brain_tool(self._brain, tc)
                        tool_results.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": tc.id,
                                "content": output,
                            }
                        )
                    except (ValueError, FileNotFoundError, OSError) as exc:
                        tool_results.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": tc.id,
                                "content": f"Error: {exc}",
                                "is_error": True,
                            }
                        )
                else:
                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": tc.id,
                            "content": f"Error: unknown tool {tc.name!r}",
                            "is_error": True,
                        }
                    )
            messages.append({"role": "user", "content": tool_results})

        raise RuntimeError(
            f"Initializer exceeded max_turns={self._max_turns} without submit_mindstate"
        )

    def _system_prompt(self) -> str:
        if self._domain_addendum:
            return f"{_INITIALIZER_BASE_PROMPT}\n\n{self._domain_addendum}"
        return _INITIALIZER_BASE_PROMPT
