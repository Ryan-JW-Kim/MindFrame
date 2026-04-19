"""Shared types: LLM client Protocol, tool-call/response records, agent-turn trace."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class ToolCall:
    """A single tool invocation requested by the LLM.

    ``id`` is the provider-assigned id used to pair a tool call with its
    result in the message history. ``arguments`` is the parsed JSON input
    object the LLM chose for the call.
    """

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class LLMResponse:
    """The response from a single ``LLMClient.call`` invocation.

    ``text`` is the concatenation of any text content blocks in the
    assistant's response. ``tool_calls`` is the tuple of tool_use blocks
    the LLM emitted, in order. ``stop_reason`` mirrors the provider's
    stop reason (``"end_turn"``, ``"tool_use"``, ``"max_tokens"``, etc.)
    so callers can distinguish an LLM that finished its turn cleanly
    from one that was interrupted or still wanted to use tools.
    """

    text: str
    tool_calls: tuple[ToolCall, ...]
    stop_reason: str


class LLMClient(Protocol):
    """Protocol for the LLM backend the agents consume.

    Implementations are free to use any provider (the initial real
    implementation will target Anthropic); agents pass messages and tool
    schemas in Anthropic-native dict form and expect an ``LLMResponse``
    back.
    """

    def call(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse: ...


@dataclass(frozen=True)
class BrainReadRecord:
    """One Brain read the Agent performed during an action turn.

    Captured so that Cortex can see what the Agent consulted when
    deciding its terminal action — Cortex uses this to decide what is
    worth persisting into the Brain or folding into the next mindstate.
    """

    tool: str
    arguments: dict[str, Any]
    result: str


@dataclass(frozen=True)
class AgentTurn:
    """The full trajectory of one Agent turn, handed to Cortex.

    ``reasoning`` is the concatenation of every text block the Agent
    emitted across its inner tool-use loop. ``brain_reads`` records the
    Brain reads Agent performed in order. ``terminal_tool``/
    ``terminal_input``/``terminal_result`` capture the app tool (or
    ``finish``) that ended the turn and the stringified result the
    harness got from dispatching it.
    """

    reasoning: str
    brain_reads: tuple[BrainReadRecord, ...]
    terminal_tool: str
    terminal_input: dict[str, Any]
    terminal_result: str
