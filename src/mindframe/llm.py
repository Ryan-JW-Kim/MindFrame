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
