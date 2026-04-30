"""Production Anthropic LLM client implementing the Day-2 LLMClient Protocol.

Day-4 design: a single class ``AnthropicLLMClient`` that translates
``LLMClient.call(system, messages, tools)`` into the Anthropic SDK
``messages.create(...)`` shape, marks one ephemeral cache breakpoint on
the last tool so ``system + tools`` becomes one cached prefix, and
relies on the SDK's built-in retry loop (with ``max_retries`` bumped
from the SDK default of 2 to 4 for multi-turn agent runs).

Does NOT do: streaming, custom retry loops, token-count telemetry,
``.env`` loading. Errors from the SDK propagate to the caller.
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
