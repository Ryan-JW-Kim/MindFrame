"""Shared pytest fixtures for the mindframe test suite."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest

from mindframe import LLMResponse
from mindframe.agents import AppTool


@dataclass
class StubLLM:
    """Scripted LLM client for unit tests. Returns queued responses in order."""

    responses: list[LLMResponse]
    calls: list[dict[str, Any]] = field(default_factory=list)

    def call(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        self.calls.append({"system": system, "messages": messages, "tools": tools})
        if not self.responses:
            raise AssertionError("StubLLM ran out of scripted responses")
        return self.responses.pop(0)


@pytest.fixture
def echo_tool() -> AppTool:
    """A trivial app tool that echoes its `text` argument back. Used by Agent + Harness tests."""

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
