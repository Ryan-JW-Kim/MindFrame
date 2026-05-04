"""Unit tests for AnthropicLLMClient (mock-based) + one optional live integration test."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import pytest


# ------------------------------------------------------------------
# FakeAnthropic — captures constructor kwargs and intercepts messages.create
# ------------------------------------------------------------------


@dataclass
class FakeTextBlock:
    text: str
    type: str = "text"


@dataclass
class FakeToolUseBlock:
    id: str
    name: str
    input: dict[str, Any]
    type: str = "tool_use"


@dataclass
class FakeMessage:
    content: list[Any]
    stop_reason: str


@dataclass
class FakeMessages:
    """Stand-in for ``anthropic.Anthropic().messages``."""

    create_calls: list[dict[str, Any]] = field(default_factory=list)
    next_response: FakeMessage | None = None

    def create(self, **kwargs: Any) -> FakeMessage:
        self.create_calls.append(kwargs)
        assert self.next_response is not None, "FakeMessages.next_response not set"
        return self.next_response


@dataclass
class FakeAnthropic:
    """Stand-in for ``anthropic.Anthropic`` — captures init kwargs."""

    init_kwargs: dict[str, Any] = field(default_factory=dict)
    messages: FakeMessages = field(default_factory=FakeMessages)

    def __init__(self, *, api_key: str | None = None, max_retries: int = 2) -> None:
        self.init_kwargs = {"api_key": api_key, "max_retries": max_retries}
        self.messages = FakeMessages()


@pytest.fixture
def fake_anthropic_factory(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Patch ``anthropic.Anthropic`` in the llm module and return the live instance after construction.

    Usage:
        client_holder = fake_anthropic_factory()
        client = AnthropicLLMClient(api_key="x")
        fake = client_holder["fake"]  # FakeAnthropic instance the wrapper constructed
    """
    holder: dict[str, FakeAnthropic] = {}

    def factory(*args: Any, **kwargs: Any) -> FakeAnthropic:
        fake = FakeAnthropic(*args, **kwargs)
        holder["fake"] = fake
        return fake

    monkeypatch.setattr("mindframe.llm.anthropic.Anthropic", factory)

    def get_holder() -> dict[str, FakeAnthropic]:
        return holder

    def make_accessor() -> Any:
        return get_holder

    return make_accessor


# ------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------


def test_constructor_forwards_api_key_and_max_retries(fake_anthropic_factory: Any) -> None:
    from mindframe import AnthropicLLMClient

    holder = fake_anthropic_factory()
    AnthropicLLMClient(api_key="sk-test", max_retries=4)

    fake = holder()["fake"]
    assert fake.init_kwargs == {"api_key": "sk-test", "max_retries": 4}


def test_constructor_defaults_pass_none_api_key_and_4_retries(fake_anthropic_factory: Any) -> None:
    """Default api_key=None lets the SDK read ANTHROPIC_API_KEY; default max_retries is 4."""
    from mindframe import AnthropicLLMClient

    holder = fake_anthropic_factory()
    AnthropicLLMClient()

    fake = holder()["fake"]
    assert fake.init_kwargs == {"api_key": None, "max_retries": 4}


def _trivial_response() -> FakeMessage:
    """Return a FakeMessage with empty content + stop_reason='end_turn'."""
    return FakeMessage(content=[], stop_reason="end_turn")


def test_call_forwards_system_messages_and_model_and_max_tokens(
    fake_anthropic_factory: Any,
) -> None:
    """system/messages threaded through; model + max_tokens come from constructor."""
    from mindframe import AnthropicLLMClient

    holder = fake_anthropic_factory()
    client = AnthropicLLMClient(model="claude-haiku-4-5-20251001", max_tokens=2048)
    fake = holder()["fake"]
    fake.messages.next_response = _trivial_response()

    sys_prompt = "you are a careful agent"
    msgs: list[dict[str, Any]] = [{"role": "user", "content": "hi"}]
    client.call(system=sys_prompt, messages=msgs, tools=[])

    assert len(fake.messages.create_calls) == 1
    kwargs = fake.messages.create_calls[0]
    assert kwargs["system"] == sys_prompt
    assert kwargs["messages"] == msgs
    assert kwargs["model"] == "claude-haiku-4-5-20251001"
    assert kwargs["max_tokens"] == 2048


def test_call_marks_only_last_tool_with_cache_control(fake_anthropic_factory: Any) -> None:
    """Two tools in → only the last one carries cache_control; the original list is unmodified."""
    from mindframe import AnthropicLLMClient

    holder = fake_anthropic_factory()
    client = AnthropicLLMClient()
    fake = holder()["fake"]
    fake.messages.next_response = _trivial_response()

    original_tools: list[dict[str, Any]] = [
        {
            "name": "alpha",
            "description": "first",
            "input_schema": {"type": "object", "properties": {}, "required": []},
        },
        {
            "name": "beta",
            "description": "second",
            "input_schema": {"type": "object", "properties": {}, "required": []},
        },
    ]
    client.call(system="s", messages=[{"role": "user", "content": "x"}], tools=original_tools)

    sent_tools = fake.messages.create_calls[0]["tools"]
    assert "cache_control" not in sent_tools[0]
    assert sent_tools[1]["cache_control"] == {"type": "ephemeral"}
    # Caller's original list stays clean — wrapper used a deep copy.
    assert "cache_control" not in original_tools[0]
    assert "cache_control" not in original_tools[1]


def test_call_passes_through_empty_tool_list(fake_anthropic_factory: Any) -> None:
    """Empty tools → no marker, no IndexError, tools=[] forwarded to the SDK."""
    from mindframe import AnthropicLLMClient

    holder = fake_anthropic_factory()
    client = AnthropicLLMClient()
    fake = holder()["fake"]
    fake.messages.next_response = _trivial_response()

    client.call(system="s", messages=[{"role": "user", "content": "x"}], tools=[])

    assert fake.messages.create_calls[0]["tools"] == []


def test_call_does_not_mutate_inner_tool_dicts(fake_anthropic_factory: Any) -> None:
    """Deep-copy: nested dicts in the tool schema are copied, not aliased."""
    from mindframe import AnthropicLLMClient

    holder = fake_anthropic_factory()
    client = AnthropicLLMClient()
    fake = holder()["fake"]
    fake.messages.next_response = _trivial_response()

    inner_schema: dict[str, Any] = {
        "type": "object",
        "properties": {"x": {"type": "string"}},
        "required": ["x"],
    }
    original_tools: list[dict[str, Any]] = [
        {"name": "only", "description": "d", "input_schema": inner_schema},
    ]
    client.call(system="s", messages=[{"role": "user", "content": "x"}], tools=original_tools)

    # Mutate the sent tool — the original input_schema must not change.
    sent_tools = fake.messages.create_calls[0]["tools"]
    sent_tools[0]["input_schema"]["properties"]["x"]["type"] = "MUTATED"
    assert inner_schema["properties"]["x"]["type"] == "string"


def test_call_translates_text_only_response(fake_anthropic_factory: Any) -> None:
    """A text-only response yields LLMResponse with text set, empty tool_calls."""
    from mindframe import AnthropicLLMClient, LLMResponse

    holder = fake_anthropic_factory()
    client = AnthropicLLMClient()
    fake = holder()["fake"]
    fake.messages.next_response = FakeMessage(
        content=[FakeTextBlock(text="hello world")],
        stop_reason="end_turn",
    )

    resp = client.call(system="s", messages=[{"role": "user", "content": "x"}], tools=[])
    assert isinstance(resp, LLMResponse)
    assert resp.text == "hello world"
    assert resp.tool_calls == ()
    assert resp.stop_reason == "end_turn"


def test_call_translates_tool_use_only_response(fake_anthropic_factory: Any) -> None:
    """A tool_use-only response yields empty text, populated tool_calls."""
    from mindframe import AnthropicLLMClient, ToolCall

    holder = fake_anthropic_factory()
    client = AnthropicLLMClient()
    fake = holder()["fake"]
    fake.messages.next_response = FakeMessage(
        content=[FakeToolUseBlock(id="t1", name="echo", input={"text": "hi"})],
        stop_reason="tool_use",
    )

    resp = client.call(system="s", messages=[{"role": "user", "content": "x"}], tools=[])
    assert resp.text == ""
    assert resp.tool_calls == (ToolCall(id="t1", name="echo", arguments={"text": "hi"}),)
    assert resp.stop_reason == "tool_use"


def test_call_translates_mixed_blocks_preserving_order(fake_anthropic_factory: Any) -> None:
    """Mixed [text, tool_use, text, tool_use] → text concatenated in order; tool_calls in order."""
    from mindframe import AnthropicLLMClient

    holder = fake_anthropic_factory()
    client = AnthropicLLMClient()
    fake = holder()["fake"]
    fake.messages.next_response = FakeMessage(
        content=[
            FakeTextBlock(text="thinking"),
            FakeToolUseBlock(id="t1", name="alpha", input={"a": 1}),
            FakeTextBlock(text="continuing"),
            FakeToolUseBlock(id="t2", name="beta", input={"b": 2}),
        ],
        stop_reason="tool_use",
    )

    resp = client.call(system="s", messages=[{"role": "user", "content": "x"}], tools=[])
    assert resp.text == "thinking\ncontinuing"
    assert [tc.id for tc in resp.tool_calls] == ["t1", "t2"]
    assert [tc.name for tc in resp.tool_calls] == ["alpha", "beta"]
    assert resp.tool_calls[0].arguments == {"a": 1}
    assert resp.tool_calls[1].arguments == {"b": 2}


@pytest.mark.parametrize(
    "stop_reason",
    ["end_turn", "tool_use", "max_tokens", "stop_sequence"],
)
def test_call_mirrors_stop_reason(fake_anthropic_factory: Any, stop_reason: str) -> None:
    from mindframe import AnthropicLLMClient

    holder = fake_anthropic_factory()
    client = AnthropicLLMClient()
    fake = holder()["fake"]
    fake.messages.next_response = FakeMessage(content=[], stop_reason=stop_reason)

    resp = client.call(system="s", messages=[{"role": "user", "content": "x"}], tools=[])
    assert resp.stop_reason == stop_reason


# ------------------------------------------------------------------
# Live integration test (skipped unless ANTHROPIC_API_KEY is set)
# ------------------------------------------------------------------


@pytest.mark.skipif(
    not os.getenv("ANTHROPIC_API_KEY"), reason="no live API key in environment"
)
def test_live_call_round_trip_with_haiku() -> None:
    """End-to-end smoke check: real Haiku 4.5 call returns a non-empty LLMResponse.

    Skipped in CI. Run locally with ANTHROPIC_API_KEY set to verify the
    wrapper actually works against the real SDK.
    """
    from mindframe import AnthropicLLMClient, LLMResponse

    client = AnthropicLLMClient(model="claude-haiku-4-5-20251001", max_tokens=256)
    tools: list[dict[str, Any]] = [
        {
            "name": "echo",
            "description": "Echo the input text back.",
            "input_schema": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
        }
    ]
    resp = client.call(
        system="You are concise. Use the echo tool with text='hi' if relevant.",
        messages=[{"role": "user", "content": "say hi via the echo tool"}],
        tools=tools,
    )

    assert isinstance(resp, LLMResponse)
    assert resp.stop_reason in {"end_turn", "tool_use", "max_tokens", "stop_sequence"}
    # The model emits SOMETHING — text or a tool call.
    assert resp.text or resp.tool_calls


# ------------------------------------------------------------------
# Day-6 follow-up: last_usage attribute
# ------------------------------------------------------------------


def test_last_usage_is_none_before_first_call(fake_anthropic_factory: Any) -> None:
    """Fresh AnthropicLLMClient has last_usage=None before any .call()."""
    from mindframe import AnthropicLLMClient

    fake_anthropic_factory()
    client = AnthropicLLMClient()
    assert client.last_usage is None


def test_call_populates_last_usage_from_sdk_response(fake_anthropic_factory: Any) -> None:
    """After a successful .call, last_usage reflects the SDK response.usage block."""
    from dataclasses import dataclass

    from mindframe import AnthropicLLMClient

    @dataclass
    class FakeUsage:
        input_tokens: int = 100
        output_tokens: int = 50
        cache_creation_input_tokens: int = 30
        cache_read_input_tokens: int = 10

    @dataclass
    class FakeMessageWithUsage:
        content: list[Any]
        stop_reason: str
        usage: FakeUsage

    holder = fake_anthropic_factory()
    client = AnthropicLLMClient()
    fake = holder()["fake"]
    fake.messages.next_response = FakeMessageWithUsage(
        content=[],
        stop_reason="end_turn",
        usage=FakeUsage(),
    )

    client.call(system="s", messages=[{"role": "user", "content": "x"}], tools=[])

    assert client.last_usage == {
        "input_tokens": 100,
        "output_tokens": 50,
        "cache_creation_input_tokens": 30,
        "cache_read_input_tokens": 10,
    }
