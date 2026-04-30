# Day 4 — Anthropic LLM client (mindframe) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Land Day 4 of the 14-day mindframe build: the production `AnthropicLLMClient` class that satisfies the Day-2 `LLMClient` Protocol, with a single ephemeral cache marker on the last tool and `max_retries=4`. After this commit the Harness becomes runnable end-to-end on a real Anthropic model.

**Architecture:** One new module `src/mindframe/llm.py` with one class `AnthropicLLMClient`. Constructor wraps `anthropic.Anthropic(api_key=..., max_retries=...)`. The `call()` method deep-copies the tools list, marks the last tool with `cache_control={"type": "ephemeral"}`, calls `client.messages.create(...)` with `system`/`messages`/`tools_with_cache`, and translates the SDK `Message` back to `LLMResponse`. No streaming, no telemetry, no custom retry loop — errors propagate.

**Tech Stack:** Python 3.11, `anthropic>=0.40` SDK (already locked), pytest. No new deps.

**Standing constraints (read once, hold throughout):**
- Single `Day 4: Anthropic LLM client + prompt caching` commit at the end.
- Domain-generic — NO `pareto`, `nsga`, `smote`, `imbalanced`, `minority class` in any code/tests/docs.
- `MindState{goal, mindstate}` schema v1 stays frozen (untouched here).
- No new dependencies beyond the locked set.
- All 65 Day-3 tests must still pass unchanged.
- `ruff` clean (line length 100), `mypy --strict src tests` clean, ~73 tests green, domain-leak grep clean.

---

## File Structure

**New:**
- `src/mindframe/llm.py` — `AnthropicLLMClient` class. Single responsibility: translate the `LLMClient` Protocol's call shape to the Anthropic SDK and back.
- `tests/test_llm.py` — local `FakeAnthropic` test double + ~7 unit tests + 1 skipped integration test.

**Modified:**
- `src/mindframe/__init__.py` — export `AnthropicLLMClient` (alphabetically between `AgentTurn` and `AppTool`).

**Unchanged:**
- `src/mindframe/types.py` — Day-2 `LLMClient` Protocol satisfied as-is.
- `src/mindframe/agents.py`, `harness.py`, `context.py`, `state.py`, `persistence.py`, `brain.py`, `tools.py` — Day 4 doesn't touch any consumer.
- `tests/conftest.py`, `tests/test_agents.py`, `tests/test_harness.py`, `tests/test_brain.py`, `tests/test_smoke.py`.

---

## Task 1: Skeleton module + constructor forwarding (TDD)

Create `src/mindframe/llm.py` with the class and verify it forwards `api_key` and `max_retries` to `anthropic.Anthropic`.

**Files:**
- Create: `src/mindframe/llm.py`
- Create: `tests/test_llm.py` (will hold the FakeAnthropic helper + first test)

- [ ] **Step 1: Write the FakeAnthropic test double + the constructor-forwarding test**

Create `tests/test_llm.py`:

```python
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

    return get_holder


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
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/test_llm.py -v`
Expected: FAIL with `ImportError: cannot import name 'AnthropicLLMClient' from 'mindframe'`.

- [ ] **Step 3: Create `src/mindframe/llm.py`**

```python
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
from typing import Any

import anthropic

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
        raise NotImplementedError("call() lands in Task 2")
```

- [ ] **Step 4: Add `AnthropicLLMClient` to the package exports**

Edit `src/mindframe/__init__.py` — add the import and `__all__` entry.

Replace `src/mindframe/__init__.py` content with:

```python
"""mindframe: state-regeneration agent harness (domain-generic)."""

from mindframe.agents import Agent, AppTool, Cortex, Initializer
from mindframe.brain import Brain
from mindframe.context import RenderContext, state_regeneration_renderer
from mindframe.harness import Harness, HarnessResult
from mindframe.llm import AnthropicLLMClient
from mindframe.persistence import StateStore
from mindframe.state import MindState
from mindframe.types import (
    AgentTurn,
    BrainReadRecord,
    LLMClient,
    LLMResponse,
    ToolCall,
)

__all__ = [
    "Agent",
    "AgentTurn",
    "AnthropicLLMClient",
    "AppTool",
    "Brain",
    "BrainReadRecord",
    "Cortex",
    "Harness",
    "HarnessResult",
    "Initializer",
    "LLMClient",
    "LLMResponse",
    "MindState",
    "RenderContext",
    "StateStore",
    "ToolCall",
    "state_regeneration_renderer",
]
```

(Note: `AnthropicLLMClient` slots between `AgentTurn` and `AppTool` because `An` < `Ap` lexicographically with the same `A` prefix.)

- [ ] **Step 5: Run the tests to verify they pass**

Run: `uv run pytest tests/test_llm.py -v`
Expected: 2 PASS.

- [ ] **Step 6: Run ruff + mypy + full suite**

Run: `uv run ruff check . && uv run mypy --strict src tests && uv run pytest -q`
Expected: clean; 67 passes (65 prior + 2 new).

---

## Task 2: `call()` request shape + cache marker (TDD)

Implement `call()` such that it forwards `system`, `messages`, and a deep-copy of `tools` (with `cache_control={"type": "ephemeral"}` added to the last tool), and `model`/`max_tokens` are correctly threaded into `messages.create`.

**Files:**
- Modify: `src/mindframe/llm.py` (`AnthropicLLMClient.call`)
- Modify: `tests/test_llm.py` (append four tests)

- [ ] **Step 1: Append the request-shape tests**

Append to `tests/test_llm.py`:

```python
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
```

- [ ] **Step 2: Run the new tests to verify they fail**

Run: `uv run pytest tests/test_llm.py -v`
Expected: 2 prior pass; 4 new fail with `NotImplementedError: call() lands in Task 2`.

- [ ] **Step 3: Implement `call()` in `src/mindframe/llm.py`**

Replace the body of `AnthropicLLMClient.call` (currently `raise NotImplementedError(...)`) with:

```python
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
            messages=messages,
            tools=tools_with_cache,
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
            stop_reason=message.stop_reason,
        )
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/test_llm.py -v`
Expected: 6 PASS.

- [ ] **Step 5: Run full suite + ruff + mypy**

Run: `uv run pytest -q && uv run ruff check . && uv run mypy --strict src tests`
Expected: clean; 71 passes.

---

## Task 3: Response translation tests (TDD)

The translation logic is already in `call()` from Task 2. This task pins down its behavior with explicit tests covering text-only, tool_use-only, mixed-block, and stop_reason mirroring.

**Files:**
- Modify: `tests/test_llm.py` (append four tests)

- [ ] **Step 1: Append the response-translation tests**

Append to `tests/test_llm.py`:

```python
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
```

- [ ] **Step 2: Run the new tests to verify they pass**

Run: `uv run pytest tests/test_llm.py -v`
Expected: PASS — 6 prior + 3 new + 4 parametrised = 13 in `test_llm.py`. (Pytest counts each parametrise variant separately.)

- [ ] **Step 3: Run full suite + ruff + mypy**

Run: `uv run pytest -q && uv run ruff check . && uv run mypy --strict src tests`
Expected: clean; 78 passes total (65 prior + 13 new).

---

## Task 4: Optional live integration test

One test that hits the real API. Skipped in CI when `ANTHROPIC_API_KEY` is absent; locally runnable for smoke checks.

**Files:**
- Modify: `tests/test_llm.py` (append one test)

- [ ] **Step 1: Append the integration test**

Append to `tests/test_llm.py`:

```python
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
```

- [ ] **Step 2: Run the test suite, expecting the integration test to be skipped (CI default)**

Run: `uv run pytest tests/test_llm.py -v`
Expected: all prior tests PASS; `test_live_call_round_trip_with_haiku` shows as `SKIPPED [no live API key in environment]` unless `ANTHROPIC_API_KEY` is set.

- [ ] **Step 3: Run full suite + ruff + mypy**

Run: `uv run pytest -q && uv run ruff check . && uv run mypy --strict src tests`
Expected: clean; 79 collected (78 passes + 1 skip) — or 79 passes if `ANTHROPIC_API_KEY` is set in your environment.

---

## Task 5: Final verification + single Day-4 commit

**Files:** none (read-only verification + git).

- [ ] **Step 1: Confirm all 65 Day-3 tests still pass alongside the new ones**

Run: `uv run pytest -q --tb=short`
Expected: 78 passed + 1 skipped (or 79 passed locally with API key). No failures.

Sanity:
Run: `uv run pytest --collect-only -q | tail -5`
Expected: ~79 tests collected total (65 prior + 13 unit + 1 integration).

- [ ] **Step 2: Domain-leak grep (project-wide)**

Run: `git grep -iE 'pareto|nsga|smote|imbalanced|minority class' -- src/ tests/ docs/superpowers/specs/2026-04-21-anthropic-llm-client-design.md docs/superpowers/plans/2026-04-21-anthropic-llm-client-day4.md README.md 2>&1; echo "exit=$?"`
Expected: no matches; `exit=1`.

- [ ] **Step 3: Day-1 sanity grep — old AgentState terminology must stay absent**

Run: `git grep -iE 'AgentState|Evidence|agent_state' -- src/ tests/ README.md 2>&1; echo "exit=$?"`
Expected: no matches; `exit=1`.

- [ ] **Step 4: ruff + mypy --strict**

Run: `uv run ruff check . && uv run mypy --strict src tests`
Expected: `All checks passed!` (ruff) and `Success: no issues found in 19 source files` (mypy — one more file than Day 3 because of `src/mindframe/llm.py`).

- [ ] **Step 5: Confirm git status is exactly the expected diff**

Run: `git status && git diff --stat`
Expected:
- New: `src/mindframe/llm.py`, `tests/test_llm.py`, `docs/superpowers/specs/2026-04-21-anthropic-llm-client-design.md`, `docs/superpowers/plans/2026-04-21-anthropic-llm-client-day4.md`.
- Modified: `src/mindframe/__init__.py`.
- Nothing else.

- [ ] **Step 6: Stage and commit**

```bash
git add \
  src/mindframe/llm.py \
  src/mindframe/__init__.py \
  tests/test_llm.py \
  docs/superpowers/specs/2026-04-21-anthropic-llm-client-design.md \
  docs/superpowers/plans/2026-04-21-anthropic-llm-client-day4.md

git commit -m "$(cat <<'EOF'
Day 4: Anthropic LLM client + prompt caching

AnthropicLLMClient in src/mindframe/llm.py wraps the Anthropic SDK to
satisfy the Day-2 LLMClient Protocol. Owns two boundary concerns:
prompt caching (single ephemeral cache_control marker on the last tool
so system + tools become one cached prefix) and a slightly more
generous retry budget (max_retries=4 vs. the SDK default of 2).
Streaming, telemetry, and custom retry loops are deliberately
deferred — the SDK's retry logic and Day 6 logging cover them.
EOF
)"
```

- [ ] **Step 7: Verify the commit landed cleanly**

Run: `git log --oneline -5 && git status`
Expected: top commit is `Day 4: Anthropic LLM client + prompt caching`; working tree clean.

---

## Verification (end-to-end)

- 65 Day-3 tests still pass (the wrapper is purely additive — Agent / Cortex / Initializer / Harness all consume `LLMClient` via Protocol; nothing changes for existing consumers).
- `tests/test_llm.py` covers: constructor forwarding (`api_key`, `max_retries`); request shape (`system`, `messages`, `model`, `max_tokens` threaded correctly); cache marker on last tool only; deep-copy preserves caller's tool list; empty-tools edge case; text-only / tool_use-only / mixed-block translation preserving order; `stop_reason` mirroring across multiple values; live integration smoke test gated on env.
- `ruff` clean (line length 100), `mypy --strict` clean across `src/` + `tests/`.
- Domain-leak grep clean.
- Day-1 `AgentState`/`Evidence` grep clean.
- Single `Day 4: Anthropic LLM client + prompt caching` commit landed.

---

## Self-review notes

- **Spec coverage:** Constructor (Task 1), call algorithm with cache marker (Task 2), response translation (Task 3 pins behavior; Task 2 implements), retry policy (forwarded as constructor kwarg in Task 1, default 4), API-key resolution (Task 1 — kwarg with `None` default forwarded to SDK), test strategy (Tasks 1-3 mock-based, Task 4 live integration), out-of-scope deferrals (no streaming, no telemetry, no `.env` loading anywhere in the implementation), exports (Task 1 Step 4), verification gates (Task 5).
- **Placeholder scan:** every code step has actual code; every command shows the exact invocation; no "TBD" / "implement later" / "similar to Task N" / "handle edge cases" patterns.
- **Type consistency:** `AnthropicLLMClient` constructor kwargs (`api_key: str | None`, `model: str`, `max_tokens: int`, `max_retries: int`) match across plan tasks. `LLMResponse` and `ToolCall` field names (`text`, `tool_calls`, `stop_reason`, `id`, `name`, `arguments`) match Day-2 definitions. Block discriminator `block.type == "text"` / `"tool_use"` is consistent. Default model `"claude-sonnet-4-6"` is referenced once (Task 1 implementation); the integration test in Task 4 explicitly overrides to `"claude-haiku-4-5-20251001"` for cost reasons. Default `max_tokens=4096` matches the spec; the integration test overrides to `256` for the smoke check.
