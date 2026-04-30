# Anthropic LLM client — mindframe Day 4

**Status:** design-locked 2026-04-21 (Day 4 of 14)
**Scope:** ship the real Anthropic LLM client that satisfies the existing `LLMClient` Protocol from Day 2. Wires prompt caching, sets a slightly more generous retry policy, and stays domain-generic. Day 4 is the day the Harness becomes runnable end-to-end on a real model.

## Context
Day 2 defined `LLMClient` as a Protocol consumed by Initializer/Agent/Cortex; Day 3 added `Harness` driving the loop. Both days exercised these against `StubLLM`. Day 4 lands the production implementation. After this commit, a caller can construct `AnthropicLLMClient(...)` and pass it where any agent or Harness expects an `LLMClient`.

## Scope
**In:** `src/mindframe/llm.py` (`AnthropicLLMClient` class), `tests/test_llm.py` (unit tests + one optional integration test), `src/mindframe/__init__.py` export.

**Out:** baseline ReAct (Day 5), trajectory logging including token / cache-hit telemetry (Day 6+), streaming, in-message-history cache breakpoints, resume API.

## Wrapper design — batteries-included for caching + retry, nothing more

```python
import anthropic

from mindframe.types import LLMClient, LLMResponse, ToolCall


class AnthropicLLMClient:
    """Anthropic SDK wrapper that implements ``LLMClient``.

    Owns two boundary concerns:
    1. Prompt caching — sets a single ephemeral cache_control marker on
       the last tool so `system + tools` become one cached prefix.
    2. Retry policy — passes ``max_retries`` to the SDK; the SDK's
       internal exponential backoff and choice of retryable error
       classes (RateLimitError, APIConnectionError, APITimeoutError,
       5xx) are trusted as-is.

    Does NOT do: streaming, token-count telemetry, custom retry loops,
    .env loading, in-message cache breakpoints. Those are deferred or
    are the caller's job.
    """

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
        ...
```

### `call()` algorithm

1. **Cache marker.** If `tools` is non-empty, deep-copy the list, then add `"cache_control": {"type": "ephemeral"}` to the last tool's top-level dict. Mutating the caller's list would be a foot-gun (the same tool dicts are shared across calls); deep-copy keeps the wrapper a pure function w.r.t. its inputs.
2. **SDK call.** `self._client.messages.create(model=self._model, max_tokens=self._max_tokens, system=system, messages=messages, tools=tools_with_cache)`. No `stream=True`, no extra kwargs.
3. **Response translation.**
   - `text` = `"".join(b.text for b in message.content if b.type == "text")`.
   - `tool_calls` = `tuple(ToolCall(id=b.id, name=b.name, arguments=b.input) for b in message.content if b.type == "tool_use")`. Order in the tuple matches order in `message.content` — Day 2's Agent / Cortex single-pass dispatch logic depends on this stability.
   - `stop_reason` = `message.stop_reason` (already a string).
4. **Return** the constructed `LLMResponse`. No exception handling — SDK errors propagate to the caller (Agent / Cortex / Initializer / Harness already specify "errors propagate" semantics).

### Why one breakpoint, marked on the last tool

Anthropic caching marks a *suffix*: marking the last tool's `input_schema` caches `system + every tool up to and including this one`, which is `system + tools` in full. That's the entire stable prefix per agent class — Cortex's prompt is fixed plus its `domain_addendum`; Agent's prompt is fixed; Initializer's prompt is fixed plus its addendum. Tool surfaces are stable per agent class. One marker captures the whole win and leaves three breakpoint slots free for Day 6+ to cache mid-message blocks during long inner loops.

## API-key resolution

Constructor accepts `api_key: str | None = None`. When `None`, the SDK falls back to reading `ANTHROPIC_API_KEY` from the environment. The library deliberately does NOT call `load_dotenv()` — env management is the caller's job (a `.env` loader belongs in the app entry point). `python-dotenv` is in our locked deps for the eventual application repo, not for the library.

## Retry policy

`max_retries=4` (SDK default is 2). The SDK's existing logic — exponential backoff with jitter, retries `RateLimitError` / `APIConnectionError` / `APITimeoutError` / 5xx — is trusted as-is. Multi-turn agent loops can stack into 10-50 LLM calls per Harness run, so transient failures compound; bumping the retry budget makes long runs more robust without us reimplementing retry plumbing. Callers can override `max_retries` at construction.

## Streaming and telemetry — explicitly deferred

- **Streaming.** Synchronous SDK call only. Streaming buys nothing while `LLMClient.call` returns one `LLMResponse` synchronously and our responses won't approach SDK timeouts. Re-evaluate in Day 5+ if long-tail latency is observed.
- **Telemetry.** No token-count capture, no cache-hit tracking, no callback hook. `LLMResponse` is a Day-2 frozen interface and stays unchanged. Day 6's `logging.py` will instrument the wrapper when it knows what shape it actually needs — designing that surface today would speculate about requirements we don't have yet.

## Test strategy

**Unit tests (mock-based, run in CI).** `tests/test_llm.py` monkeypatches `anthropic.Anthropic` with a hand-rolled fake. Tests cover:

1. **Constructor forwards `api_key` and `max_retries`.** Asserts the fake `Anthropic` was instantiated with the supplied kwargs; `api_key=None` is forwarded as-is so the SDK reads env.
2. **`system`, `messages`, and `tools` are passed through unchanged structurally.** The fake captures `messages.create` kwargs.
3. **Cache marker added to the last tool only.** Two-tool input → only the second has `cache_control`; the caller's original list is unmodified (deep-copy was used).
4. **Empty tool list passes through with no marker.** No `IndexError`, no marker added.
5. **Response translation for mixed content blocks.** A fake `Message` with `[text, tool_use, text, tool_use]` content yields `LLMResponse` whose `text` concatenates both text blocks in order, `tool_calls` is a 2-tuple preserving order, `stop_reason` mirrors the input.
6. **Tool-only responses round-trip.** `Message` with only `tool_use` blocks → `LLMResponse.text == ""`, tool_calls populated.
7. **`stop_reason` mirrors the SDK value.** Sweep a few values (`"end_turn"`, `"tool_use"`, `"max_tokens"`).

**Integration test (skipped in CI by default).** One test decorated with `@pytest.mark.skipif(not os.getenv("ANTHROPIC_API_KEY"), reason="no live API key")` constructs a real `AnthropicLLMClient(model="claude-haiku-4-5-20251001")`, defines a trivial tool, and issues a single `call(...)`. Asserts the response is an `LLMResponse` and `tool_calls + text` is non-empty. Locally runnable for smoke checks; never blocks CI.

No new dependencies — `anthropic` and `pytest` are already locked. No VCR cassettes (would need `vcrpy`, which violates the no-new-deps rule).

## Integration with prior days

**Modified:**
- `src/mindframe/__init__.py` — export `AnthropicLLMClient`. Final `__all__` ordering: `Agent`, `AgentTurn`, `AnthropicLLMClient`, `AppTool`, `Brain`, `BrainReadRecord`, `Cortex`, `Harness`, `HarnessResult`, `Initializer`, `LLMClient`, `LLMResponse`, `MindState`, `RenderContext`, `StateStore`, `ToolCall`, `state_regeneration_renderer`. (Capital A's sort: `Agent`, `AgentTurn`, `AnthropicLLMClient`, `AppTool` — `An...` comes between `Ag...` and `Ap...`.)

**Unchanged:**
- `src/mindframe/types.py` — the Day-2 `LLMClient` Protocol is satisfied as-is.
- `src/mindframe/agents.py`, `harness.py`, `context.py`, `state.py`, `persistence.py`, `brain.py`, `tools.py` — Day 4 doesn't touch any consumer.
- All 65 tests from Day 3 keep passing unchanged.

**New:**
- `src/mindframe/llm.py` — `AnthropicLLMClient` class.
- `tests/test_llm.py` — unit tests + skipped integration test.

## Verification
- 65 Day-3 tests still pass unchanged.
- ~7 new unit tests + 1 skipped integration → ~72 tests total green.
- `ruff` clean, `mypy --strict` clean. The `anthropic` SDK ships `py.typed`, so strict typing of the wrapper is direct.
- Domain-leak grep clean (`pareto|nsga|smote|imbalanced|minority class` returns nothing in src/tests/docs spec/plan).
- Day-1 sanity grep clean (`AgentState|Evidence|agent_state` returns nothing in src/tests/README).
- `git log 1008e0b..HEAD --oneline` shows exactly one commit: `Day 4: Anthropic LLM client + prompt caching`.

## Out of scope (explicitly deferred)
- **Baseline ReAct variant (Day 5).** The renderer-as-callable design from Day 3 already enables it; nothing in Day 4 helps or hinders.
- **Trajectory logging (Day 6+).** `logging.py` (duckdb/parquet) for token counts, cache-hit ratios, LLM input/output capture, and Cortex inner traces is its own spec.
- **Streaming.** Re-evaluate if long-tail timeouts appear.
- **Cache breakpoints inside message history.** Day 6+ once inner-loop telemetry shows the value.
- **Resume API.** Lands with logging.
- **Multi-provider abstraction.** mindframe deliberately targets the Anthropic-native message + tool_use shape; an OpenAI / Gemini wrapper is not a Day-4 concern. The `LLMClient` Protocol is the seam.
