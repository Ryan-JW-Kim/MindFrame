# Trajectory logging — mindframe Day 6

**Status:** design-locked 2026-04-23 (Day 6 of 14)
**Scope:** ship per-LLM-call trajectory logging so mindframe and baseline runs are head-to-head measurable. Lands `TrajectoryLogger` (duckdb-backed) and `LoggingLLMClient` (`LLMClient` Protocol decorator), plus an additive `on_turn_complete` hook on `Harness` and `BaselineHarness`. Day 4's `AnthropicLLMClient` gains a `last_usage` attribute so token counts reach the logger without changing the frozen `LLMResponse` shape.

## Context
Day 1-5 landed every running piece: state schema, agents, harness, baseline ReAct, real LLM client. The whole thesis ("regenerated context beats accumulated trajectory") is empirically interesting only if we can measure both. Day 6 closes that gap by capturing every LLM call into a single duckdb table with run_id / turn_index / agent_role / step_index keys, plus token counts and cache-hit telemetry. Day 7+ can then write SQL across the table to compare runs.

## Architectural decisions (locked during brainstorm)

1. **Capture LLM call records only.** Per-call request/response, token usage, cache stats, latency. AgentTurn records are reconstructible from raw I/O; per-turn `MindState` snapshots already live in Day-3's `StateStore`. No need to duplicate.
2. **Decorator over `LLMClient` Protocol.** `LoggingLLMClient(inner, sink, run_id, agent_role)` wraps any `LLMClient` (production or stub). Same wrapper instruments mindframe and baseline runs identically — the head-to-head comparison gets fair, byte-comparable data.
3. **duckdb single-file backend, single append-only table.** `pyarrow` stays in deps for future parquet export but is not used in Day 6.
4. **Logger owns its own counters.** No Protocol change. `LoggingLLMClient.bump_turn()` is the turn-boundary signal; `step_index` increments per call within a turn.
5. **`agent_role: str` is a free-form string column.** Three values for now (`"agent"`, `"cortex"`, `"initializer"`); enum overkill.
6. **Caller wires logging via Harness `on_turn_complete: Callable[[], None] | None = None` kwarg.** Generic callback; harnesses don't import logging.
7. **Tests: mock-based unit + one duckdb-file integration test.** End-to-end harness wiring is single-line and not worth its own test.

## Module layout

### `src/mindframe/logging.py`

```python
"""Trajectory logging: per-LLM-call records persisted to duckdb.

Day-6 design: ``TrajectoryLogger`` owns a duckdb connection and a single
append-only ``llm_calls`` table. ``LoggingLLMClient`` is a decorator
implementing the ``LLMClient`` Protocol that wraps any inner client,
times each call, and writes one row per call into the logger's table.
The wrapper owns its own ``step_index`` counter (incremented per call)
and ``turn_index`` counter (incremented by ``bump_turn()``); harnesses
call ``bump_turn()`` at turn boundaries via the ``on_turn_complete``
hook on ``Harness`` / ``BaselineHarness``.

When the inner client is the Day-4 ``AnthropicLLMClient``, token-count
and cache-hit fields are populated from its ``last_usage`` attribute
after each call. Other clients (e.g., ``StubLLM`` in tests) leave those
columns NULL.
"""
```

Public symbols:
- `TrajectoryLogger(path: str | Path)` — context-manager-compatible owner of the duckdb connection.
- `LoggingLLMClient(*, inner: LLMClient, sink: TrajectoryLogger, run_id: str, agent_role: str)` — implements the `LLMClient` Protocol.

### Schema

```sql
CREATE TABLE IF NOT EXISTS llm_calls (
    run_id                          TEXT      NOT NULL,
    agent_role                      TEXT      NOT NULL,
    turn_index                      INTEGER   NOT NULL,
    step_index                      INTEGER   NOT NULL,
    timestamp                       TIMESTAMP NOT NULL,
    system                          TEXT      NOT NULL,
    messages_json                   TEXT      NOT NULL,
    tools_json                      TEXT      NOT NULL,
    response_text                   TEXT      NOT NULL,
    tool_calls_json                 TEXT      NOT NULL,
    stop_reason                     TEXT      NOT NULL,
    input_tokens                    INTEGER,
    output_tokens                   INTEGER,
    cache_creation_input_tokens     INTEGER,
    cache_read_input_tokens         INTEGER,
    latency_ms                      INTEGER   NOT NULL,
    PRIMARY KEY (run_id, agent_role, turn_index, step_index)
);
```

Token columns are nullable to accommodate non-`AnthropicLLMClient` inners (e.g., `StubLLM` writes NULL).

### `TrajectoryLogger` API

```python
class TrajectoryLogger:
    def __init__(self, path: str | Path) -> None: ...
    def record_call(
        self,
        *,
        run_id: str,
        agent_role: str,
        turn_index: int,
        step_index: int,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        response: LLMResponse,
        usage: dict[str, Any] | None,
        latency_ms: int,
    ) -> None: ...
    def close(self) -> None: ...
    def __enter__(self) -> "TrajectoryLogger": ...
    def __exit__(self, exc_type: object, exc: object, tb: object) -> None: ...
```

`record_call` JSON-encodes the request/response payloads (`messages`, `tools`, `response.tool_calls`) and inserts one row. `usage` is a dict with optional keys `input_tokens`, `output_tokens`, `cache_creation_input_tokens`, `cache_read_input_tokens`; missing keys land as NULL. Timestamp is UTC `datetime.now(timezone.utc)`.

### `LoggingLLMClient` API

```python
class LoggingLLMClient:
    def __init__(
        self,
        *,
        inner: LLMClient,
        sink: TrajectoryLogger,
        run_id: str,
        agent_role: str,
    ) -> None:
        self._inner = inner
        self._sink = sink
        self._run_id = run_id
        self._agent_role = agent_role
        self._turn_index = 0
        self._step_index = 0

    def call(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        start = time.monotonic()
        response = self._inner.call(system=system, messages=messages, tools=tools)
        latency_ms = int((time.monotonic() - start) * 1000)
        usage = getattr(self._inner, "last_usage", None)
        self._sink.record_call(
            run_id=self._run_id,
            agent_role=self._agent_role,
            turn_index=self._turn_index,
            step_index=self._step_index,
            system=system,
            messages=messages,
            tools=tools,
            response=response,
            usage=usage,
            latency_ms=latency_ms,
        )
        self._step_index += 1
        return response

    def bump_turn(self) -> None:
        self._turn_index += 1
        self._step_index = 0
```

`step_index` resets to 0 on each `bump_turn()` so that within a turn, `step_index` reads as the call ordinal in that turn (0, 1, 2, ...). Across turns the `(turn_index, step_index)` pair is unique per `(run_id, agent_role)`.

If `inner.call` raises, `record_call` is NOT invoked — partial / failed calls don't pollute the table. Counters stay where they were; the next successful call lands at the same `step_index`.

## Day-4 follow-up: `AnthropicLLMClient.last_usage`

One additive change to `src/mindframe/llm.py`:

```python
class AnthropicLLMClient:
    def __init__(self, *, api_key=None, model=..., max_tokens=..., max_retries=4) -> None:
        ...
        self.last_usage: dict[str, Any] | None = None

    def call(self, *, system, messages, tools) -> LLMResponse:
        ...
        message = self._client.messages.create(...)
        self.last_usage = self._extract_usage(message)
        ...
        return LLMResponse(...)

    @staticmethod
    def _extract_usage(message: Any) -> dict[str, Any] | None:
        usage = getattr(message, "usage", None)
        if usage is None:
            return None
        return {
            "input_tokens": getattr(usage, "input_tokens", None),
            "output_tokens": getattr(usage, "output_tokens", None),
            "cache_creation_input_tokens": getattr(usage, "cache_creation_input_tokens", None),
            "cache_read_input_tokens": getattr(usage, "cache_read_input_tokens", None),
        }
```

Public attribute, set after each successful `.call`. Existing tests in `tests/test_llm.py` are unaffected (none of them inspect `last_usage`). One new test confirms the attribute is populated from the SDK response.

## Harness wiring: `on_turn_complete`

Two additive kwargs:

```python
class Harness:
    def __init__(
        self,
        *,
        agent: Agent,
        cortex: Cortex,
        store: StateStore,
        run_id: str,
        max_turns: int = 50,
        on_turn_complete: Callable[[], None] | None = None,
    ) -> None: ...

class BaselineHarness:
    def __init__(
        self,
        *,
        llm: LLMClient,
        brain: Brain,
        app_tools: list[AppTool],
        max_turns: int = 50,
        max_agent_steps: int = 10,
        on_turn_complete: Callable[[], None] | None = None,
    ) -> None: ...
```

In each harness's `run`, after a successful turn boundary (Harness: after `cortex.run + save`; BaselineHarness: after `history.append(turn)`), call `if self._on_turn_complete is not None: self._on_turn_complete()`. The hook is NOT invoked on the finish path or on max_turns exit (no further turn after the boundary).

The harness imports nothing from `mindframe.logging`. Caller composes:

```python
logger = TrajectoryLogger("runs.duckdb")
agent_llm = LoggingLLMClient(inner=real_llm, sink=logger, run_id="r1", agent_role="agent")
cortex_llm = LoggingLLMClient(inner=real_llm, sink=logger, run_id="r1", agent_role="cortex")

agent = Agent(llm=agent_llm, ...)
cortex = Cortex(llm=cortex_llm, ...)
harness = Harness(
    agent=agent, cortex=cortex, store=store, run_id="r1",
    on_turn_complete=lambda: (agent_llm.bump_turn(), cortex_llm.bump_turn()),
)
harness.run(initial_state)
```

(Two `LoggingLLMClient` instances because each carries its own `agent_role`; both share the same sink.)

## Test plan — `tests/test_logging.py`

All tests use `tmp_path` for duckdb files and a `FakeLLMClient` (text-only stub that may carry a `last_usage` attribute).

1. **`test_trajectory_logger_creates_schema_on_init`** — opening a `TrajectoryLogger` against a fresh path produces a duckdb file with the `llm_calls` table; querying its schema returns the expected columns.
2. **`test_trajectory_logger_records_call_writes_row`** — `record_call(...)` followed by a SQL `SELECT *` returns one row with all fields populated correctly (timestamps roughly current, JSON columns deserialize back).
3. **`test_trajectory_logger_token_columns_null_when_usage_missing`** — `record_call(usage=None)` writes NULL for token columns.
4. **`test_trajectory_logger_close_releases_handle`** — after `close()`, the file is queryable with a fresh duckdb connection.
5. **`test_logging_llm_client_increments_step_index_per_call`** — three consecutive `.call(...)` invocations on the same `LoggingLLMClient` write rows with `step_index = 0, 1, 2`.
6. **`test_logging_llm_client_bump_turn_advances_turn_index_resets_step_index`** — call, bump_turn, call: rows have `(turn_index, step_index)` of `(0, 0)` and `(1, 0)`.
7. **`test_logging_llm_client_records_agent_role`** — two clients with different roles wrap the same sink; SQL filtering by `agent_role` retrieves only matching rows.
8. **`test_logging_llm_client_captures_latency`** — wraps a stub that sleeps briefly; `latency_ms` is greater than the sleep duration in ms.
9. **`test_logging_llm_client_pulls_last_usage_when_inner_has_it`** — wraps an inner with a `last_usage` attribute set; the recorded row's token columns reflect those values.
10. **`test_logging_llm_client_does_not_record_on_inner_exception`** — inner raises; the sink shows zero rows.
11. **`test_integration_two_logged_clients_share_one_sink`** — sink writes from two `LoggingLLMClient` instances land in the same table; ordering by `(turn_index, step_index)` is preserved.

Plus one new test in `tests/test_llm.py`:

12. **`test_call_populates_last_usage_from_sdk_response`** — fake SDK message with `usage` block; after `.call(...)`, `client.last_usage` is the expected dict.

## Domain-genericity

Nothing in the new modules or tests references domain terminology. `agent_role`, `run_id`, `turn_index` are all generic concepts.

## Integration with prior days

**Modified:**
- `src/mindframe/__init__.py` — export `LoggingLLMClient` and `TrajectoryLogger`. Final `__all__` ordering inserts them alphabetically.
- `src/mindframe/llm.py` — additive: `last_usage` attribute, `_extract_usage` static method.
- `src/mindframe/harness.py` — additive: `on_turn_complete` kwarg, single-line invocation in `run`.
- `src/mindframe/baseline.py` — additive: `on_turn_complete` kwarg, single-line invocation in `run`.

**Unchanged:**
- `src/mindframe/agents.py`, `context.py`, `state.py`, `persistence.py`, `brain.py`, `tools.py`, `types.py` — Day 6 doesn't touch any.
- All 87 tests from Day 5 keep passing unchanged. The `on_turn_complete` kwarg defaults to `None`, so existing harness/baseline tests don't break.

**New:**
- `src/mindframe/logging.py` — `TrajectoryLogger` and `LoggingLLMClient`.
- `tests/test_logging.py` — eleven tests above.

## Verification
- 87 Day-5 tests still pass (86 + 1 skipped) unchanged.
- 11 new logging tests + 1 new llm test → 99 collected (98 pass + 1 skip).
- `ruff` clean (line length 100), `mypy --strict src tests` clean across 22 source files.
- Domain-leak grep clean.
- Day-1 sanity grep clean.
- `git log 3a46059..HEAD --oneline` shows exactly one commit: `Day 6: trajectory logging`.

## Out of scope (explicitly deferred)
- **AgentTurn record table.** Reconstructible from raw LLM I/O; ship if/when analytics pain warrants.
- **Parquet export.** `pyarrow` is in deps for whenever Day-7+ needs it.
- **`resume_from_step` API.** Different feature; lands when actually needed.
- **Baseline-side `StateStore`.** Baseline has no `MindState`; logging covers the trajectory-recording need.
- **Multi-provider abstraction.** mindframe is Anthropic-native; the `LLMClient` Protocol is the seam.
- **Comparison harness.** A `compare_runs(...)` helper that reads two `run_id`s out of duckdb and aggregates is a Day-7+ analytics task once we know what aggregations matter.
