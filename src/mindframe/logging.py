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

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb

from mindframe.types import LLMClient, LLMResponse


_SCHEMA = """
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
"""


class TrajectoryLogger:
    """Owns a duckdb connection and the append-only ``llm_calls`` table."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = duckdb.connect(str(self._path))
        self._conn.execute(_SCHEMA)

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
    ) -> None:
        """Persist one LLM call record. Append-only; PK collisions raise."""
        tool_calls_payload = [
            {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
            for tc in response.tool_calls
        ]
        self._conn.execute(
            """
            INSERT INTO llm_calls (
                run_id, agent_role, turn_index, step_index, timestamp,
                system, messages_json, tools_json, response_text,
                tool_calls_json, stop_reason,
                input_tokens, output_tokens,
                cache_creation_input_tokens, cache_read_input_tokens,
                latency_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                agent_role,
                turn_index,
                step_index,
                datetime.now(timezone.utc),
                system,
                json.dumps(messages),
                json.dumps(tools),
                response.text,
                json.dumps(tool_calls_payload),
                response.stop_reason,
                usage.get("input_tokens") if usage else None,
                usage.get("output_tokens") if usage else None,
                usage.get("cache_creation_input_tokens") if usage else None,
                usage.get("cache_read_input_tokens") if usage else None,
                latency_ms,
            ),
        )

    def close(self) -> None:
        self._conn.close()

    @contextmanager
    def read_only(self) -> Iterator[None]:
        """Briefly close the writer so a read-only connection can open.

        duckdb refuses a read-only connection while a read-write
        connection on the same file is open. Analytics helpers
        (``compare_runs``, ``summarize_run``, ``load_calls``) open their
        own read-only connection per call; wrap those calls in this
        context manager to release and reacquire the writer around them.
        """
        self._conn.close()
        try:
            yield
        finally:
            self._conn = duckdb.connect(str(self._path))

    def __enter__(self) -> "TrajectoryLogger":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


class LoggingLLMClient:
    """Decorator implementing the ``LLMClient`` Protocol.

    Wraps any inner ``LLMClient`` (production or stub), times each call,
    and writes one row per call into the supplied ``TrajectoryLogger``.
    Owns its own ``step_index`` (incremented per call) and ``turn_index``
    (incremented by ``bump_turn()``); harnesses call ``bump_turn()`` at
    turn boundaries via the ``on_turn_complete`` hook.

    If ``inner.call`` raises, no row is recorded and counters do NOT
    advance — the next successful call lands at the same ``step_index``.

    Token-count and cache-hit fields come from ``inner.last_usage`` if
    that attribute exists (Day-4 ``AnthropicLLMClient`` sets it after
    each call); otherwise NULLs are written.
    """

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
        """Advance turn_index and reset step_index to 0."""
        self._turn_index += 1
        self._step_index = 0
