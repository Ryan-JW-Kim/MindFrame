"""Day-7 analytics helpers for the trajectory logging duckdb file.

Three public free functions read from a ``TrajectoryLogger`` and return
plain Python data structures suitable for ad-hoc analysis and
head-to-head run comparison. None of them mutate the database; each
opens its own fresh read-only duckdb connection per call so analytics
is decoupled from the writer's connection state and works whether the
logger is open or closed.

``summarize_run`` aggregates totals and per-role breakdowns in a single
SQL pass via ``GROUP BY GROUPING SETS ((), (agent_role))``.
``compare_runs`` calls ``summarize_run`` twice and computes ``b - a``
deltas. ``load_calls`` returns one dict per row with the three JSON
columns deserialized; an optional ``agent_role`` filter narrows the
result.
"""

from __future__ import annotations

import json
from typing import Any

import duckdb

from mindframe.logging import TrajectoryLogger


def _open_read_only(logger: TrajectoryLogger) -> duckdb.DuckDBPyConnection:
    """Open a fresh read-only duckdb connection on the logger's path.

    Caller is responsible for closing the connection.
    """
    return duckdb.connect(str(logger._path), read_only=True)


def _mean_latency(total_latency_ms: int, calls: int) -> float | None:
    """``total / calls`` or ``None`` when ``calls == 0``."""
    if calls == 0:
        return None
    return total_latency_ms / calls


def _cache_hit_ratio(cache_read: int, cache_creation: int) -> float | None:
    """``cache_read / (cache_read + cache_creation)`` or ``None`` when the sum is 0."""
    denom = cache_read + cache_creation
    if denom == 0:
        return None
    return cache_read / denom


def _scope_block(
    *,
    calls: int,
    total_latency_ms: int,
    input_tokens: int,
    output_tokens: int,
    cache_creation: int,
    cache_read: int,
) -> dict[str, Any]:
    """Per-role block: token totals, latency totals, derived ratios."""
    return {
        "calls": calls,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_creation_input_tokens": cache_creation,
        "cache_read_input_tokens": cache_read,
        "total_latency_ms": total_latency_ms,
        "mean_latency_ms": _mean_latency(total_latency_ms, calls),
        "cache_hit_ratio": _cache_hit_ratio(cache_read, cache_creation),
    }


_SUMMARIZE_SQL = """
SELECT
    agent_role,
    COUNT(*)                                                  AS calls,
    COALESCE(SUM(latency_ms), 0)                              AS total_latency_ms,
    COALESCE(SUM(input_tokens), 0)                            AS input_tokens,
    COALESCE(SUM(output_tokens), 0)                           AS output_tokens,
    COALESCE(SUM(cache_creation_input_tokens), 0)             AS cache_creation,
    COALESCE(SUM(cache_read_input_tokens), 0)                 AS cache_read
FROM llm_calls
WHERE run_id = ?
GROUP BY GROUPING SETS ((), (agent_role))
"""


def summarize_run(logger: TrajectoryLogger, run_id: str) -> dict[str, Any]:
    """Per-run aggregations: totals, derived ratios, per-role breakdown.

    Returns a dict with run-level totals (``total_calls``,
    ``total_latency_ms``, ``mean_latency_ms``, four token totals,
    ``cache_hit_ratio``) plus a ``by_role`` mapping populated only for
    roles present in the run.

    Edge cases:
    - Run with no rows: every total is ``0``, ratios are ``None``,
      ``by_role`` is empty.
    - All-NULL token columns (e.g., ``StubLLM`` inner): token totals
      coalesce to ``0`` and ``cache_hit_ratio`` is ``None``.
    """
    conn = _open_read_only(logger)
    try:
        rows = conn.execute(_SUMMARIZE_SQL, [run_id]).fetchall()
    finally:
        conn.close()

    total_calls = 0
    total_latency_ms = 0
    total_input = 0
    total_output = 0
    total_cache_creation = 0
    total_cache_read = 0
    by_role: dict[str, dict[str, Any]] = {}

    for row in rows:
        (role, calls, latency, input_t, output_t, cache_creation, cache_read) = row
        if role is None:
            total_calls = calls
            total_latency_ms = latency
            total_input = input_t
            total_output = output_t
            total_cache_creation = cache_creation
            total_cache_read = cache_read
        else:
            by_role[role] = _scope_block(
                calls=calls,
                total_latency_ms=latency,
                input_tokens=input_t,
                output_tokens=output_t,
                cache_creation=cache_creation,
                cache_read=cache_read,
            )

    return {
        "run_id": run_id,
        "total_calls": total_calls,
        "total_latency_ms": total_latency_ms,
        "mean_latency_ms": _mean_latency(total_latency_ms, total_calls),
        "total_input_tokens": total_input,
        "total_output_tokens": total_output,
        "total_cache_creation_input_tokens": total_cache_creation,
        "total_cache_read_input_tokens": total_cache_read,
        "cache_hit_ratio": _cache_hit_ratio(total_cache_read, total_cache_creation),
        "by_role": by_role,
    }


_DELTA_KEYS_INT = (
    "total_calls",
    "total_latency_ms",
    "total_input_tokens",
    "total_output_tokens",
    "total_cache_creation_input_tokens",
    "total_cache_read_input_tokens",
)

_DELTA_KEYS_OPTIONAL_FLOAT = (
    "mean_latency_ms",
    "cache_hit_ratio",
)


def _compute_deltas(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Per-metric ``b - a`` deltas. Optional fields produce ``None`` if either side is None."""
    deltas: dict[str, Any] = {}
    for key in _DELTA_KEYS_INT:
        deltas[key] = b[key] - a[key]
    for key in _DELTA_KEYS_OPTIONAL_FLOAT:
        a_value = a[key]
        b_value = b[key]
        deltas[key] = None if a_value is None or b_value is None else b_value - a_value
    return deltas


def compare_runs(
    logger: TrajectoryLogger, run_id_a: str, run_id_b: str
) -> dict[str, Any]:
    """Pair of summaries plus per-metric ``b - a`` deltas.

    Returns ``{"a": summary_a, "b": summary_b, "deltas": ...}``.
    Deltas for ``mean_latency_ms`` and ``cache_hit_ratio`` are ``None``
    when either side is ``None`` (e.g., one of the runs is empty or has
    all-NULL token columns).

    ``by_role`` is intentionally NOT diffed - different runs may have
    different role sets (e.g., mindframe has both ``agent`` and
    ``cortex``, baseline has only ``agent``). Caller can compute role
    deltas from ``a["by_role"]`` and ``b["by_role"]`` if needed.
    """
    a = summarize_run(logger, run_id_a)
    b = summarize_run(logger, run_id_b)
    return {"a": a, "b": b, "deltas": _compute_deltas(a, b)}


_LOAD_COLUMNS = (
    "run_id", "agent_role", "turn_index", "step_index", "timestamp",
    "system", "messages_json", "tools_json", "response_text",
    "tool_calls_json", "stop_reason",
    "input_tokens", "output_tokens",
    "cache_creation_input_tokens", "cache_read_input_tokens",
    "latency_ms",
)

_JSON_COLUMNS = ("messages_json", "tools_json", "tool_calls_json")


def load_calls(
    logger: TrajectoryLogger,
    run_id: str,
    *,
    agent_role: str | None = None,
) -> list[dict[str, Any]]:
    """Return one dict per row for a run, ordered by ``(turn_index, step_index)``.

    Each dict has all 16 columns from the ``llm_calls`` table; the three
    JSON columns (``messages_json``, ``tools_json``, ``tool_calls_json``)
    are deserialized via ``json.loads`` so callers don't have to. Other
    columns (including ``timestamp``) are passed through unchanged.

    The optional ``agent_role`` filter narrows the result to one role.
    """
    column_list = ", ".join(_LOAD_COLUMNS)
    if agent_role is None:
        sql = (
            f"SELECT {column_list} FROM llm_calls "
            "WHERE run_id = ? ORDER BY turn_index ASC, step_index ASC"
        )
        params: list[Any] = [run_id]
    else:
        sql = (
            f"SELECT {column_list} FROM llm_calls "
            "WHERE run_id = ? AND agent_role = ? "
            "ORDER BY turn_index ASC, step_index ASC"
        )
        params = [run_id, agent_role]

    conn = _open_read_only(logger)
    try:
        rows = conn.execute(sql, params).fetchall()
    finally:
        conn.close()

    result: list[dict[str, Any]] = []
    for row in rows:
        record: dict[str, Any] = dict(zip(_LOAD_COLUMNS, row, strict=True))
        for json_column in _JSON_COLUMNS:
            record[json_column] = json.loads(record[json_column])
        result.append(record)
    return result
