# Analytics helper — mindframe Day 7

**Status:** design-locked 2026-04-24 (Day 7 of 14)
**Scope:** ship three free functions that read from a Day-6 `TrajectoryLogger` duckdb file and return Python data structures suitable for ad-hoc analysis and head-to-head comparison. Lands `summarize_run`, `compare_runs`, and `load_calls` in a new `src/mindframe/analytics.py`.

## Context
Day 6 closed the data-capture loop: every LLM call from a mindframe or baseline run lands in a single duckdb table, keyed by `(run_id, agent_role, turn_index, step_index)` with token counts, cache stats, and latency. Day 7 closes the data-readout loop: small, focused functions that turn that table into the answer to "is mindframe cheaper / faster / more cached than baseline?" without forcing every consumer to write SQL.

## Architectural decisions (locked during brainstorm)

1. **Free functions, not a class.** Three functions in `src/mindframe/analytics.py`. The query layer is stateless; a class would add ceremony.
2. **`summarize_run` returns totals + derived ratios.** Token totals, latency totals, `mean_latency_ms`, `cache_hit_ratio`, plus a `by_role` breakdown. Every metric the head-to-head story needs is in one call.
3. **`compare_runs` returns `{a, b, deltas}`.** Both summaries plus per-metric `b - a` deltas; positive means B used more. Caller composes whatever output they want.
4. **`load_calls` returns plain dicts with JSON columns deserialized.** Most flexible; caller filters / iterates. Optional `agent_role` filter.
5. **Analytics functions open their own read-only duckdb connection** from `logger._path`. Decoupled from the writer's connection state; works whether the logger is open or closed.

## Module layout

### `src/mindframe/analytics.py`

Three public functions:

```python
def summarize_run(logger: TrajectoryLogger, run_id: str) -> dict[str, Any]: ...

def compare_runs(
    logger: TrajectoryLogger, run_id_a: str, run_id_b: str
) -> dict[str, Any]: ...

def load_calls(
    logger: TrajectoryLogger,
    run_id: str,
    *,
    agent_role: str | None = None,
) -> list[dict[str, Any]]: ...
```

Internal helper:
```python
def _open_read_only(logger: TrajectoryLogger) -> duckdb.DuckDBPyConnection: ...
```
Opens `duckdb.connect(str(logger._path), read_only=True)`. Caller is responsible for closing. The analytics functions wrap the connection in `try/finally close()` so callers never see the connection.

## `summarize_run`

**Algorithm:**
1. Open read-only connection on `logger._path`.
2. Run one SQL with `GROUP BY GROUPING SETS ((), (agent_role))`:
   ```sql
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
   ```
3. The row with `agent_role IS NULL` is the run total; the rest are per-role.
4. Compute derived fields per scope:
   - `mean_latency_ms` = `total_latency_ms / calls` (Python float division), or `None` if `calls == 0`.
   - `cache_hit_ratio` = `cache_read / (cache_read + cache_creation)`, or `None` if `(cache_read + cache_creation) == 0`.
5. Build the return dict:
   ```python
   {
       "run_id": run_id,
       "total_calls": int,
       "total_latency_ms": int,
       "mean_latency_ms": float | None,
       "total_input_tokens": int,
       "total_output_tokens": int,
       "total_cache_creation_input_tokens": int,
       "total_cache_read_input_tokens": int,
       "cache_hit_ratio": float | None,
       "by_role": {
           "agent": {
               "calls": int,
               "input_tokens": int,
               "output_tokens": int,
               "cache_creation_input_tokens": int,
               "cache_read_input_tokens": int,
               "total_latency_ms": int,
               "mean_latency_ms": float | None,
               "cache_hit_ratio": float | None,
           },
           "cortex": {...},
       },
   }
   ```

**Edge cases:**
- Empty run (no rows for `run_id`): `total_calls = 0`, all token totals 0, `mean_latency_ms = None`, `cache_hit_ratio = None`, `by_role = {}`.
- Run with all-NULL token columns (e.g., `StubLLM` inner): `total_input_tokens = 0` etc. `cache_hit_ratio = None`.
- Single role only: `by_role` has one entry.

## `compare_runs`

```python
def compare_runs(
    logger: TrajectoryLogger, run_id_a: str, run_id_b: str
) -> dict[str, Any]:
    a = summarize_run(logger, run_id_a)
    b = summarize_run(logger, run_id_b)
    return {"a": a, "b": b, "deltas": _compute_deltas(a, b)}
```

`_compute_deltas` returns `b[k] - a[k]` for these top-level keys:
- `total_calls`
- `total_latency_ms`
- `mean_latency_ms` (None if either side is None)
- `total_input_tokens`
- `total_output_tokens`
- `total_cache_creation_input_tokens`
- `total_cache_read_input_tokens`
- `cache_hit_ratio` (None if either side is None)

`by_role` is NOT diffed at the role level — roles can differ between runs (mindframe has both `agent` and `cortex`; baseline has only `agent`), so a role-by-role delta would be misleading. Caller can compute it from `a["by_role"]` and `b["by_role"]` if needed.

## `load_calls`

**Algorithm:**
1. Open read-only connection.
2. Build the SQL with optional filter:
   ```sql
   SELECT run_id, agent_role, turn_index, step_index, timestamp,
          system, messages_json, tools_json, response_text,
          tool_calls_json, stop_reason,
          input_tokens, output_tokens,
          cache_creation_input_tokens, cache_read_input_tokens,
          latency_ms
   FROM llm_calls
   WHERE run_id = ?
     [AND agent_role = ?]    -- only when filter passed
   ORDER BY turn_index ASC, step_index ASC
   ```
3. For each row, build a dict with all 16 columns; deserialize the three JSON columns (`messages_json`, `tools_json`, `tool_calls_json`) via `json.loads`. The deserialized values land in the dict under their original column names — i.e., the returned dict has `"messages_json": list[dict]`, not `"messages": ...`.
4. `timestamp` arrives from duckdb as a `datetime` object; pass through unchanged.

**Edge cases:**
- Empty result: returns `[]`.
- Filter matches no rows: returns `[]`.

## Domain-genericity

Nothing in `analytics.py` or its tests references domain terminology. All metric names are generic.

## Test plan — `tests/test_analytics.py`

All tests use `tmp_path` and a helper that creates a `TrajectoryLogger` and inserts hand-crafted rows via `record_call(...)`. No `LoggingLLMClient` involvement — tests target the read path purely.

1. **`test_summarize_empty_run_returns_zeros_and_nones`** — `run_id` not present → `total_calls=0`, all token totals 0, `mean_latency_ms is None`, `cache_hit_ratio is None`, `by_role == {}`.
2. **`test_summarize_run_totals_match_hand_computed`** — insert 3 rows with known token / latency values; verify each total equals the hand-computed sum.
3. **`test_summarize_run_mean_latency_ms_computed`** — three rows with latencies `[100, 200, 300]` → `total = 600`, `mean = 200.0`.
4. **`test_summarize_run_cache_hit_ratio_computed`** — `cache_creation=100`, `cache_read=300` → ratio = `0.75`.
5. **`test_summarize_run_cache_hit_ratio_none_when_both_zero`** — token NULLs (StubLLM-style) → `cache_hit_ratio is None`.
6. **`test_summarize_run_token_nulls_coalesce_to_zero`** — three rows with `input_tokens=NULL` → `total_input_tokens == 0`.
7. **`test_summarize_run_by_role_populated_only_for_present_roles`** — insert rows for `agent` only → `by_role.keys() == {"agent"}`; insert rows for `agent` + `cortex` → both present.
8. **`test_compare_runs_deltas_are_b_minus_a`** — known A and B summaries; verify each delta key matches `b - a`.
9. **`test_compare_runs_derived_deltas_none_when_either_side_none`** — A has zero calls (mean_latency_ms is None); deltas for `mean_latency_ms` and `cache_hit_ratio` are `None`.
10. **`test_load_calls_returns_ordered_rows_with_json_deserialized`** — insert 3 rows in non-monotonic insert order with the same `run_id` but different `(turn_index, step_index)`; assert returned rows are ordered correctly and `messages_json` / `tools_json` / `tool_calls_json` are deserialized to lists/dicts.
11. **`test_load_calls_agent_role_filter_narrows_results`** — insert two roles' rows; filter by one role; only those rows return.

## Integration with prior days

**Modified:**
- `src/mindframe/__init__.py` — export `summarize_run`, `compare_runs`, `load_calls`.

**Unchanged:**
- `src/mindframe/agents.py`, `baseline.py`, `brain.py`, `context.py`, `harness.py`, `llm.py`, `logging.py`, `persistence.py`, `state.py`, `tools.py`, `types.py`.
- All 104 tests from Day 6 keep passing unchanged.

**New:**
- `src/mindframe/analytics.py` — three public functions + private helpers.
- `tests/test_analytics.py` — eleven tests above.

## Verification
- 104 Day-6 tests still pass (103 + 1 skipped) unchanged.
- 11 new analytics tests → 115 collected (114 pass + 1 skip).
- `ruff` clean (line length 100), `mypy --strict src tests` clean across 23 source files.
- Domain-leak grep clean.
- Day-1 sanity grep clean.
- `git log 9024825..HEAD --oneline` shows exactly one commit: `Day 7: analytics helper`.

## Out of scope (explicitly deferred)
- **`stop_reason` distribution.** Niche; reconstructible from `load_calls` if needed.
- **Turn-level analytics** (e.g., `summarize_turn(run_id, turn_index)`). Defer until a consumer needs it.
- **Parquet export.** `pyarrow` is in deps for whenever a future day needs it.
- **Comparison harness** (`run_baseline_and_mindframe(initial_state, ...)`). Day 7 does the analytics; orchestration is its own spec.
- **pandas / polars integration.** Functions return plain dicts and lists; callers can convert if they want.
- **Trend analysis across multiple runs.** Day 7 is per-run / pair-of-runs only.
- **CLI / report rendering.** Caller composes output.
- **Mutation / cleanup.** Analytics is read-only.
