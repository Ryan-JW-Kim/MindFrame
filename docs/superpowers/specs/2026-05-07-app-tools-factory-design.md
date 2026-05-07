# `app_tools_factory` for `run_comparison` — mindframe Day 10

**Status:** design-locked 2026-05-07 (Day 10 of 14)
**Scope:** add an optional `app_tools_factory: Callable[[], list[AppTool]] | None` kwarg to `run_comparison(...)` so callers with stateful tool handlers (mutable closure state) can use the orchestrator without leaking state across sides.

## Context
The Day 9 grid demo couldn't use `run_comparison` directly: its tool handlers close over a mutable `Player` position, and the orchestrator's single `app_tools: list[AppTool]` is shared across mindframe and baseline. With shared tools, baseline would start where mindframe ended. Day 10 closes the gap with one optional kwarg; existing callers are unaffected.

## Architectural decisions

1. **Optional kwarg, mutually exclusive with `app_tools`.** Caller passes exactly one of `app_tools` or `app_tools_factory`. Passing both, or neither, raises `ValueError`.
2. **`app_tools` becomes optional with default `None`.** Existing call sites that pass it positionally-by-keyword keep working unchanged.
3. **Factory called twice, once per side.** Both calls happen inside `run_comparison` before each harness is built. If the factory raises, the error propagates as-is.
4. **No per-side factories (e.g., `mindframe_tools_factory` / `baseline_tools_factory`).** YAGNI; tools are the same shape on both sides for any sensible head-to-head.
5. **Argument validation up-front.** The mutual-exclusion check runs before any LLM client is built, so misuse never wastes tokens.

## Module changes

### `src/mindframe/orchestration.py`

**Signature:**
```python
def run_comparison(
    initial_state: MindState,
    *,
    llm: LLMClient,
    brain: Brain,
    app_tools: list[AppTool] | None = None,
    app_tools_factory: Callable[[], list[AppTool]] | None = None,
    store: StateStore,
    logger: TrajectoryLogger,
    run_id: str,
    domain_addendum: str = "",
    max_turns: int = 50,
    max_agent_steps: int = 10,
    max_cortex_steps: int = 15,
) -> RunComparison:
```

**Validation (top of function):**
```python
if (app_tools is None) == (app_tools_factory is None):
    raise ValueError(
        "run_comparison: pass exactly one of app_tools or app_tools_factory"
    )
```

**Internal use:**
```python
def _build_tools() -> list[AppTool]:
    if app_tools is not None:
        return app_tools
    assert app_tools_factory is not None  # for mypy
    return app_tools_factory()

mf_tools = _build_tools()
# ... build mindframe path with mf_tools
bl_tools = _build_tools()
# ... build baseline path with bl_tools
```

When `app_tools` is given, `mf_tools` and `bl_tools` are the **same list reference** (preserving Day 8 semantics for static-tool callers). When `app_tools_factory` is given, each side gets a **fresh list** built by a fresh invocation.

### `src/mindframe/__init__.py`

No changes. `run_comparison` and `RunComparison` are already exported.

## Test plan — `tests/test_orchestration.py`

**Updated tests (none — existing 7 tests already pass `app_tools=...` and remain valid).**

**New tests (3):**

1. **`test_run_comparison_factory_called_per_side`** — pass `app_tools_factory` returning fresh tool lists with a counter in the closure; assert factory invoked exactly twice; assert the two lists are distinct objects (`is not`).
2. **`test_run_comparison_rejects_both_app_tools_and_factory`** — passing both kwargs raises `ValueError` with message containing `"exactly one"`. No LLM calls happen.
3. **`test_run_comparison_rejects_neither`** — passing neither raises `ValueError`.

Total tests after Day 10: 130 prior + 3 new = 133 collected (132 pass + 1 skip).

## Domain-genericity

No domain-specific terminology touched.

## Verification

- 130 prior tests still pass unchanged.
- 3 new tests pass.
- `uv run pytest -q`, `uv run ruff check src tests demos`, `uv run mypy --strict src tests demos` all clean.
- Domain-leak grep clean.
- Single `Day 10: app_tools_factory for run_comparison` commit on top of `c67f35e`.

## Out of scope

- Per-side factories (`mindframe_tools_factory` / `baseline_tools_factory`).
- Async factories.
- Updating the grid demo (`demos/grid/compare.py`) to use `run_comparison` with the new factory. Defer until/unless Day 11+ surfaces a reason to refactor; current inline orchestration is fine.
- Any `__init__.py` changes (already exports the function).
