# Implementation plan — Day 10 `app_tools_factory`

**Spec:** `docs/superpowers/specs/2026-05-07-app-tools-factory-design.md`
**Goal:** ship one new optional kwarg + 3 new tests in a single `Day 10: app_tools_factory for run_comparison` commit on top of `c67f35e`.

## Standing constraints
- Domain-generic. `MindState{goal, mindstate}` frozen. No new deps. uv-only. mypy --strict + ruff clean. Single commit.

## Tasks

### Task 1: extend `run_comparison`

**Edit `src/mindframe/orchestration.py`:**

1. Add `from collections.abc import Callable` to imports.
2. Update the docstring at the top of the file to mention the factory option.
3. Change the `run_comparison` signature:
   - Make `app_tools` default to `None` and union with `None` in its annotation.
   - Add `app_tools_factory: Callable[[], list[AppTool]] | None = None,` immediately after `app_tools`.
4. Add the validation block at the very top of the function body, before any LLM client construction:
   ```python
   if (app_tools is None) == (app_tools_factory is None):
       raise ValueError(
           "run_comparison: pass exactly one of app_tools or app_tools_factory"
       )
   ```
5. Add a small helper inside the function:
   ```python
   def _build_tools() -> list[AppTool]:
       if app_tools is not None:
           return app_tools
       assert app_tools_factory is not None  # validated above
       return app_tools_factory()
   ```
6. Replace the two existing `app_tools=app_tools` references (one in `Agent(...)`, one in `BaselineHarness(...)`) with `app_tools=mf_tools` and `app_tools=bl_tools` respectively, where:
   ```python
   mf_tools = _build_tools()
   # ... existing mindframe-side code, with Agent(app_tools=mf_tools, ...)
   bl_tools = _build_tools()
   # ... existing baseline-side code, with BaselineHarness(app_tools=bl_tools, ...)
   ```
   `mf_tools` is built before the mindframe Agent constructor; `bl_tools` is built before the BaselineHarness constructor.

7. Update the `run_comparison` docstring:
   - Document the `app_tools` / `app_tools_factory` mutual exclusion.
   - Note: when `app_tools` is given, both sides receive the same list reference (Day 8 semantics preserved). When `app_tools_factory` is given, each side gets a fresh list built by a fresh invocation.

**Verify Task 1:**
- `uv run ruff check src tests demos` — clean.
- `uv run mypy --strict src tests demos` — clean (32 source files reported).
- `uv run pytest -q` — 130 passed + 1 skipped (existing tests still pass with `app_tools=...`).

### Task 2: tests for the new behavior

**Append to `tests/test_orchestration.py`:**

```python
# ------------------------------------------------------------------
# app_tools_factory (Day 10)
# ------------------------------------------------------------------


def test_run_comparison_factory_called_per_side(tmp_path: Path) -> None:
    """Factory is invoked once per side, with each side getting a fresh list."""
    from mindframe import run_comparison

    brain = Brain(tmp_path / "brain")
    store = StateStore(tmp_path / "store.db")
    logger = TrajectoryLogger(tmp_path / "trajectory.duckdb")
    stub = StubLLM(responses=[_finish_response("mf-done"), _finish_response("bl-done")])

    built: list[list[AppTool]] = []

    def factory() -> list[AppTool]:
        tools = [_echo_tool()]
        built.append(tools)
        return tools

    run_comparison(
        MindState(goal="g", mindstate=""),
        llm=stub,
        brain=brain,
        app_tools_factory=factory,
        store=store,
        logger=logger,
        run_id="rid",
        max_turns=2,
    )
    assert len(built) == 2
    assert built[0] is not built[1]


def test_run_comparison_rejects_both_app_tools_and_factory(tmp_path: Path) -> None:
    """Passing both app_tools and app_tools_factory raises before any LLM call."""
    from mindframe import run_comparison

    brain = Brain(tmp_path / "brain")
    store = StateStore(tmp_path / "store.db")
    logger = TrajectoryLogger(tmp_path / "trajectory.duckdb")
    stub = StubLLM(responses=[])  # no responses; should never be called

    with pytest.raises(ValueError, match="exactly one"):
        run_comparison(
            MindState(goal="g", mindstate=""),
            llm=stub,
            brain=brain,
            app_tools=[_echo_tool()],
            app_tools_factory=lambda: [_echo_tool()],
            store=store,
            logger=logger,
            run_id="rid",
            max_turns=2,
        )


def test_run_comparison_rejects_neither_app_tools_nor_factory(tmp_path: Path) -> None:
    """Passing neither app_tools nor app_tools_factory raises before any LLM call."""
    from mindframe import run_comparison

    brain = Brain(tmp_path / "brain")
    store = StateStore(tmp_path / "store.db")
    logger = TrajectoryLogger(tmp_path / "trajectory.duckdb")
    stub = StubLLM(responses=[])

    with pytest.raises(ValueError, match="exactly one"):
        run_comparison(
            MindState(goal="g", mindstate=""),
            llm=stub,
            brain=brain,
            store=store,
            logger=logger,
            run_id="rid",
            max_turns=2,
        )
```

**Verify Task 2:**
- `uv run pytest tests/test_orchestration.py -q` — 10 passed (was 7, +3 new).
- `uv run pytest -q` — 133 passed + 1 skipped.
- `uv run ruff check src tests demos` — clean.
- `uv run mypy --strict src tests demos` — clean.

### Task 3: final verification + commit

```
uv run pytest -q
uv run ruff check src tests demos
uv run mypy --strict src tests demos
rg -i "pareto|nsga|smote|imbalanced|minority class" src tests demos
git diff --stat
```

Expected:
- pytest: `133 passed, 1 skipped`.
- ruff + mypy: clean.
- Domain-leak grep: zero.
- diff: only `src/mindframe/orchestration.py` (modified), `tests/test_orchestration.py` (modified), and the two new docs (added).

**Commit:**
```
git add -A
git commit -m "$(cat <<'EOF'
Day 10: app_tools_factory for run_comparison

Add an optional `app_tools_factory: Callable[[], list[AppTool]] | None`
kwarg to run_comparison(...). Callers with stateful tool handlers (e.g.,
the Day-9 grid demo, whose tools close over a mutable Player position)
can now use the orchestrator without leaking state between sides — the
factory is invoked once per side, so each gets a fresh tool list.

`app_tools` and `app_tools_factory` are mutually exclusive: passing
both, or neither, raises ValueError before any LLM client is built.
Existing callers that pass `app_tools=...` are unaffected; both sides
still receive the same list reference in that path, preserving Day 8
semantics.

3 new tests in test_orchestration.py: factory-called-per-side, rejects
both, rejects neither. Total: 133 passed + 1 skipped. ruff clean,
mypy --strict clean, domain-leak grep clean.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

## Critical files
- **Modified:** `src/mindframe/orchestration.py`, `tests/test_orchestration.py`.
- **New:** spec + plan markdown (this file + the design doc).
- **Unchanged:** everything else.

## Verification (final)
- `uv run pytest -q` — 133 passed + 1 skipped.
- `uv run ruff check src tests demos` — clean.
- `uv run mypy --strict src tests demos` — clean across 32+ source files.
- Domain-leak grep — zero.
- Single commit `Day 10: app_tools_factory for run_comparison` on top of `c67f35e`.
