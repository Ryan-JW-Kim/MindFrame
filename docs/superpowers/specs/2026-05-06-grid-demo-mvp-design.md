# Grid demo MVP — mindframe Day 9

**Status:** design-locked 2026-05-06 (Day 9 of 14)
**Scope:** ship a self-contained `demos/grid/` MVP that drives mindframe (Agent + Cortex via `Harness`) and `BaselineHarness` back-to-back on a 5×5 grid-navigation task against the real Anthropic API, with both runs writing to a shared `TrajectoryLogger`. After both runs finish, render a head-to-head summary via `compare_runs`. The demo doubles as the first real-LLM smoke test of the library before any external consumer (repo 3) imports it.

## Context
Days 1-8 closed the mindframe library: state, persistence, brain, tools, agents, harness, LLM client, baseline, trajectory logging, analytics, and the run-comparison orchestrator. None of it has been driven against a real API on a real task end-to-end. Day 9 builds the smallest possible exercise that touches every public surface area worth touching, and prints a result a human can eyeball.

## Architectural decisions (locked, no brainstorm)

1. **Pure-Python grid environment.** A 5×5 grid with walls, an immutable `Grid` level + a mutable `Player` position holder. No external services, no randomness in tests. Domain-generic.
2. **Two tools only.** `look_around()` and `move(direction)`. Anything more is YAGNI for an MVP.
3. **Real Anthropic LLM only.** No stub fallback. `ANTHROPIC_API_KEY` loaded from `.env` via `python-dotenv` (already in deps).
4. **Hand-crafted initial `MindState`.** Skip Initializer for MVP — it is human-in-the-loop and doesn't fit a one-shot scriptable demo cleanly. Initializer is a Day-10 candidate.
5. **Demo inlines its own two-side orchestration; does NOT call `run_comparison`.** The grid agent's position is mutable state held by the tool handlers. `run_comparison(...)` takes one `app_tools: list[AppTool]` shared across both sides — sharing tools between sides would mean baseline starts where mindframe ended. The demo builds fresh tools + fresh `Player` per side, then calls `compare_runs(logger, …)` for analytics. This surfaces a real library finding: `run_comparison` could grow an `app_tools_factory` kwarg. Documented as a follow-up.
6. **Mindframe runs first; baseline second.** Same convention as the orchestrator.
7. **Errors propagate.** `harness.run` / `baseline.run` are not wrapped in try/except. Logger close is in a `finally`.
8. **Workspace at `demos/.workspace/`.** Brain, StateStore, and trajectory duckdb file live there. Gitignored.

## Module layout

### `demos/__init__.py`
Empty; makes `demos` a Python package so `python -m demos.grid.compare` works.

### `demos/grid/__init__.py`
```python
"""Grid-navigation demo for mindframe."""
from demos.grid.grid import Grid, Player, default_grid, make_grid_tools

__all__ = ["Grid", "Player", "default_grid", "make_grid_tools"]
```

### `demos/grid/grid.py`

**`Grid`** — frozen dataclass, immutable level data:
- Fields: `width: int`, `height: int`, `walls: frozenset[tuple[int, int]]`, `start: tuple[int, int]`, `goal: tuple[int, int]`.
- Methods:
  - `in_bounds(x, y) -> bool`
  - `is_wall(x, y) -> bool`
  - `is_goal(x, y) -> bool`
  - `render(player: Player, visited: set[tuple[int, int]] | None = None) -> str` — multi-line ASCII (`S`/`G`/`#`/`.`/`@` with optional `*` for visited).

**`Player`** — mutable position holder (regular dataclass, not frozen):
- Field: `position: tuple[int, int]`.
- Method: `reset(start: tuple[int, int]) -> None`.

**`default_grid()`** — canonical 5×5 fixture. Coordinate convention: `(x, y)` with `x` going east (right) and `y` going south (down). Origin `(0, 0)` is top-left.
```
y=0  . . . # G
y=1  . # . # .
y=2  . # . . .
y=3  . # # # .
y=4  S . . . .
     0 1 2 3 4 (x)
```
- `start = (0, 4)` (bottom-left), `goal = (4, 0)` (top-right).
- `walls = frozenset({(3,0), (1,1), (3,1), (1,2), (1,3), (2,3), (3,3)})`.
- One winding path requires ~12 moves; the naïve "go east then north" hits walls.

**Tool handlers** (closures over `(grid, player)`):

`look_around(args: dict) -> str`:
- No required args.
- Returns multi-line string. Each of the four neighbors (`north` = `y-1`, `south` = `y+1`, `east` = `x+1`, `west` = `x-1`) is reported as one of `open`, `wall`, `out_of_bounds`, or `goal`. Current cell line: `"current: (x, y)"` followed by `"goal: (gx, gy)"`.

`move(args: dict) -> str`:
- Required arg: `args["direction"]` ∈ `{"north", "south", "east", "west"}`.
- Behavior: compute target cell. If out of bounds → `"blocked: out of bounds"` (no mutation). If wall → `"blocked: wall at (tx, ty)"` (no mutation). Else mutate `player.position` to target. If new position is the goal → `"moved to (x, y) — GOAL REACHED"`; else `"moved to (x, y)"`.
- Invalid direction → returns `"error: unknown direction <value>"` (no mutation, no exception — the LLM gets feedback as a tool result).

**`make_grid_tools(grid: Grid, player: Player) -> list[AppTool]`** — returns a list of two `AppTool` instances with Anthropic-format JSON schemas. The Agent's built-in `finish(summary)` tool ends the run; tool handlers do not call finish themselves.

Tool schemas:
```python
look_around_schema = {
    "name": "look_around",
    "description": "Describe the current cell and its four neighbors.",
    "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
}
move_schema = {
    "name": "move",
    "description": "Move one cell in the given cardinal direction.",
    "input_schema": {
        "type": "object",
        "properties": {
            "direction": {
                "type": "string",
                "enum": ["north", "south", "east", "west"],
                "description": "Cardinal direction to move.",
            }
        },
        "required": ["direction"],
        "additionalProperties": False,
    },
}
```

### `demos/grid/compare.py`

Single `main()` entry point invoked by `python -m demos.grid.compare`. No CLI flags in MVP; uses the canonical fixture. Steps:

1. `load_dotenv()`; assert `ANTHROPIC_API_KEY` is set; raise `SystemExit` with helpful message if not.
2. Create `demos/.workspace/` with subdirs.
3. Build shared singletons: `AnthropicLLMClient`, `Brain(workspace/"brain")`, `StateStore(workspace/"states")`, `TrajectoryLogger(workspace/"trajectories.duckdb")`.
4. Build `default_grid()` and the hand-crafted initial `MindState`.
5. Compute `base_run_id = f"grid-{int(time.time())}"`.
6. Mindframe side (fresh `Player`, fresh tools): wrap `llm` with two `LoggingLLMClient`s (agent, cortex), build `Agent`, `Cortex`, `Harness`, run; capture `mf_result` and `mf_player.position`.
7. Baseline side (fresh `Player`, fresh tools): wrap `llm` with one `LoggingLLMClient` (agent), build `BaselineHarness`, run; capture `bl_result` and `bl_player.position`.
8. Inside `with logger.read_only():`, call `compare_runs(logger, mf_run_id, bl_run_id)`.
9. `logger.close()` in a `finally` covering 6-8.
10. Call `render_summary(grid, mf_result, mf_final_pos, bl_result, bl_final_pos, comparison)` to print results.

`render_summary` prints, per side:
- Side header (`MINDFRAME` / `BASELINE`).
- Turns taken (from `result.turns` if present; else `len(history)`).
- `finish_summary` text (or `<did not finish>`).
- Final grid render with the side's player marker.
- Token totals from the comparison summaries.
- Mean latency, cache-hit ratio.

Then prints the `comparison["deltas"]` block as labeled key/value pairs (positive = baseline used more).

### Initial `MindState` (hand-crafted)

```python
MindState(
    goal=(
        "Reach the goal cell on a 5x5 grid using look_around() and "
        "move(direction). Walls block some moves. Use your mindstate to "
        "remember which cells you've visited and which moves were blocked."
    ),
    mindstate=(
        "Starting at (0,4). Goal at (4,0). No cells explored yet. "
        "Plan: use look_around() to discover walls, build a mental map "
        "in this mindstate as you go, and avoid revisiting dead ends."
    ),
)
```

A small builder `make_initial_state(grid: Grid) -> MindState` lives in `compare.py` (or `grid.py` — implementer's choice based on what's cleaner).

### `demos/README.md`

Short, scannable. Sections:
- **What this is** — one-paragraph blurb.
- **Setup** — `cp .env.example .env` (note: there's no `.env.example` yet; just say "set `ANTHROPIC_API_KEY` in `.env` at the repo root").
- **Run** — `uv run python -m demos.grid.compare`.
- **Output** — what the user will see (turns, finish summary, grid, token totals, deltas).
- **Cost** — rough order-of-magnitude estimate ("typical runs use ~10-30k tokens; under $0.10 with Sonnet 4.6 prompt caching").

## Test plan — `tests/test_grid_demo.py`

All deterministic; no LLM calls. ~7 small tests exercising the grid and tool handlers:

1. **`test_default_grid_shape`** — `default_grid()` returns a `Grid` with `width=5`, `height=5`, `start=(0,4)`, `goal=(4,0)`, and the documented wall set.
2. **`test_player_starts_and_resets`** — `Player(position=grid.start).position == grid.start`; after manual mutation, `reset(grid.start)` returns to start.
3. **`test_move_north_from_start_succeeds`** — at `(0, 4)`, `move({"direction": "north"})` updates `player.position` to `(0, 3)` and returns a string containing `"moved to (0, 3)"`.
4. **`test_move_into_wall_blocked`** — at `(0, 1)`, attempting `move({"direction": "east"})` (target `(1, 1)` is a wall) leaves `player.position` unchanged and returns a string starting with `"blocked"` and containing the wall coordinates.
5. **`test_move_out_of_bounds_blocked`** — at `(0, 4)`, `move({"direction": "south"})` (target `(0, 5)` is out of bounds) leaves position unchanged; result string starts with `"blocked"` and mentions out-of-bounds.
6. **`test_look_around_describes_neighbors`** — at `(0, 4)`, `look_around({})` returns a string mentioning each of `north`, `south`, `east`, `west` exactly once. `south` and `west` are reported as `out_of_bounds`. Current position `(0, 4)` and goal `(4, 0)` are surfaced.
7. **`test_reaching_goal_yields_marker`** — manually set `player.position = (3, 0)`; `move({"direction": "east"})` lands on `(4, 0)`; result string contains `"GOAL REACHED"`.

## Domain-genericity

Nothing in `demos/` references domain-specific terminology. "Grid", "wall", "cell", "player", "goal" are all generic. No `pareto`, `nsga`, `smote`, `imbalanced`, or `minority class`.

## Integration with prior days

**Modified:**
- `.gitignore` — add `*.duckdb` and `demos/.workspace/`.

**New:**
- `demos/__init__.py`, `demos/README.md`.
- `demos/grid/__init__.py`, `demos/grid/grid.py`, `demos/grid/compare.py`.
- `tests/test_grid_demo.py`.

**Unchanged:**
- All `src/mindframe/*` files. Library is frozen for Day 9.
- `pyproject.toml`. No new deps.

## Verification

End-to-end (manual, gated on `ANTHROPIC_API_KEY`):
- `uv run python -m demos.grid.compare` runs against the real Anthropic API; prints a side-by-side summary; exits 0. Eyeball check that mindframe typically reaches the goal in fewer turns OR with a higher cache-hit ratio than baseline. Not asserted — this is a smoke run.

Test suite:
- `uv run pytest -q` — 122 prior + 7 new = 129 collected (128 pass + 1 skip).
- `uv run ruff check src tests demos` — clean.
- `uv run mypy --strict src tests demos` — clean across 27+ source files.

Hygiene:
- `rg -i 'pareto|nsga|smote|imbalanced|minority class' src tests demos` — zero matches.
- `MindState{goal, mindstate}` schema — unchanged.
- Single `Day 9: grid demo MVP` commit on top of `944c6d8`.

## Out of scope (explicitly deferred)

- **Initializer demo.** Day-10 candidate; needs interactive input or a deterministic stub responder, both contrived for a smoke test.
- **`run_comparison` direct use.** Blocked by shared mutable tool state. Library extension (`app_tools_factory` kwarg) is its own day.
- **Multi-trial averaging.** One run per side for the smoke test.
- **Async / parallel execution.** Sequential.
- **Alternative grid layouts / randomized fixtures.** Single canonical 5×5 grid.
- **CLI flags** (`--seed`, `--max-turns`, `--grid <name>`). MVP has none; all values are hard-coded constants in `compare.py`.
- **Programmatic assertions on the demo run** (e.g., "mindframe must finish in fewer turns than baseline"). Real LLMs are non-deterministic; smoke runs just need to exit 0.
- **Cost / budget gating.** Demo runs as written and will spend ~$0.05-0.15 in tokens. Documented in README.
