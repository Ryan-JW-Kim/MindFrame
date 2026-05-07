# Implementation plan — Day 9 grid demo MVP

**Spec:** `docs/superpowers/specs/2026-05-06-grid-demo-mvp-design.md`
**Goal:** ship `demos/grid/` MVP + 7 tests in a single `Day 9: grid demo MVP` commit on top of `944c6d8`.

## Standing constraints (re-stated)
- Domain-generic terminology only (no `pareto` / `nsga` / `smote` / `imbalanced` / `minority class`).
- `MindState{goal, mindstate}` schema v1 stays frozen.
- No new runtime dependencies beyond locked set.
- uv-only env management.
- mypy --strict + ruff clean required.
- Single commit.

## Tasks

### Task 1: scaffold + grid environment

**Create `demos/__init__.py`:**
```python
"""Mindframe demos."""
```

**Create `demos/grid/__init__.py`:**
```python
"""Grid-navigation demo for mindframe."""
from demos.grid.grid import Grid, Player, default_grid, make_grid_tools

__all__ = ["Grid", "Player", "default_grid", "make_grid_tools"]
```

**Create `demos/grid/grid.py`:**

```python
"""5x5 grid environment + ``look_around`` / ``move`` tools for the demo.

``Grid`` is immutable level data. ``Player`` is a mutable position
holder. ``make_grid_tools(grid, player)`` returns the two ``AppTool``
instances the Agent uses; both close over the supplied grid + player.

Coordinate convention: ``(x, y)`` with ``x`` increasing east (right),
``y`` increasing south (down). Origin ``(0, 0)`` is the top-left.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from mindframe import AppTool

_DIRECTIONS: dict[str, tuple[int, int]] = {
    "north": (0, -1),
    "south": (0, 1),
    "east": (1, 0),
    "west": (-1, 0),
}


@dataclass(frozen=True)
class Grid:
    """Immutable grid level: dimensions, walls, start, goal."""

    width: int
    height: int
    walls: frozenset[tuple[int, int]]
    start: tuple[int, int]
    goal: tuple[int, int]

    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    def is_wall(self, x: int, y: int) -> bool:
        return (x, y) in self.walls

    def is_goal(self, x: int, y: int) -> bool:
        return (x, y) == self.goal

    def render(
        self,
        player: Player,
        visited: set[tuple[int, int]] | None = None,
    ) -> str:
        """Multi-line ASCII render. ``@`` = player, ``S`` = start, ``G`` = goal,
        ``#`` = wall, ``*`` = visited (not start/goal/current), ``.`` = open."""
        visited = visited or set()
        rows: list[str] = []
        for y in range(self.height):
            cells: list[str] = []
            for x in range(self.width):
                if (x, y) == player.position:
                    cells.append("@")
                elif (x, y) == self.goal:
                    cells.append("G")
                elif (x, y) == self.start:
                    cells.append("S")
                elif (x, y) in self.walls:
                    cells.append("#")
                elif (x, y) in visited:
                    cells.append("*")
                else:
                    cells.append(".")
            rows.append(" ".join(cells))
        return "\n".join(rows)


@dataclass
class Player:
    """Mutable player position."""

    position: tuple[int, int]

    def reset(self, start: tuple[int, int]) -> None:
        self.position = start


def default_grid() -> Grid:
    """Canonical 5x5 fixture used by the demo + tests.

    Layout (S=start, G=goal, #=wall, .=open)::

        . . . # G
        . # . # .
        . # . . .
        . # # # .
        S . . . .
    """
    walls = frozenset(
        {
            (3, 0),
            (1, 1), (3, 1),
            (1, 2),
            (1, 3), (2, 3), (3, 3),
        }
    )
    return Grid(
        width=5,
        height=5,
        walls=walls,
        start=(0, 4),
        goal=(4, 0),
    )


def _describe_cell(grid: Grid, x: int, y: int) -> str:
    if not grid.in_bounds(x, y):
        return "out_of_bounds"
    if grid.is_wall(x, y):
        return "wall"
    if grid.is_goal(x, y):
        return "goal"
    return "open"


def _look_around_handler(grid: Grid, player: Player) -> Any:
    def handler(args: dict[str, Any]) -> str:
        del args  # no input
        x, y = player.position
        lines = [
            f"current: ({x}, {y})",
            f"goal: ({grid.goal[0]}, {grid.goal[1]})",
        ]
        for direction, (dx, dy) in _DIRECTIONS.items():
            lines.append(f"{direction}: {_describe_cell(grid, x + dx, y + dy)}")
        return "\n".join(lines)

    return handler


def _move_handler(grid: Grid, player: Player) -> Any:
    def handler(args: dict[str, Any]) -> str:
        direction = args.get("direction")
        if direction not in _DIRECTIONS:
            return f"error: unknown direction {direction!r}"
        dx, dy = _DIRECTIONS[direction]
        x, y = player.position
        tx, ty = x + dx, y + dy
        if not grid.in_bounds(tx, ty):
            return "blocked: out of bounds"
        if grid.is_wall(tx, ty):
            return f"blocked: wall at ({tx}, {ty})"
        player.position = (tx, ty)
        if grid.is_goal(tx, ty):
            return f"moved to ({tx}, {ty}) — GOAL REACHED"
        return f"moved to ({tx}, {ty})"

    return handler


_LOOK_AROUND_SCHEMA: dict[str, Any] = {
    "name": "look_around",
    "description": "Describe the current cell and its four cardinal neighbors.",
    "input_schema": {
        "type": "object",
        "properties": {},
        "additionalProperties": False,
    },
}

_MOVE_SCHEMA: dict[str, Any] = {
    "name": "move",
    "description": "Move one cell in the given cardinal direction.",
    "input_schema": {
        "type": "object",
        "properties": {
            "direction": {
                "type": "string",
                "enum": ["north", "south", "east", "west"],
                "description": "Cardinal direction to move.",
            },
        },
        "required": ["direction"],
        "additionalProperties": False,
    },
}


def make_grid_tools(grid: Grid, player: Player) -> list[AppTool]:
    """Wrap ``look_around`` and ``move`` as ``AppTool`` instances."""
    return [
        AppTool(schema=_LOOK_AROUND_SCHEMA, handler=_look_around_handler(grid, player)),
        AppTool(schema=_MOVE_SCHEMA, handler=_move_handler(grid, player)),
    ]
```

**Create `tests/test_grid_demo.py`:**

```python
"""Unit tests for the Day-9 grid demo environment + tool handlers."""

from __future__ import annotations

import pytest

from demos.grid import Grid, Player, default_grid, make_grid_tools


def _handler(player: Player, grid: Grid, name: str) -> object:
    """Helper: pull the handler callable for a named tool."""
    tools = make_grid_tools(grid, player)
    matches = [t.handler for t in tools if t.schema["name"] == name]
    assert matches, f"tool {name!r} not found"
    return matches[0]


def test_default_grid_shape() -> None:
    grid = default_grid()
    assert grid.width == 5
    assert grid.height == 5
    assert grid.start == (0, 4)
    assert grid.goal == (4, 0)
    assert (3, 0) in grid.walls
    assert (1, 1) in grid.walls
    assert (3, 3) in grid.walls
    assert (0, 0) not in grid.walls


def test_player_starts_and_resets() -> None:
    grid = default_grid()
    player = Player(position=grid.start)
    assert player.position == grid.start
    player.position = (2, 2)
    player.reset(grid.start)
    assert player.position == grid.start


def test_move_north_from_start_succeeds() -> None:
    grid = default_grid()
    player = Player(position=grid.start)
    move = _handler(player, grid, "move")
    result = move({"direction": "north"})  # type: ignore[operator]
    assert player.position == (0, 3)
    assert "moved to (0, 3)" in result


def test_move_into_wall_blocked() -> None:
    grid = default_grid()
    player = Player(position=(0, 1))
    move = _handler(player, grid, "move")
    result = move({"direction": "east"})  # type: ignore[operator]
    assert player.position == (0, 1)
    assert result.startswith("blocked")
    assert "(1, 1)" in result


def test_move_out_of_bounds_blocked() -> None:
    grid = default_grid()
    player = Player(position=grid.start)
    move = _handler(player, grid, "move")
    result = move({"direction": "south"})  # type: ignore[operator]
    assert player.position == grid.start
    assert result.startswith("blocked")
    assert "out of bounds" in result


def test_look_around_describes_neighbors() -> None:
    grid = default_grid()
    player = Player(position=grid.start)
    look = _handler(player, grid, "look_around")
    result = look({})  # type: ignore[operator]
    for direction in ("north", "south", "east", "west"):
        assert result.count(f"{direction}:") == 1, f"{direction} not described once"
    assert "south: out_of_bounds" in result
    assert "west: out_of_bounds" in result
    assert "current: (0, 4)" in result
    assert "goal: (4, 0)" in result


def test_reaching_goal_yields_marker() -> None:
    grid = default_grid()
    player = Player(position=(3, 0))
    move = _handler(player, grid, "move")
    result = move({"direction": "east"})  # type: ignore[operator]
    assert player.position == (4, 0)
    assert "GOAL REACHED" in result


def test_move_unknown_direction_returns_error() -> None:
    grid = default_grid()
    player = Player(position=grid.start)
    move = _handler(player, grid, "move")
    result = move({"direction": "diagonal"})  # type: ignore[operator]
    assert player.position == grid.start
    assert result.startswith("error")
```

**Update `.gitignore`:** append two lines:
```
*.duckdb
demos/.workspace/
```

**Verify Task 1:**
- `uv run pytest tests/test_grid_demo.py -q` — 8 passed.
- `uv run ruff check src tests demos` — clean.
- `uv run mypy --strict src tests demos` — clean.

### Task 2: demo entry point (`compare.py`)

**Create `demos/grid/compare.py`:**

```python
"""End-to-end mindframe vs. baseline demo on the Day-9 grid task.

Loads ``ANTHROPIC_API_KEY`` from ``.env``, builds shared LLM/Brain/
StateStore/TrajectoryLogger, runs Agent + Cortex via ``Harness``
(mindframe side) then ``BaselineHarness`` (baseline side) on a fresh
``Player`` each time, and prints a head-to-head summary computed via
``compare_runs``.

Run via: ``uv run python -m demos.grid.compare``.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from demos.grid import Grid, Player, default_grid, make_grid_tools
from mindframe import (
    Agent,
    AnthropicLLMClient,
    BaselineHarness,
    Brain,
    Cortex,
    Harness,
    LoggingLLMClient,
    MindState,
    StateStore,
    TrajectoryLogger,
    compare_runs,
)


WORKSPACE = Path("demos/.workspace")
MAX_TURNS = 20


def make_initial_state(grid: Grid) -> MindState:
    return MindState(
        goal=(
            f"Reach the goal cell at {grid.goal} on a {grid.width}x{grid.height} "
            "grid using look_around() and move(direction). Walls block some moves. "
            "Use your mindstate to remember which cells you've visited and which "
            "moves were blocked."
        ),
        mindstate=(
            f"Starting at {grid.start}. Goal at {grid.goal}. No cells explored yet. "
            "Plan: use look_around() to discover walls, build a mental map in this "
            "mindstate as you go, and avoid revisiting dead ends."
        ),
    )


def _run_mindframe(
    *,
    llm: AnthropicLLMClient,
    brain: Brain,
    store: StateStore,
    logger: TrajectoryLogger,
    grid: Grid,
    initial_state: MindState,
    run_id: str,
) -> tuple[Any, tuple[int, int]]:
    player = Player(position=grid.start)
    tools = make_grid_tools(grid, player)
    agent_llm = LoggingLLMClient(inner=llm, sink=logger, run_id=run_id, agent_role="agent")
    cortex_llm = LoggingLLMClient(inner=llm, sink=logger, run_id=run_id, agent_role="cortex")
    agent = Agent(llm=agent_llm, brain=brain, app_tools=tools)
    cortex = Cortex(llm=cortex_llm, brain=brain)

    def on_turn() -> None:
        agent_llm.bump_turn()
        cortex_llm.bump_turn()

    harness = Harness(
        agent=agent, cortex=cortex, store=store, run_id=run_id,
        max_turns=MAX_TURNS, on_turn_complete=on_turn,
    )
    result = harness.run(initial_state)
    return result, player.position


def _run_baseline(
    *,
    llm: AnthropicLLMClient,
    brain: Brain,
    logger: TrajectoryLogger,
    grid: Grid,
    initial_state: MindState,
    run_id: str,
) -> tuple[Any, tuple[int, int]]:
    player = Player(position=grid.start)
    tools = make_grid_tools(grid, player)
    agent_llm = LoggingLLMClient(inner=llm, sink=logger, run_id=run_id, agent_role="agent")
    baseline = BaselineHarness(
        llm=agent_llm, brain=brain, app_tools=tools,
        max_turns=MAX_TURNS, on_turn_complete=agent_llm.bump_turn,
    )
    result = baseline.run(initial_state)
    return result, player.position


def render_summary(
    grid: Grid,
    mf_result: Any,
    mf_final_pos: tuple[int, int],
    bl_result: Any,
    bl_final_pos: tuple[int, int],
    comparison: dict[str, Any],
) -> None:
    print("=" * 72)
    print("MINDFRAME (state-regeneration)")
    print("=" * 72)
    _render_side(grid, mf_result, mf_final_pos, comparison["a"])
    print()
    print("=" * 72)
    print("BASELINE (conversation-history ReAct)")
    print("=" * 72)
    _render_side(grid, bl_result, bl_final_pos, comparison["b"])
    print()
    print("=" * 72)
    print("DELTAS  (positive = baseline used more)")
    print("=" * 72)
    for key, value in comparison["deltas"].items():
        print(f"  {key:38s} {value}")


def _render_side(
    grid: Grid,
    result: Any,
    final_pos: tuple[int, int],
    summary: dict[str, Any],
) -> None:
    finish = getattr(result, "finish_summary", None) or "<did not finish>"
    step_count = getattr(result, "step_count", "?")
    print(f"  steps: {step_count}")
    print(f"  finish: {finish}")
    print(f"  final position: {final_pos} (goal: {grid.goal})")
    print()
    final_player = Player(position=final_pos)
    print("  " + grid.render(final_player).replace("\n", "\n  "))
    print()
    print(f"  total_calls:                    {summary['total_calls']}")
    print(f"  total_input_tokens:             {summary['total_input_tokens']}")
    print(f"  total_output_tokens:            {summary['total_output_tokens']}")
    print(f"  total_cache_creation_tokens:    {summary['total_cache_creation_input_tokens']}")
    print(f"  total_cache_read_tokens:        {summary['total_cache_read_input_tokens']}")
    print(f"  cache_hit_ratio:                {summary['cache_hit_ratio']}")
    print(f"  mean_latency_ms:                {summary['mean_latency_ms']}")


def main() -> None:
    load_dotenv()
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise SystemExit(
            "ANTHROPIC_API_KEY is not set. Add it to a .env file at the repo root."
        )

    WORKSPACE.mkdir(parents=True, exist_ok=True)
    (WORKSPACE / "brain").mkdir(exist_ok=True)
    (WORKSPACE / "states").mkdir(exist_ok=True)

    llm = AnthropicLLMClient(api_key=api_key)
    brain = Brain(WORKSPACE / "brain")
    store = StateStore(WORKSPACE / "states")
    logger = TrajectoryLogger(WORKSPACE / "trajectories.duckdb")

    grid = default_grid()
    initial_state = make_initial_state(grid)
    base_run_id = f"grid-{int(time.time())}"
    mf_run_id = f"{base_run_id}-mindframe"
    bl_run_id = f"{base_run_id}-baseline"

    try:
        print(f"Running mindframe side ({mf_run_id})...")
        mf_result, mf_final_pos = _run_mindframe(
            llm=llm, brain=brain, store=store, logger=logger,
            grid=grid, initial_state=initial_state, run_id=mf_run_id,
        )
        print(f"Running baseline side ({bl_run_id})...")
        bl_result, bl_final_pos = _run_baseline(
            llm=llm, brain=brain, logger=logger,
            grid=grid, initial_state=initial_state, run_id=bl_run_id,
        )
        with logger.read_only():
            comparison = compare_runs(logger, mf_run_id, bl_run_id)
    finally:
        logger.close()

    render_summary(grid, mf_result, mf_final_pos, bl_result, bl_final_pos, comparison)


if __name__ == "__main__":
    main()
```

**Verify Task 2:**
- `uv run ruff check src tests demos` — clean.
- `uv run mypy --strict src tests demos` — clean.
- The demo is NOT executed in this task — that's gated on `ANTHROPIC_API_KEY` and is out of the implementer's scope.

### Task 3: README + final verification

**Create `demos/README.md`:**

```markdown
# mindframe demos

Self-contained, runnable examples that exercise the mindframe library
end-to-end against the real Anthropic API.

## `grid/` — 5×5 grid navigation (head-to-head)

A small navigation task with `look_around()` and `move(direction)`
tools. The script runs the mindframe agent (Agent + Cortex via
`Harness`) and the baseline agent (`BaselineHarness`) back-to-back on
the same initial `MindState`, both writing to a shared
`TrajectoryLogger`, and prints a side-by-side summary of turns, finish
text, final grid, token totals, and the head-to-head deltas.

### Setup

1. Create a `.env` file at the repo root with:
   ```
   ANTHROPIC_API_KEY=sk-ant-...
   ```

### Run

```
uv run python -m demos.grid.compare
```

### Output

The script prints, for each side:
- Turns taken and the agent's `finish` summary.
- Final grid (player marker `@`, walls `#`, start `S`, goal `G`).
- Token totals, cache hit ratio, mean latency.

Then a `DELTAS` block (`baseline - mindframe`) for each metric.

### Cost

Typical runs use ~10-30k tokens. With prompt caching on Sonnet 4.6
that's well under $0.10 per run.

### Notes

- All artifacts live in `demos/.workspace/` (gitignored): the brain
  directory, state-store snapshots, and the trajectory duckdb file.
- The demo intentionally skips Initializer (which is human-in-the-loop)
  and inlines its own two-side orchestration rather than calling
  `mindframe.run_comparison`, because the grid agent's position is
  mutable state held by the tool handlers and `run_comparison` shares
  one tool list across both sides.
```

**Final verification:**

```
uv run pytest -q
uv run ruff check src tests demos
uv run mypy --strict src tests demos
rg -i "pareto|nsga|smote|imbalanced|minority class" src tests demos
git diff --stat
git status --short
```

Expected:
- pytest: `129 passed, 1 skipped` (or `128 passed, 1 skipped` plus one ID-shifting skip if test enumeration changed; actual count is whatever pytest reports — the implementer should record it).
- ruff: `All checks passed!`
- mypy: `Success: no issues found in 27 source files` (or whatever count; should be ≥26).
- domain-leak grep: zero matches.
- diff includes only the files in this plan's "New" + "Modified" lists.

**Commit:**

```
git add -A
git commit -m "$(cat <<'EOF'
Day 9: grid demo MVP

Add a self-contained demos/grid/ MVP that exercises mindframe
end-to-end against the real Anthropic API. Builds a 5x5 grid with
walls, look_around() / move(direction) tools, and a hand-crafted
initial MindState; runs the mindframe Agent + Cortex via Harness and
the baseline BaselineHarness back-to-back on the same task with both
sides writing to a shared TrajectoryLogger; prints a head-to-head
summary computed via compare_runs.

Demo skips Initializer (human-in-the-loop) and inlines its own
orchestration rather than calling run_comparison: the grid tools hold
mutable Player state, and run_comparison shares one app_tools list
across both sides. Library finding noted as a follow-up
(app_tools_factory kwarg).

7 new unit tests for the grid environment + tool handlers
(deterministic, no LLM). Total: 129 collected (128 pass + 1 skip).
ruff clean, mypy --strict clean, domain-leak grep clean.

.gitignore additions: *.duckdb, demos/.workspace/.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

## Critical files (paths)

**New:**
- `demos/__init__.py`
- `demos/README.md`
- `demos/grid/__init__.py`
- `demos/grid/grid.py`
- `demos/grid/compare.py`
- `tests/test_grid_demo.py`

**Modified:**
- `.gitignore`

**Unchanged (verify untouched at end):**
- `src/mindframe/*` (everything)
- `pyproject.toml`
- `tests/test_*.py` (all existing)

## Verification (final)

End-to-end (gated on API key — implementer SHOULD NOT run this; user runs it after commit):
- `uv run python -m demos.grid.compare` exits 0 and prints the summary.

Test suite + hygiene (implementer MUST run):
- `uv run pytest -q` — all green.
- `uv run ruff check src tests demos` — clean.
- `uv run mypy --strict src tests demos` — clean.
- Domain-leak grep — zero.
- Single commit `Day 9: grid demo MVP` on top of `944c6d8`.
