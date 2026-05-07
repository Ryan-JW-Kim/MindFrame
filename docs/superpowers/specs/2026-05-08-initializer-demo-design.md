# Initializer demo — mindframe Day 11

**Status:** design-locked 2026-05-08 (Day 11 of 14)
**Scope:** ship `demos/grid/interactive.py` — a CLI script that runs `Initializer` interactively against the real Anthropic API to align on a `MindState{goal, mindstate}` for the Day-9 grid task, then drops into `Harness` (mindframe-only, no baseline) to drive the agent on that mindstate. After Day 11 every public agent class has an end-to-end demo.

## Context
The Day-9 demo skipped `Initializer` because it's human-in-the-loop and didn't fit a one-shot scriptable comparison run. Day 11 closes that gap: a separate, intentionally interactive demo that invokes Initializer with `user_input=input`, alternating between Initializer's clarifying questions and the operator's typed replies until `submit_mindstate` fires, then continues into `Harness.run`. The demo proves the alignment loop works end-to-end against a real LLM.

## Architectural decisions

1. **New script: `demos/grid/interactive.py`.** Sits alongside `demos/grid/compare.py`; same workspace and shared logger conventions.
2. **Real Anthropic LLM only.** Loads `ANTHROPIC_API_KEY` via `python-dotenv`.
3. **Initializer uses `user_input=input` for real CLI interactivity.** The script prints assistant turns prefixed `[initializer]>`; reads operator replies prefixed `you> `. No multi-line input support in MVP — operator types one line per reply.
4. **Domain addendum tells Initializer about the grid.** Initializer doesn't see the grid tools (those are `Agent`'s tools, not Initializer's), so the addendum describes the environment (5×5 grid, walls, `look_around`/`move`, start/goal coords) so Initializer's clarifying questions make sense for the task.
5. **After `submit_mindstate`, the script asks the operator whether to proceed.** Default Yes. If yes, run `Harness` with the agreed MindState and the grid tools. If no, exit 0 after printing the agreed MindState.
6. **Single shared `TrajectoryLogger`** writes both Initializer rows and Harness rows under `run_id`s `f"{base}-init"` / `f"{base}-mindframe"`. Operator can run `compare_runs` later if curious.
7. **Brain is shared** between Initializer (full read/write) and Harness (Cortex writes, Agent reads). Initializer's writes persist into the demo workspace's brain dir, so subsequent runs benefit from prior alignment context.
8. **No new tests.** Interactive scripts are hard to unit-test cleanly; `Initializer` itself is already covered by `tests/test_initializer.py` from Day 2. The grid env is covered by `tests/test_grid_demo.py` from Day 9.

## Module layout

### `demos/grid/interactive.py`

```python
"""Interactive Initializer + Harness demo for the grid task.

Runs Initializer with user_input=input to align on a MindState, then
optionally runs Harness on the agreed MindState. Real Anthropic API.

Run via: ``uv run python -m demos.grid.interactive``.
"""
```

**`main()` algorithm:**
1. `load_dotenv()`; assert `ANTHROPIC_API_KEY`; build workspace dirs.
2. Build `AnthropicLLMClient`, `Brain(workspace/"brain")`, `StateStore(workspace/"states")`, `TrajectoryLogger(workspace/"trajectories.duckdb")`.
3. Build `default_grid()` for context.
4. Build `init_run_id = f"interactive-{int(time.time())}-init"`.
5. Wrap `llm` once with `LoggingLLMClient(... agent_role="agent" ...)` for Initializer.
6. Build `Initializer(llm=init_llm, brain=brain, user_input=_prompt_user, domain_addendum=GRID_ADDENDUM, max_turns=20)` where `_prompt_user(assistant_text) -> str`:
   ```python
   def _prompt_user(assistant_text: str) -> str:
       print()
       print(f"[initializer]> {assistant_text}")
       print()
       return input("you> ")
   ```
7. `mindstate = initializer.run(opening_message=OPENING_MESSAGE)`.
8. Print the agreed `MindState` (boxed pretty-print).
9. Ask operator: `"Run Harness on this mindstate? [Y/n] "`. Default Yes.
10. If Yes:
    - `mf_run_id = f"interactive-{int(time.time())}-mindframe"`.
    - Build fresh `Player` + grid tools.
    - Wrap `llm` two more times (`agent_role="agent"`, `agent_role="cortex"` under the new run_id).
    - Build `Agent`, `Cortex`, `Harness(max_turns=20)`; run.
    - Print the `HarnessResult`: step_count, finish_summary, final position, final grid render.
11. `finally`: `logger.close()`.

**`OPENING_MESSAGE`** (concrete):
```
I want to set up an agent to navigate a 5x5 grid from start to goal.
Help me agree on a clear goal statement and an initial mindstate the
agent will use as its working memory.
```

**`GRID_ADDENDUM`** (concrete; passed as Initializer's `domain_addendum`):
```
Domain: a 5x5 grid environment. The agent has two tools at run time:
look_around() returns the current cell, the goal cell, and a
description of each of the four cardinal neighbors (open, wall,
out_of_bounds, or goal); move(direction) moves one cell with
direction in {north, south, east, west}, returning a result string.

The grid for this run has start=(0, 4) and goal=(4, 0). Walls block
some moves. Coordinates use (x, y) with x increasing east, y
increasing south, origin (0, 0) at the top-left.

The mindstate you submit will be the agent's only persistent memory
between turns. It should hint at: the goal coordinates, what to track
during exploration (visited cells, blocked moves), and any heuristic
the agent should follow (e.g., prefer cells closer to the goal).

Keep the goal short and concrete. Keep the mindstate compact - it
will be regenerated each turn from a fresh template.
```

**Pretty-print helper:**
```python
def _print_mindstate(state: MindState) -> None:
    print()
    print("=" * 72)
    print("AGREED MINDSTATE")
    print("=" * 72)
    print(f"goal:")
    for line in state.goal.splitlines():
        print(f"  {line}")
    print()
    print(f"mindstate:")
    for line in state.mindstate.splitlines():
        print(f"  {line}")
    print("=" * 72)
```

**Final result print:**
```python
def _print_run(grid: Grid, result: HarnessResult, final_pos: tuple[int, int]) -> None:
    print()
    print("=" * 72)
    print("HARNESS RESULT")
    print("=" * 72)
    print(f"  step_count:     {result.step_count}")
    print(f"  finish_summary: {result.finish_summary or '<did not finish>'}")
    print(f"  final position: {final_pos} (goal: {grid.goal})")
    print()
    print("  " + grid.render(Player(position=final_pos)).replace("\n", "\n  "))
```

### `demos/README.md` updates

Add a new `### `grid/interactive` — Initializer-then-Harness on the grid task` section. Mirror the structure of the existing `grid/compare` section (Setup, Run, Output, Cost, Notes). Note that this demo is interactive: the operator types replies. Cost note: typically uses ~5-15 conversation turns plus a Harness run, so ~10-30k tokens.

## Files

**New:**
- `demos/grid/interactive.py` — single-file CLI demo.

**Modified:**
- `demos/README.md` — add interactive section.

**Unchanged:**
- All `src/mindframe/*` files. Library is frozen for Day 11.
- All existing demo and test files.

## Domain-genericity

Grid / cell / wall / start / goal / north / south / east / west are all generic. No prohibited terms.

## Verification

End-to-end (gated on `ANTHROPIC_API_KEY` AND on operator interaction):
- `uv run python -m demos.grid.interactive`. Operator answers a few clarifying questions; Initializer eventually calls `submit_mindstate`; operator presses Enter (or types `y`) to proceed; Harness runs and prints the result.

Test suite:
- `uv run pytest -q` — 133 passed + 1 skipped (no test changes).
- `uv run ruff check src tests demos` — clean.
- `uv run mypy --strict src tests demos` — clean.

Hygiene:
- Domain-leak grep — zero.
- Single `Day 11: interactive Initializer demo` commit on top of `841bef4`.

## Out of scope

- Multi-line input (operator types one line per reply).
- Re-runs / "let's try a different goal" loops (operator can `Ctrl+C` and re-run).
- Persisting the agreed MindState to disk for re-use (caller can copy-paste).
- `compare_runs` integration. Initializer is on the path to mindframe only; comparison with a baseline of "what would have happened without alignment" is meaningless. The `init` rows are still in the trajectory file if the operator wants to inspect them.
- Any library changes.
