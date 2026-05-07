# Implementation plan — Day 11 interactive Initializer demo

**Spec:** `docs/superpowers/specs/2026-05-08-initializer-demo-design.md`
**Goal:** ship `demos/grid/interactive.py` + updated `demos/README.md` in a single `Day 11: interactive Initializer demo` commit on top of `841bef4`.

## Standing constraints
Domain-generic. Frozen schema. No new deps. uv-only. mypy --strict + ruff clean. Single commit. No library changes.

## Tasks

### Task 1: write `demos/grid/interactive.py`

```python
"""Interactive Initializer + Harness demo for the grid task.

Runs Initializer with ``user_input=input`` to align on a MindState
against the real Anthropic API, prints the agreed ``MindState{goal,
mindstate}``, then (optionally, on operator confirmation) drops into
Harness to drive the agent on that mindstate over the Day-9 grid task.

Run via: ``uv run python -m demos.grid.interactive``.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from dotenv import load_dotenv

from demos.grid import Grid, Player, default_grid, make_grid_tools
from mindframe import (
    Agent,
    AnthropicLLMClient,
    Brain,
    Cortex,
    Harness,
    HarnessResult,
    Initializer,
    LoggingLLMClient,
    MindState,
    StateStore,
    TrajectoryLogger,
)


WORKSPACE = Path("demos/.workspace")
INIT_MAX_TURNS = 20
HARNESS_MAX_TURNS = 20


OPENING_MESSAGE = (
    "I want to set up an agent to navigate a 5x5 grid from start to goal. "
    "Help me agree on a clear goal statement and an initial mindstate the "
    "agent will use as its working memory."
)


GRID_ADDENDUM = """\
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
"""


def _prompt_user(assistant_text: str) -> str:
    print()
    print(f"[initializer]> {assistant_text}")
    print()
    return input("you> ")


def _print_mindstate(state: MindState) -> None:
    print()
    print("=" * 72)
    print("AGREED MINDSTATE")
    print("=" * 72)
    print("goal:")
    for line in state.goal.splitlines():
        print(f"  {line}")
    print()
    print("mindstate:")
    for line in state.mindstate.splitlines():
        print(f"  {line}")
    print("=" * 72)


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


def _confirm_continue() -> bool:
    print()
    answer = input("Run Harness on this mindstate? [Y/n] ").strip().lower()
    return answer in ("", "y", "yes")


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
    base = f"interactive-{int(time.time())}"
    init_run_id = f"{base}-init"

    try:
        init_llm = LoggingLLMClient(
            inner=llm, sink=logger, run_id=init_run_id, agent_role="agent",
        )
        initializer = Initializer(
            llm=init_llm,
            brain=brain,
            user_input=_prompt_user,
            domain_addendum=GRID_ADDENDUM,
            max_turns=INIT_MAX_TURNS,
        )
        agreed = initializer.run(opening_message=OPENING_MESSAGE)
        _print_mindstate(agreed)

        if not _confirm_continue():
            return

        mf_run_id = f"{base}-mindframe"
        player = Player(position=grid.start)
        tools = make_grid_tools(grid, player)
        agent_llm = LoggingLLMClient(
            inner=llm, sink=logger, run_id=mf_run_id, agent_role="agent",
        )
        cortex_llm = LoggingLLMClient(
            inner=llm, sink=logger, run_id=mf_run_id, agent_role="cortex",
        )
        agent = Agent(llm=agent_llm, brain=brain, app_tools=tools)
        cortex = Cortex(llm=cortex_llm, brain=brain)

        def on_turn() -> None:
            agent_llm.bump_turn()
            cortex_llm.bump_turn()

        harness = Harness(
            agent=agent, cortex=cortex, store=store, run_id=mf_run_id,
            max_turns=HARNESS_MAX_TURNS, on_turn_complete=on_turn,
        )
        result = harness.run(agreed)
        _print_run(grid, result, player.position)
    finally:
        logger.close()


if __name__ == "__main__":
    main()
```

**Verify Task 1:**
- `uv run ruff check src tests demos` — clean.
- `uv run mypy --strict src tests demos` — clean.
- Do NOT execute the script (interactive; operator runs it after the commit lands).

### Task 2: extend `demos/README.md`

Append (or insert in alphabetical order under the existing `grid/` heading) a new subsection. Keep tone parallel to the existing `grid/compare` section.

```markdown
## `grid/interactive` — Initializer-then-Harness alignment loop

A CLI script that walks the operator through the alignment phase:
`Initializer` chats with you against the real Anthropic API to agree on
a `MindState{goal, mindstate}` for the grid task. Once you submit, you
can drop straight into the Harness loop on that mindstate.

### Setup
Same as `grid/compare` — `ANTHROPIC_API_KEY` in `.env` at repo root.

### Run
```
uv run python -m demos.grid.interactive
```

### Output
The script prints `[initializer]> ...` for each Initializer turn and
prompts you with `you> ` for replies. After `submit_mindstate`, the
agreed `MindState` is printed and you're asked whether to run the
Harness on it. If yes, the Harness output (step count, finish summary,
final grid) is printed.

### Cost
Typical alignment runs use 4-10 conversation turns; the optional
Harness run adds another ~10-15 LLM calls. Total ~10-30k tokens; well
under $0.10 per session with Sonnet 4.6 prompt caching.

### Notes
- Trajectory rows from both phases land in the same
  `demos/.workspace/trajectories.duckdb` under run_ids
  `interactive-<ts>-init` and `interactive-<ts>-mindframe`.
- Brain writes from Initializer persist; subsequent runs may benefit
  from prior alignment context. Wipe `demos/.workspace/brain/` for a
  clean slate.
- `Ctrl+C` at any prompt aborts cleanly.
```

(If alphabetical ordering doesn't fit the existing README, append at the bottom — the existing structure is what matters.)

**Verify Task 2:**
- `uv run ruff check src tests demos` — clean (markdown isn't linted by ruff but check anyway).
- README opens correctly when viewed.

### Task 3: final verification + commit

```
uv run pytest -q
uv run ruff check src tests demos
uv run mypy --strict src tests demos
rg -i "pareto|nsga|smote|imbalanced|minority class" src tests demos
git diff --stat
```

Expected:
- pytest: `133 passed, 1 skipped` (no test changes).
- ruff + mypy: clean.
- domain-leak grep: zero.
- diff: `demos/grid/interactive.py` (new), `demos/README.md` (modified), spec + plan markdown (new).

**Commit:**
```
git add -A
git commit -m "$(cat <<'EOF'
Day 11: interactive Initializer demo

Add demos/grid/interactive.py: a CLI script that runs Initializer with
user_input=input against the real Anthropic API to agree on a
MindState{goal, mindstate} for the Day-9 grid task, then optionally
drops into Harness to drive the agent on that mindstate. After today
every public agent class (Initializer, Agent, Cortex) has an
end-to-end demo.

Initializer's domain_addendum describes the grid environment and the
shape of the mindstate it should submit. The shared TrajectoryLogger
captures both Initializer rows (run_id ending -init) and the
subsequent Harness rows (run_id ending -mindframe).

No library changes. demos/README.md gets a new section for the
interactive script. Pytest unchanged at 133 passed + 1 skipped; ruff
clean, mypy --strict clean, domain-leak grep clean.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

## Critical files
- **New:** `demos/grid/interactive.py`, spec + plan markdown.
- **Modified:** `demos/README.md`.
- **Unchanged:** all `src/mindframe/*`, all tests, all other demo files.

## Verification (final)
- `uv run pytest -q` — 133 passed + 1 skipped.
- `uv run ruff check src tests demos` — clean.
- `uv run mypy --strict src tests demos` — clean.
- Domain-leak grep — zero.
- Single commit `Day 11: interactive Initializer demo` on top of `841bef4`.
