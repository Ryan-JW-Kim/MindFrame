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
            latest = store.load_latest(mf_run_id)
            if latest is not None:
                step, state = latest
                first_line = state.mindstate.splitlines()[0] if state.mindstate else "<empty>"
                print(f"  [turn {step}] mindstate→ {first_line[:120]}")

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
