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
