"""Run-comparison orchestrator: drive mindframe and baseline back-to-back.

Day-8 design: one ``run_comparison(...)`` function constructs Agent +
Cortex (for mindframe) and BaselineHarness (for baseline) with logging
LLM clients wired into a shared ``TrajectoryLogger``. Mindframe runs
first; if it raises, baseline does not run. After both runs succeed,
calls ``compare_runs`` to produce the head-to-head analytics dict.

The orchestrator does not own the logger or state store - the caller
passes them in and is responsible for their lifecycle. The same ``llm``
instance is wrapped multiple times (once per ``(run_id, agent_role)``
combination) by ``LoggingLLMClient``; calls are sequential through the
harness loops, so the wrappings do not contend.

Day-10 addition: callers with stateful tool handlers (mutable closure
state) can pass ``app_tools_factory`` instead of ``app_tools``. The
factory is invoked once per side, so each side gets a fresh tool list
and state does not leak between sides.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from mindframe.agents import Agent, AppTool, Cortex
from mindframe.analytics import compare_runs
from mindframe.baseline import BaselineHarness, BaselineResult
from mindframe.brain import Brain
from mindframe.harness import Harness, HarnessResult
from mindframe.logging import LoggingLLMClient, TrajectoryLogger
from mindframe.persistence import StateStore
from mindframe.state import MindState
from mindframe.types import LLMClient


@dataclass(frozen=True)
class RunComparison:
    """Outcome of one ``run_comparison`` invocation.

    ``mindframe`` is the ``HarnessResult`` from the state-regeneration
    side. ``baseline`` is the ``BaselineResult`` from the
    conversation-history side. ``comparison`` is the
    ``compare_runs(logger, "{run_id}-mindframe", "{run_id}-baseline")``
    dict - caller can pull totals, deltas, or per-role breakdowns from
    here without re-querying the logger.
    """

    mindframe: HarnessResult
    baseline: BaselineResult
    comparison: dict[str, Any]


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
    """Drive mindframe then baseline on ``initial_state``; return both results + comparison.

    The ``run_id`` kwarg is used as a base; the per-side run_ids written
    to the logger are ``f"{run_id}-mindframe"`` and ``f"{run_id}-baseline"``.

    Mindframe runs first. If it raises, baseline does NOT run - the
    error propagates, and whatever rows landed in the logger before the
    error are preserved.

    The ``store`` is used only by the mindframe path (per-turn
    ``MindState`` snapshots); baseline keeps its trajectory in memory.

    Tool wiring: pass exactly one of ``app_tools`` or
    ``app_tools_factory``. With ``app_tools``, both sides receive the
    same list reference (Day-8 semantics). With ``app_tools_factory``,
    the factory is called once per side, so each side gets a fresh
    tool list - useful when handlers close over mutable state that
    must not leak between sides. Passing both, or neither, raises
    ``ValueError`` before any LLM client is constructed.
    """
    if (app_tools is None) == (app_tools_factory is None):
        raise ValueError(
            "run_comparison: pass exactly one of app_tools or app_tools_factory"
        )

    def _build_tools() -> list[AppTool]:
        if app_tools is not None:
            return app_tools
        assert app_tools_factory is not None  # validated above
        return app_tools_factory()

    mindframe_run_id = f"{run_id}-mindframe"
    baseline_run_id = f"{run_id}-baseline"

    mf_agent_llm = LoggingLLMClient(
        inner=llm, sink=logger, run_id=mindframe_run_id, agent_role="agent",
    )
    mf_cortex_llm = LoggingLLMClient(
        inner=llm, sink=logger, run_id=mindframe_run_id, agent_role="cortex",
    )
    mf_tools = _build_tools()
    agent = Agent(
        llm=mf_agent_llm, brain=brain, app_tools=mf_tools, max_steps=max_agent_steps,
    )
    cortex = Cortex(
        llm=mf_cortex_llm, brain=brain,
        domain_addendum=domain_addendum, max_steps=max_cortex_steps,
    )

    def _mf_on_turn_complete() -> None:
        mf_agent_llm.bump_turn()
        mf_cortex_llm.bump_turn()

    harness = Harness(
        agent=agent, cortex=cortex, store=store, run_id=mindframe_run_id,
        max_turns=max_turns, on_turn_complete=_mf_on_turn_complete,
    )
    mf_result = harness.run(initial_state)

    bl_agent_llm = LoggingLLMClient(
        inner=llm, sink=logger, run_id=baseline_run_id, agent_role="agent",
    )
    bl_tools = _build_tools()
    baseline = BaselineHarness(
        llm=bl_agent_llm, brain=brain, app_tools=bl_tools,
        max_turns=max_turns, max_agent_steps=max_agent_steps,
        on_turn_complete=bl_agent_llm.bump_turn,
    )
    bl_result = baseline.run(initial_state)

    # ``compare_runs`` opens a read-only duckdb connection on the same
    # database file; ``logger.read_only()`` briefly releases the writer
    # so duckdb will allow it, then restores the writer afterward.
    with logger.read_only():
        comparison_dict = compare_runs(logger, mindframe_run_id, baseline_run_id)

    return RunComparison(
        mindframe=mf_result, baseline=bl_result, comparison=comparison_dict,
    )
