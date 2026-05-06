# Run-comparison orchestrator — mindframe Day 8

**Status:** design-locked 2026-04-25 (Day 8 of 14)
**Scope:** ship a single `run_comparison(...)` function that drives mindframe and baseline back-to-back on the same initial state, with both runs wired into one `TrajectoryLogger`. Returns a `RunComparison` dataclass holding both run results plus the head-to-head analytics dict. After this commit, "given a goal, here's the head-to-head" is one function call.

## Context
Days 6 and 7 closed the data-capture and data-readout loops. What's still missing is the *write-side coordination* that wires it all together: building Agent + Cortex with logging clients for mindframe, building BaselineHarness with its own logging client for baseline, threading the turn-boundary hooks correctly, and finally invoking `compare_runs`. Today's deliverable is the function that does that wiring.

## Architectural decisions (auto-locked, no brainstorm)

1. **Free function, not a class.** Single `run_comparison(...)` in `src/mindframe/orchestration.py`. Stateless coordination doesn't justify a class.
2. **Frozen `RunComparison` dataclass for return.** `mindframe: HarnessResult`, `baseline: BaselineResult`, `comparison: dict[str, Any]`. Matches Day-3/5 result-dataclass precedent; types help callers.
3. **Single `run_id` kwarg, derived per side.** Caller passes one `run_id`; orchestrator uses `f"{run_id}-mindframe"` and `f"{run_id}-baseline"` for the logger and `compare_runs`.
4. **mindframe runs first.** If mindframe fails (RuntimeError), baseline does NOT run. Saves tokens during debugging.
5. **Errors propagate.** No try/except; caller wraps if they want recovery. Whatever rows landed in the logger before the error are kept.
6. **Logger and StateStore are caller-owned.** Orchestrator does NOT open or close them. Callers can reuse the same logger across many `run_comparison` calls.
7. **One `LLMClient` instance, multiple wrappings.** The orchestrator wraps the same `llm` with three `LoggingLLMClient` instances (different `agent_role` and `run_id` combos). The Day-4 `AnthropicLLMClient` is stateful (`last_usage`), but each `LoggingLLMClient.call` reads `last_usage` immediately after `inner.call` returns, so concurrent wrappings don't conflict — calls are sequential through Agent / Cortex / BaselineHarness loops.

## Module layout

### `src/mindframe/orchestration.py`

```python
"""Run-comparison orchestrator: drive mindframe and baseline back-to-back.

Day-8 design: one ``run_comparison(...)`` function constructs Agent +
Cortex (for mindframe) and BaselineHarness (for baseline) with logging
LLM clients wired into a shared ``TrajectoryLogger``. Mindframe runs
first; if it raises, baseline does not run. After both runs succeed,
calls ``compare_runs`` to produce the head-to-head analytics dict.

The orchestrator does not own the logger or state store — the caller
passes them in and is responsible for their lifecycle.
"""
```

### Public API

```python
@dataclass(frozen=True)
class RunComparison:
    """Outcome of one ``run_comparison`` invocation."""
    mindframe: HarnessResult
    baseline: BaselineResult
    comparison: dict[str, Any]


def run_comparison(
    initial_state: MindState,
    *,
    llm: LLMClient,
    brain: Brain,
    app_tools: list[AppTool],
    store: StateStore,
    logger: TrajectoryLogger,
    run_id: str,
    domain_addendum: str = "",
    max_turns: int = 50,
    max_agent_steps: int = 10,
    max_cortex_steps: int = 15,
) -> RunComparison: ...
```

### Algorithm

```
mindframe_run_id = f"{run_id}-mindframe"
baseline_run_id = f"{run_id}-baseline"

# Mindframe path
mf_agent_llm = LoggingLLMClient(inner=llm, sink=logger,
                                run_id=mindframe_run_id, agent_role="agent")
mf_cortex_llm = LoggingLLMClient(inner=llm, sink=logger,
                                 run_id=mindframe_run_id, agent_role="cortex")
agent = Agent(llm=mf_agent_llm, brain=brain, app_tools=app_tools,
              max_steps=max_agent_steps)
cortex = Cortex(llm=mf_cortex_llm, brain=brain,
                domain_addendum=domain_addendum, max_steps=max_cortex_steps)
def mf_on_turn_complete():
    mf_agent_llm.bump_turn()
    mf_cortex_llm.bump_turn()
harness = Harness(agent=agent, cortex=cortex, store=store,
                  run_id=mindframe_run_id, max_turns=max_turns,
                  on_turn_complete=mf_on_turn_complete)
mf_result = harness.run(initial_state)

# Baseline path
bl_agent_llm = LoggingLLMClient(inner=llm, sink=logger,
                                run_id=baseline_run_id, agent_role="agent")
baseline = BaselineHarness(llm=bl_agent_llm, brain=brain,
                           app_tools=app_tools, max_turns=max_turns,
                           max_agent_steps=max_agent_steps,
                           on_turn_complete=bl_agent_llm.bump_turn)
bl_result = baseline.run(initial_state)

# Analytics
comparison_dict = compare_runs(logger, mindframe_run_id, baseline_run_id)

return RunComparison(mindframe=mf_result, baseline=bl_result,
                     comparison=comparison_dict)
```

## Test plan — `tests/test_orchestration.py`

All tests use `StubLLM` for `llm`, `tmp_path` for store + logger, and the existing `echo_tool` fixture (or a local builder). Six tests:

1. **`test_run_comparison_returns_both_results_and_comparison`** — Both runs finish on first turn; verify `RunComparison.mindframe.finish_summary` and `RunComparison.baseline.finish_summary` are populated; `RunComparison.comparison` has the `{"a", "b", "deltas"}` shape.
2. **`test_run_comparison_uses_derived_run_ids`** — After the call, querying `load_calls(logger, "rid-mindframe")` and `load_calls(logger, "rid-baseline")` returns rows; `load_calls(logger, "rid")` (the base) returns empty.
3. **`test_run_comparison_runs_mindframe_first`** — Construct a `StubLLM` whose only response triggers `Cortex` to fail (no tool calls); assert that `BaselineHarness` would have triggered an exhausted-responses error if it had run, but the error we get is the mindframe RuntimeError. Verifies baseline didn't run.
4. **`test_run_comparison_propagates_baseline_error`** — Mindframe finishes first turn (1 response consumed); baseline's first call has no tool calls (RuntimeError). Verify the orchestrator raises and the mindframe run is fully persisted (StateStore has step 0; logger has the mindframe row).
5. **`test_run_comparison_logs_correct_agent_roles`** — Mindframe runs Agent + Cortex (one turn each), baseline runs Agent. After the call: `summarize_run(logger, "rid-mindframe")["by_role"]` has both `"agent"` and `"cortex"`; `summarize_run(logger, "rid-baseline")["by_role"]` has only `"agent"`.
6. **`test_run_comparison_threads_domain_addendum_to_cortex`** — Pass `domain_addendum="DOMAIN_MARKER"`. Inspect the StubLLM's captured `system` strings; the second call (Cortex's) contains `DOMAIN_MARKER`; the others (Agent + Baseline) do not.

## Integration with prior days

**Modified:**
- `src/mindframe/__init__.py` — export `run_comparison` and `RunComparison`.

**Unchanged:**
- All other source files. `agents.py`, `harness.py`, `baseline.py`, `logging.py`, `analytics.py`, `llm.py`, `context.py`, `brain.py`, `state.py`, `persistence.py`, `tools.py`, `types.py` are untouched.
- All 116 tests from Day 7 keep passing unchanged.

**New:**
- `src/mindframe/orchestration.py` — `RunComparison` + `run_comparison`.
- `tests/test_orchestration.py` — six tests above.

## Verification
- 116 Day-7 tests still pass unchanged (115 + 1 skipped).
- 6 new tests bring the count to 122 collected (121 pass + 1 skip).
- `ruff` clean, `mypy --strict src tests` clean across 25 source files.
- Domain-leak grep clean.
- Single `Day 8: run-comparison orchestrator` commit.

## Out of scope (explicitly deferred)
- **Multi-trial averaging** (run mindframe + baseline N times each, average the comparison). Useful for variance characterization but adds API surface; ship if a consumer asks.
- **Async / parallel execution.** Sequential is fine for a measurement helper; both runs share an `LLMClient` instance and concurrent calls would race anyway.
- **Initializer integration.** Caller decides whether to run Initializer separately and pass the resulting `MindState` as `initial_state`. Same convention as Day 3 `Harness`.
- **Custom renderers per side.** Mindframe uses the default `state_regeneration_renderer` (Agent's default); baseline uses `make_trajectory_renderer`. Callers wanting custom renderers should drop down to the harnesses directly.
- **Comparison dataframe / report rendering.** `RunComparison.comparison` is a plain dict; consumers format it themselves.
