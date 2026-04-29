# Harness + context renderer — mindframe Day 3

**Status:** design-locked 2026-04-20 (Day 3 of 14)
**Scope:** specify the outer agent loop (`Harness`) and Agent's context renderer. Baseline ReAct, real LLM client, and trajectory logging remain deferred.

## Context
Day 2 landed Initializer, Agent, and Cortex as independently-runnable classes against the `LLMClient` Protocol. Day 3 wires them into an outer loop and externalizes Agent's prompt composition behind a callable so the baseline ReAct variant can reuse the same Agent class later with a different context source.

## Scope
**In:** `src/mindframe/context.py` (render-context callable + library default), `src/mindframe/harness.py` (`Harness` class + `HarnessResult`), modifications to `Agent.__init__` to accept an optional render-context callable, new `tests/test_harness.py` + augmented `tests/test_agents.py` for the renderer injection.

**Out:** Initializer orchestration inside Harness, LLM client implementation, baseline ReAct variant, trajectory logging, concurrent-run coordination, token/cost tracking.

## Renderer — callable, not a class

Agent's prompt composition is a single function from `MindState` to prompt string:

```python
from collections.abc import Callable
from mindframe.state import MindState

RenderContext = Callable[[MindState], str]


def state_regeneration_renderer(state: MindState) -> str:
    """Default: pin the goal, include the mindstate, cue the next action."""
    return (
        f"<goal>{state.goal}</goal>\n\n"
        f"<mindstate>\n{state.mindstate}\n</mindstate>\n\n"
        f"Pick your next action now."
    )
```

The `RenderContext` type alias is exported so downstream implementations (including the eventual baseline ReAct renderer, which will close over a running trajectory) type-check cleanly.

### Agent integration

Day 2's `Agent.__init__` gains a new kwarg:

```python
def __init__(
    self,
    *,
    llm: LLMClient,
    brain: Brain,
    app_tools: list[AppTool],
    max_steps: int = 10,
    render_context: RenderContext | None = None,
) -> None:
    ...
    self._render_context = render_context or state_regeneration_renderer
```

And `Agent._format_state` is removed — `self._render_context(state)` is called inline where `_format_state` was used. The change is strictly additive to the public API (new optional kwarg with sensible default); existing callers continue to work.

## Harness — outer loop

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class HarnessResult:
    """Outcome of one complete Harness.run invocation."""
    final_state: MindState       # last saved state in StateStore
    finish_summary: str | None   # Agent's finish(summary) text, or None if max_turns hit
    step_count: int              # number of turns completed (0-indexed steps taken)


class Harness:
    def __init__(
        self,
        *,
        agent: Agent,
        cortex: Cortex,
        store: StateStore,
        run_id: str,
        max_turns: int = 50,
    ) -> None: ...

    def run(self, initial_state: MindState) -> HarnessResult: ...
```

### `Harness.run` algorithm

```
save(run_id, 0, initial_state)
current = initial_state
for step in 1 .. max_turns:
    turn = agent.run(current)
    if turn.terminal_tool == "finish":
        return HarnessResult(final_state=current, finish_summary=turn.terminal_result, step_count=step - 1)
    current = cortex.run(current, turn)
    save(run_id, step, current)
return HarnessResult(final_state=current, finish_summary=None, step_count=max_turns)
```

**Invariants:**
- The initial state is always persisted at step 0.
- Step N in `StateStore` reflects the mindstate after Cortex's N-th regeneration.
- When Agent calls `finish`, Cortex is NOT invoked for that turn — no new mindstate is produced, so no new StateStore row.
- `step_count` counts completed turns: 0 if Agent's first call was `finish`; N if `max_turns=N` was reached without `finish`.
- The outer `max_turns` cap is independent of per-agent `max_agent_steps` / `max_cortex_steps` (Day 2).

## Persistence flow (diagram)

```
     ┌────────────────────┐
     │ initial_state      │ ─── save(run_id, 0, state)
     └──────────┬─────────┘
                ▼
         ┌─── agent.run
         │       │
         │       ▼
         │   AgentTurn
         │    ┌──┴──┐
         │    ▼     ▼
         │ finish  app tool
         │    │     │
         │    ▼     ▼
         │ break  cortex.run
         │         │
         │         ▼
         │     new_state ─── save(run_id, step, state)
         └─────────┘
```

## Error handling — propagate, don't catch

- `Agent.run` RuntimeError (step cap, malformed LLM response, no tool calls): propagates out of `Harness.run`. Last persisted StateStore row is the resumption point.
- `Cortex.run` RuntimeError: same — propagates, prior mindstate survived in StateStore from the previous step.
- App-tool handler exceptions: propagate through Agent (Day 2 doesn't wrap them) and out of Harness.
- `StateStore.save` raising `sqlite3.IntegrityError` on duplicate step: propagates. Indicates a bug (re-running with a used run_id) and should not be swallowed.

Callers wrap `Harness.run` in try/except if they want recovery behavior. The library takes no stance on retry policy.

## Integration with Day 2

**Modified:**
- `src/mindframe/agents.py` — `Agent.__init__` signature adds `render_context: RenderContext | None = None`; `Agent._format_state` removed; one-line replacement of the call site with `self._render_context(state)`.
- `src/mindframe/__init__.py` — export `Harness`, `HarnessResult`, `RenderContext`, `state_regeneration_renderer`.

**Unchanged:**
- `src/mindframe/state.py`, `persistence.py`, `brain.py`, `tools.py`, `types.py`.
- `Cortex` and `Initializer` — Cortex's prompt formatting stays internal to the class; baseline mode (later) swaps only the Agent's renderer, not Cortex's.

**New:**
- `src/mindframe/context.py` — `RenderContext` type alias and `state_regeneration_renderer` function.
- `src/mindframe/harness.py` — `Harness` class and `HarnessResult` dataclass.
- `tests/test_harness.py` — end-to-end tests via StubLLM covering: initial-state persistence, Agent→Cortex alternation, finish termination, max_turns cap, RuntimeError propagation, step-indexed StateStore rows.
- `tests/test_agents.py` additions — test Agent's default renderer matches Day 2 behavior; test custom renderer is honored.

## Verification
- 53 Day-2 tests still pass unchanged (Agent's new kwarg is optional with the same default behavior).
- `test_harness.py` covers: persistence at step 0; Cortex-regenerated state at steps 1..N; finish terminates with correct step_count; max_turns triggers HarnessResult with `finish_summary=None`; Agent or Cortex RuntimeError propagates through Harness without corrupting StateStore.
- `test_agents.py` new tests: `state_regeneration_renderer` used by default; custom renderer overrides cleanly; default renderer output contains `<goal>` / `<mindstate>` sections for consumers that need to scrape.
- `ruff` clean, `mypy --strict` clean, `pytest -q` green (~60 tests total).
- Domain-leak grep still clean.
- `git grep -i 'AgentState\|Evidence\|agent_state'` returns nothing in src/tests/README (Day 1 sanity check).

## Out of scope (explicitly deferred)
- **Initializer inside Harness.** Caller runs Initializer separately (or skips it) and passes `initial_state` to `Harness.run`. Different flows (CLI, scripted, test) shouldn't be constrained by a monolithic Harness.
- **LLM client implementation.** Tests use the Day-2 `StubLLM`. Real Anthropic SDK wrapper with prompt caching is its own spec.
- **Baseline ReAct variant.** The renderer-as-callable design lets baseline mode slot in later by providing a different `RenderContext`; no Harness changes required.
- **Trajectory logging.** `StateStore.save` already captures per-turn mindstate snapshots. `logging.py` (duckdb/parquet) for token counts, LLM inputs/outputs, and Cortex inner traces is a Day-4+ concern.
- **Resumption API.** Harness doesn't expose a `resume_from_step` helper yet — callers can read the latest state from `StateStore` and re-invoke `Harness.run` with a fresh run_id. A first-class resume helper lands with logging.
