# Baseline ReAct variant — mindframe Day 5

**Status:** design-locked 2026-04-22 (Day 5 of 14)
**Scope:** ship the conversation-history ReAct baseline that mindframe is benchmarked against. Lands `BaselineHarness`, a trajectory-closure `RenderContext` factory, and `BaselineResult`. Exercises Day 3's renderer-as-callable design as the second consumer.

## Context
mindframe's central thesis rejects autoregressive trajectory accumulation; Cortex regenerates a thin `MindState` each turn instead of accumulating conversation history. The thesis is empirically interesting only if the alternative is on the same shelf. Day 5 lands that alternative: a harness whose Agent sees the running trajectory each turn (no Cortex, no MindState regeneration). Day 6+ logging will let head-to-head experiments compare the two.

## Architectural separation (the user-flagged constraint)

The Anthropic `system` field carries Agent's stable base instructions (`_AGENT_BASE_PROMPT`, hardcoded in `src/mindframe/agents.py`). The `RenderContext` produces ONLY the user-message content. Day 5 honors this seam exactly:

- **mindframe path:** `system = _AGENT_BASE_PROMPT`, user message = `state_regeneration_renderer(state)` (goal + Cortex-synthesized mindstate).
- **baseline path:** `system = _AGENT_BASE_PROMPT` (same), user message = `make_trajectory_renderer(history)(state)` (goal + raw accumulated turns).

The same Agent class, the same system prompt, the same tool surface. The only difference is what fills the user message slot.

## Scope
**In:** `src/mindframe/baseline.py` (`BaselineHarness` class, `BaselineResult` dataclass, `make_trajectory_renderer` factory), `tests/test_baseline.py`, `src/mindframe/__init__.py` exports.

**Out:** trajectory persistence to disk (Day 6 logging), benchmark / comparison harness (deferred), Cortex involvement in baseline (deliberately excluded — the whole point), multi-provider abstraction.

## `make_trajectory_renderer` — closure-captured trajectory

```python
from collections.abc import Callable

from mindframe.context import RenderContext
from mindframe.state import MindState
from mindframe.types import AgentTurn


def make_trajectory_renderer(history: list[AgentTurn]) -> RenderContext:
    """Build a RenderContext that closes over a mutable AgentTurn list.

    Each call reads the current ``history`` and renders it as one
    user-message string. The harness mutates ``history`` between
    Agent.run calls; the closure sees those mutations.

    Output shape:
    - Empty history: ``<goal>...</goal>\\n\\nPick your first action now.``
    - With history: ``<goal>...</goal>\\n\\n<history>\\n<turns>\\n</history>\\n\\nPick your next action now.``

    Each turn is rendered as:
        Turn N:
          reasoning: <text>
          brain_reads: <comma-joined> | (none)
          action: <tool>(<input>) -> <result>

    ``state.mindstate`` is intentionally ignored — the trajectory IS
    the history in baseline mode; mindstate is mindframe-side state.
    """
    ...
```

The factory returns a closure, not a class — matches Day 3's free-function convention. The closed-over `history` is a `list` (mutable) so the harness can `append` between turns and the same renderer instance keeps working.

## `BaselineResult` — outcome dataclass

```python
@dataclass(frozen=True)
class BaselineResult:
    """Outcome of one BaselineHarness.run invocation."""
    history: tuple[AgentTurn, ...]   # non-finish turns only, in order
    finish_summary: str | None        # Agent's finish(summary), or None if max_turns hit
    step_count: int                   # number of non-finish Agent calls completed
```

`history` is a tuple at result time (immutable snapshot of what the run produced). The harness uses a list internally for mutation; converts to tuple in the result.

`step_count` semantics (matches Day-3 `HarnessResult` convention):
- `0` if Agent's first call returned `finish`.
- `N` if N turns ran before `finish` on turn N+1.
- equals `max_turns` if the cap was reached without `finish`.

## `BaselineHarness` — outer loop without Cortex

```python
class BaselineHarness:
    def __init__(
        self,
        *,
        llm: LLMClient,
        brain: Brain,
        app_tools: list[AppTool],
        max_turns: int = 50,
        max_agent_steps: int = 10,
    ) -> None: ...

    def run(self, initial_state: MindState) -> BaselineResult: ...
```

### `run` algorithm

```
history: list[AgentTurn] = []
renderer = make_trajectory_renderer(history)
agent = Agent(
    llm=self._llm,
    brain=self._brain,
    app_tools=self._app_tools,
    max_steps=self._max_agent_steps,
    render_context=renderer,
)

for step in 1 .. max_turns:
    turn = agent.run(initial_state)
    if turn.terminal_tool == "finish":
        return BaselineResult(
            history=tuple(history),
            finish_summary=turn.terminal_result,
            step_count=step - 1,
        )
    history.append(turn)

return BaselineResult(
    history=tuple(history),
    finish_summary=None,
    step_count=max_turns,
)
```

**Invariants:**
- `Agent.run` is called with the SAME `initial_state` every turn — the goal is pinned, mindstate is whatever the caller passed (often empty `""`). The renderer ignores `state.mindstate` so the field's value is irrelevant in baseline mode.
- The trajectory renderer is constructed ONCE, before the loop. It closes over the `history` list, which the loop mutates. Each `Agent.run` call invokes the renderer at most once at the start of its inner tool-use loop, so the renderer reads the current `history` at that moment.
- Finish turns are NOT appended to `history` — they don't inform any future render call.
- No Cortex. No StateStore. No persistence. The library takes no stance on logging — Day 6 owns that.

### Error handling — propagate

`Agent.run` raising `RuntimeError` (step cap, malformed LLM response, no tool calls, write attempt, app-tool exception) propagates out of `BaselineHarness.run`. Whatever turns landed in `history` before the error are lost (no in-flight save). Callers wrap if they want recovery.

## Domain-genericity

Nothing in `baseline.py` or its tests references domain terminology. The trajectory format uses generic field names from `AgentTurn` (`reasoning`, `brain_reads`, `terminal_tool`, `terminal_input`, `terminal_result`). The factory and class names are domain-neutral.

## Test plan — `tests/test_baseline.py`

All tests use the existing `StubLLM` from `tests/conftest.py` and the `echo_tool` fixture. Eight tests:

1. **`test_make_trajectory_renderer_empty_history`** — renderer with empty `history` produces `<goal>...</goal>\n\nPick your first action now.` (no `<history>` block).
2. **`test_make_trajectory_renderer_with_turns`** — renderer with two synthetic `AgentTurn` records produces output containing `<history>`, `Turn 1:`, `Turn 2:`, both turns' `terminal_tool` names, and the trailing `Pick your next action now.` cue.
3. **`test_make_trajectory_renderer_ignores_mindstate`** — same `AgentTurn` history rendered against `MindState(goal="g", mindstate="A")` and `MindState(goal="g", mindstate="B")` produces byte-identical output (mindstate is not consulted).
4. **`test_baseline_first_turn_finish`** — Agent's first call returns `finish`. `BaselineResult.step_count == 0`, `history == ()`, `finish_summary` populated.
5. **`test_baseline_accumulates_trajectory_across_turns`** — three Agent turns: echo / echo / finish. The second LLM call's `messages[0]["content"]` contains `Turn 1:` (verifies the closure mutation propagates). The third LLM call's content contains both `Turn 1:` and `Turn 2:`. `step_count == 2`. `history` has length 2.
6. **`test_baseline_max_turns_returns_none_summary`** — looping echo turns, `max_turns=3`, never finish. `finish_summary is None`, `step_count == 3`, `history` has length 3.
7. **`test_baseline_propagates_agent_runtime_error`** — Agent emits no tool calls → `RuntimeError`. Exception propagates out of `BaselineHarness.run`.
8. **`test_baseline_does_not_use_cortex`** — happy path with finish on turn 2; verify the StubLLM was called exactly twice (once per Agent turn), not three times (which would imply a Cortex call between).

## Integration with prior days

**Modified:**
- `src/mindframe/__init__.py` — export `BaselineHarness`, `BaselineResult`, `make_trajectory_renderer`. Final `__all__` ordering is alphabetical (capitals before lowercase): ..., `Agent`, `AgentTurn`, `AnthropicLLMClient`, `AppTool`, `BaselineHarness`, `BaselineResult`, `Brain`, `BrainReadRecord`, `Cortex`, `Harness`, `HarnessResult`, `Initializer`, `LLMClient`, `LLMResponse`, `MindState`, `RenderContext`, `StateStore`, `ToolCall`, `make_trajectory_renderer`, `state_regeneration_renderer`.

**Unchanged:**
- `src/mindframe/types.py`, `state.py`, `persistence.py`, `brain.py`, `tools.py`, `context.py`, `harness.py`, `llm.py`, `agents.py` — Day 5 doesn't change a public surface or alter consumer behavior.
- All 79 tests from Day 4 keep passing unchanged.

**New:**
- `src/mindframe/baseline.py` — `BaselineHarness` + `BaselineResult` + `make_trajectory_renderer`.
- `tests/test_baseline.py` — eight tests above.

## Verification
- 79 Day-4 tests still pass (78 + 1 skipped) unchanged.
- ~8 new tests bring the count to ~87 collected (86 pass + 1 skip).
- `ruff` clean (line length 100), `mypy --strict src tests` clean across 20 source files.
- Domain-leak grep clean (`pareto|nsga|smote|imbalanced|minority class` returns nothing in `src/`, `tests/`, the Day-5 spec, the Day-5 plan).
- Day-1 sanity grep clean (`AgentState|Evidence|agent_state` returns nothing in `src/`, `tests/`, README).
- `git log a41df0e..HEAD --oneline` shows exactly one commit: `Day 5: baseline ReAct variant`.

## Out of scope (explicitly deferred)
- **Trajectory persistence to disk.** Day 6 logging owns this — the trajectory shape and storage format will be designed alongside token / cache-hit telemetry capture.
- **Benchmark / comparison harness.** A `compare_runs(...)` helper that runs mindframe and baseline side-by-side on identical goals is not Day 5. We need to know what counts as a "task" and what aggregations matter before designing it.
- **Cortex involvement in baseline.** Deliberately excluded. The whole point of baseline is "no reflective regeneration."
- **StateStore for baseline.** Baseline doesn't have a `MindState` to persist; it has a trajectory. Persistence is Day 6.
- **Multi-provider abstraction.** mindframe is Anthropic-native by design; the `LLMClient` Protocol is the seam, and Day 5 doesn't widen it.
- **Anthropic-message-structured trajectory.** Day 5 honors Day 3's `RenderContext = Callable[[MindState], str]` contract — the trajectory becomes a single text-encoded blob inside one user message. A future spec may revisit if message-structured baseline becomes necessary for benchmark fairness.
