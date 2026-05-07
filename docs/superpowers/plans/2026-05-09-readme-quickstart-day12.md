# Implementation plan — Day 12 README + quickstart

**Spec:** `docs/superpowers/specs/2026-05-09-readme-quickstart-design.md`
**Goal:** rewrite the repo-root `README.md` in a single `Day 12: top-level README + quickstart` commit on top of `708990d`.

## Standing constraints
Domain-generic. No new deps. No source/test changes. Single commit.

## Tasks

### Task 1: rewrite `README.md`

Full new content (write directly; existing file's only content worth preserving is the diagram, which is reproduced verbatim below):

```markdown
# mindframe

Agent harness where context is regenerated from structured state each turn, not accumulated from conversation history.

```
           ┌──────────────────┐
           │   state store    │  ◄─── persisted MindState snapshot per turn
           └────────┬─────────┘
                    │ load current MindState
                    ▼
           ┌──────────────────┐
           │ context renderer │  ◄─── (goal, mindstate) → prompt
           └────────┬─────────┘
                    │ rendered prompt
                    ▼
           ┌──────────────────┐
           │     Agent        │  ◄─── LLM + tool schemas
           └────────┬─────────┘
                    │ tool call
                    ▼
           ┌──────────────────┐
           │   tool router    │
           └────────┬─────────┘
                    │ observation
                    ▼
           ┌──────────────────┐
           │     Cortex       │  ◄─── regenerates mindstate (ReAct over Brain)
           └────────┬─────────┘
                    │ new MindState
                    └─► write next snapshot to store
```

## What this is

mindframe is a Python library for building long-running LLM agents whose context for each turn is **regenerated from a small, structured `MindState`** rather than accumulated from a growing conversation transcript. Each turn the agent loads the current `MindState{goal, mindstate}` from a store, renders it into a fresh prompt, makes one tool call, and a separate reflective pass (Cortex) rewrites the mindstate based on what just happened.

The bet: for tasks with long horizons (dozens of turns) the autoregressive transcript pattern accumulates noise, drifts, and runs out of context, while a deliberately compact mindstate stays focused. mindframe is built to make that comparison directly testable — every run can be paired with a `BaselineHarness` ReAct run on the same task, and analytics helpers turn the resulting trajectories into per-run summaries and head-to-head deltas (tokens, latency, cache-hit ratio).

The library is domain-generic. It assumes nothing about the task — only that you can express goals as strings and provide tool handlers. Pick the demo that's closest to your shape and adapt.

## Three-agent architecture

- **`Initializer`** — alignment-mode, human-in-the-loop. Conversational goal setting; produces the initial `MindState{goal, mindstate}`.
- **`Agent`** — action-mode. Sees the current `MindState` rendered into a prompt, picks one tool call (an app tool or `finish`).
- **`Cortex`** — reflective-mode. Sees the just-completed turn (Agent's reasoning + the tool call + its result) and rewrites the mindstate so the next regeneration carries the right working memory forward.

Initializer and Cortex have read/write access to a `Brain` (a directory of markdown files used as long-term memory). Agent has read-only Brain access.

## Schema v1 (frozen)

```python
class MindState:
    goal: str       # pinned at run start by Initializer
    mindstate: str  # rewritten by Cortex each turn
```

Intentionally minimal. The library makes no commitment to what goes inside `mindstate` — that's task- and prompt-engineering territory. The schema is frozen for the duration of this build window so downstream consumers can rely on its shape.

## Install

```bash
uv sync
```

Set `ANTHROPIC_API_KEY` in a `.env` file at the repo root before running anything that touches the live API.

## Quickstart

```python
from pathlib import Path

from mindframe import (
    Agent,
    AnthropicLLMClient,
    AppTool,
    Brain,
    Cortex,
    Harness,
    MindState,
    StateStore,
)


def echo_handler(args: dict) -> str:
    return f"echoed: {args.get('text', '')}"


echo = AppTool(
    schema={
        "name": "echo",
        "description": "Echo a string back.",
        "input_schema": {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
            "additionalProperties": False,
        },
    },
    handler=echo_handler,
)

workspace = Path("./.workspace")
workspace.mkdir(exist_ok=True)

llm = AnthropicLLMClient()
brain = Brain(workspace / "brain")
store = StateStore(workspace / "states")

agent = Agent(llm=llm, brain=brain, app_tools=[echo])
cortex = Cortex(llm=llm, brain=brain)
harness = Harness(agent=agent, cortex=cortex, store=store, run_id="quickstart", max_turns=5)

initial = MindState(
    goal="Greet the world by echoing 'hello' once, then finish.",
    mindstate="No actions taken yet. Plan: call echo with text='hello', then finish.",
)
result = harness.run(initial)
print(result.finish_summary)
```

The harness saves a snapshot of `MindState` to `StateStore` after every turn; `run_id="quickstart"` namespaces those rows so multiple runs in the same store don't collide.

## Demos

Two runnable end-to-end demos live under [`demos/`](./demos/README.md):

- **`grid/compare`** — drives mindframe and `BaselineHarness` head-to-head on a 5×5 grid-navigation task and prints token / latency / cache-hit deltas.
- **`grid/interactive`** — runs `Initializer` interactively against the real Anthropic API to align on a `MindState`, then optionally drops into `Harness` on the agreed mindstate.

## Public API

Importable from `mindframe`:

State and persistence
- `MindState` — frozen `(goal, mindstate)` dataclass.
- `StateStore` — duckdb-backed per-(run_id, step) snapshots.
- `Brain` — markdown-file long-term memory.
- `BrainReadRecord` — Cortex/Agent brain-read trace.

Agents and orchestration
- `Initializer` — alignment-mode agent (human-in-the-loop).
- `Agent` — action-mode agent.
- `AppTool` — tool wrapper (`schema` + `handler`).
- `Cortex` — reflective-mode agent.
- `Harness` / `HarnessResult` — outer Agent → Cortex loop.
- `BaselineHarness` / `BaselineResult` — autoregressive-history ReAct comparator.
- `RunComparison` / `run_comparison` — drive mindframe + baseline back-to-back; returns both results plus the head-to-head dict.

Context and rendering
- `RenderContext` — `Callable[[MindState], str]` type alias.
- `state_regeneration_renderer` — default renderer.
- `make_trajectory_renderer` — renderer used inside `BaselineHarness`.

LLM clients and trajectory logging
- `LLMClient` / `LLMResponse` / `ToolCall` / `AgentTurn` — protocol + value types.
- `AnthropicLLMClient` — production client with prompt-cache breakpoints on system + tools.
- `TrajectoryLogger` — duckdb append-only `llm_calls` table.
- `LoggingLLMClient` — decorator that wraps any `LLMClient` and writes one row per call.

Analytics
- `summarize_run(logger, run_id)` — totals + derived ratios + per-role breakdown.
- `compare_runs(logger, run_id_a, run_id_b)` — pair of summaries plus `b - a` deltas.
- `load_calls(logger, run_id, *, agent_role=None)` — flat list of row dicts with JSON columns deserialized.

## Comparison & analytics

mindframe ships the comparator class first and the comparator harness `run_comparison` second, so a "does state regeneration actually pay off on this task?" question can be answered with one function call. Trajectory rows from both sides land in the same duckdb file; `compare_runs` returns `{a, b, deltas}` per-run summaries; `load_calls` exposes raw rows when the summary isn't enough.

For demo workflows, see `demos/grid/compare.py` for a working pattern (it inlines its own two-side orchestration because the grid agent's tools hold mutable `Player` state; `run_comparison` accepts an `app_tools_factory` kwarg if you need fresh tools per side).

## Status

Days 1-11 of a 14-day build window complete. The library, two end-to-end demos, and 133 tests + 1 skipped (mypy --strict + ruff clean) are in place. Days 12-14 cover docs and polish; no schema or API changes are planned for the remaining window.

## License

MIT — see `pyproject.toml`.
```

Notes for the implementer:
- The fenced-code-block-inside-fenced-code-block (the diagram) is the existing pattern; preserve it. Use four-backtick fences if needed to keep the inner block intact, OR replace the inner ``` fences with indented spaces. Markdown renderers vary; the existing file uses single-tier fences and renders OK on GitHub. **Match the existing file's exact diagram block character-for-character** to avoid rendering drift.
- The quickstart code block uses standard four-space indentation inside Python. Preserve it.
- Strip trailing whitespace before saving.
- Final newline at EOF.

### Task 2: verification + commit

```
uv run pytest -q
uv run ruff check src tests demos
uv run mypy --strict src tests demos
rg -i "pareto|nsga|smote|imbalanced|minority class" --glob "!.venv/**" --glob "!**/.pytest_cache/**" .
git diff --stat
git status --short
```

Expected:
- pytest: `133 passed, 1 skipped`.
- ruff + mypy: clean.
- Domain-leak grep: zero matches outside `.venv` and `.pytest_cache`.
- diff: `README.md` modified, two new docs added.

**Commit:**
```
git add -A
git commit -m "$(cat <<'EOF'
Day 12: top-level README + quickstart

Replace the placeholder sections at the repo root with substance:
what mindframe is, the three-agent architecture (Initializer / Agent
/ Cortex), the frozen MindState{goal, mindstate} schema, an
install/quickstart pair using only public API, pointers to the two
demos, and a flat public-API surface map grouped by module. The
existing ASCII diagram at the top is preserved.

No source or test changes. Pytest unchanged at 133 passed + 1
skipped; ruff clean, mypy --strict clean, domain-leak grep clean.

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

## Critical files
- **Modified:** `README.md`.
- **New:** spec + plan markdown.
- **Unchanged:** all source, all tests, all demos, `pyproject.toml`, `.gitignore`.

## Verification (final)
- `uv run pytest -q` — 133 passed + 1 skipped.
- ruff + mypy clean.
- Domain-leak grep zero.
- Single commit `Day 12: top-level README + quickstart` on top of `708990d`.
