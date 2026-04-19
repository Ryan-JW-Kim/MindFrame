# Context management design — mindframe

**Status:** design-locked 2026-04-18 (Day 1 of 14)
**Scope:** architectural specification for mindframe's context-management subsystem. Supersedes the initial scaffold's 7-field `AgentState` schema.

## Context
Day 1 of mindframe's scaffold was already on disk (Pydantic `AgentState`, SQLite `StateStore`, stub modules) when this design session began. Before freezing the schema v1 and committing Day 1, we re-examined the context-management architecture. The conclusions below supersede the scaffold's initial assumptions — `state.py` is rewritten and new primitives (`Brain`, `Cortex`, `Initializer`, `Agent`, `Harness`) are introduced before the Day 1 commit lands.

## The architectural bet
mindframe rejects autoregressive trajectory accumulation. At step K the action-selecting LLM does *not* see a growing transcript of prior messages and tool results. Instead it sees a compact **mindstate** that has been regenerated from the prior mindstate plus the latest observation, augmented by a long-lived external memory. Context size at step K is bounded, not O(K).

The library ships a conversation-history ReAct baseline for head-to-head comparison. Same tools, same model, same goal — only the context-rendering policy differs. That fair comparison is the empirical claim.

## Three-agent decomposition
mindframe is a composition of three distinct LLM patterns.

### 1. Initializer — Phase 0, one-shot, conversational
- Goal-alignment QA with the human user.
- Has full `Brain` tool access (read / list / write / archive / grep) during alignment.
- Terminal action: `submit_mindstate(mindstate: str)` — emits the first mindstate as a *synthesized* "state of mind with the goal in mind," not a conversation transcript.
- Also returns the aligned `goal: str` (pinned immutable).
- Standard conversational agent; nothing novel in the mechanics.

### 2. Agent — per-turn, LLM + tools
- Reads `(goal, mindstate, tool_schemas)`; emits a tool call.
- Stateless across turns; all carried context lives in the mindstate.
- Standard tool-use pattern; also used by the baseline with a different context source.
- Can end a run early by calling the library-owned `finish(summary: str)` tool.

### 3. Cortex — per-turn, the key failure point
- A ReAct agent over the Brain, not a single LLM call.
- Inputs per invocation: `(prior.goal, prior.mindstate, agent.reasoning, agent.tool_call, tool.result)`.
- Inner loop: `read_memory` / `list_memory` / `grep_memory` → synthesize → `write_memory` or `archive_memory` as needed → `submit_mindstate(new_mindstate)`.
- Boundedness claim: Cortex's internal tool-use transcript lives entirely within one Cortex invocation and is discarded at the end. Only the emitted mindstate (plus any Brain writes Cortex chose to persist) survive across turns.

## Mindstate shape — thin envelope
```python
class MindState(BaseModel):
    goal: str       # immutable after Initializer; the anchor
    mindstate: str  # free-form text, rewritten by Cortex each turn
```
- `state.py` replaces the 7-field `AgentState` with this 2-field `MindState`. The `Evidence` class is removed.
- `persistence.py` shape unchanged — still serializes as JSON keyed by `(run_id, step)`.
- Renames: `AgentState` → `MindState`. `StateStore` method signatures keep the same shape, typed against `MindState`.

## Loop shape
```
PHASE 0 (one-shot)                  PHASE 1..N (loop)
  Initializer ──► MindState₀ (goal + first_mindstate, synthesized)
                    │
                    ▼
              ┌── Agent chooses tool call
              │        │
              │        ▼
              │    [tool runs, returns result]
              │        │
              │        ▼
              │    Cortex regenerates mindstate  (ReAct over Brain)
              └──────────────────────────────────┘

Termination:
  - Agent calls finish(summary: str)  OR
  - harness max_turns cap reached
```

## The Brain — external memory store
- **Scope: cross-run, per-project.** A directory of markdown files that persists across mindframe invocations against the same project. Memory accumulates across sessions.
- **Path-as-semantics.** File paths carry meaning (`Brain/how_to/<topic>.md`, `Brain/experiment_results_for/<experiment>.md`, etc.). The library prescribes no taxonomy; Cortex and Initializer invent and evolve it.
- **Location: caller-specified** (mirrors `StateStore(path)`; keeps the library domain-generic).
- **Concurrency: single-writer v1.** Concurrent runs against the same Brain are explicitly out of scope.
- **Commit / ignore policy: app-layer choice.** mindframe takes no stance on version-controlling a Brain.

### Brain tool surface (exposed to Cortex and Initializer)
```python
read_memory(path: str) -> str
list_memory(glob: str = "**/*.md") -> list[str]
write_memory(path: str, body: str) -> None              # create or overwrite
archive_memory(path: str, justification: str) -> None   # move to _archive/
grep_memory(pattern: str, glob: str = "**/*.md") -> list[tuple[str, int, str]]
```

### Archive semantics
- `archive_memory` moves `Brain/<path>` to `Brain/_archive/<path>`.
- The library auto-injects a YAML frontmatter block before the original content. Caller supplies only the justification text; the library owns formatting so it stays consistent and greppable.

Example archived file:
```markdown
---
archived_at: 2026-04-18T14:32:00Z
archived_from: Brain/how_to/architecture_v01.md
justification: |
  Abandoned v01 after subagent pattern outperformed monolithic approach —
  see Brain/experiment_results_for/v02_subagents.md.
---

[original content below]
```

Nothing is ever truly lost; future Cortex or Initializer invocations can grep `_archive/` to reconstruct why prior directions were abandoned.

## Cortex / Initializer output contract
Both end their work by calling:
```python
submit_mindstate(mindstate: str) -> None
```
The harness extracts `mindstate` from the tool-call arguments. No prose contamination. A Cortex or Initializer turn is "done" iff it called this tool.

## Baseline parity
- Same `Agent` class in both modes.
- What differs is the **context renderer** that produces the prompt the Agent sees.
  - **State-regeneration mode:** `render(goal, mindstate) -> prompt`.
  - **Baseline ReAct mode:** `render(goal, trajectory_so_far) -> prompt`.
- Agent's interface in both: `(context_str, tool_schemas) -> tool_call`.
- Makes the empirical comparison surgical — swap the renderer, hold everything else constant.

## Trajectory logging — deferred
`StateStore` captures per-turn `MindState` snapshots (already on disk). A future `logging.py` (Day 3+) will add the duckdb/pyarrow analytics log with:
- Cortex's inner ReAct trace per turn.
- Raw tool inputs/outputs from Agent's per-turn tool calls.
- Token counts, timings.

Not on the Day 1/2 critical path.

## Domain genericity (non-negotiable)
No ML / NSGA-II / imbalanced-classification / Pareto / SMOTE terminology in library code, docs, tests, or commit messages. Applications extend via composition in their own repos.

## Implementation touchpoints

**Files to rewrite:**
- `src/mindframe/state.py` — `Evidence` removed; `AgentState` → `MindState` with `{goal, mindstate}`.
- `src/mindframe/persistence.py` — typed against `MindState`; SQL schema unchanged.
- `src/mindframe/__init__.py` — re-exports updated.
- `tests/test_smoke.py` — smoke tests updated to the new shape (no `Evidence`, no 7-field `AgentState`).

**New modules (stubs or functional depending on Day 2 scope):**
- `src/mindframe/brain.py` — `Brain` primitive + the 5 memory tools.
- `src/mindframe/agents.py` — `Initializer`, `Agent`, `Cortex` classes (or split across files if it reads cleaner).
- `src/mindframe/harness.py` — outer loop + `finish` tool + `max_turns` plumbing.
- `src/mindframe/context.py` — renderers for state-regeneration and baseline modes.
- `src/mindframe/baselines.py` — the baseline ReAct harness variant.

**Tests to add (beyond today's smoke):**
- Brain round-trip (read / write / list / archive / grep).
- Archive frontmatter format invariance.
- MindState round-trip through `StateStore`.

## Verification (post-implementation)
- `MindState` constructs, persists, and round-trips through `StateStore`.
- `Brain` read / write / list / grep / archive all work in a `tmp_path` fixture; archived files have correct YAML frontmatter.
- Initializer, Agent, Cortex each have typed signatures and a minimal happy-path test.
- Baseline ReAct harness exists and shares the `Agent` class.
- `ruff` clean, `mypy --strict` clean, `pytest -q` green.
- `git grep -iE 'pareto|nsga|smote|imbalanced|minority class'` returns nothing in library code.
