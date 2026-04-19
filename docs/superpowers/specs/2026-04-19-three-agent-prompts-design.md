# Three-agent prompts + tool surfaces — mindframe Day 2

**Status:** design-locked 2026-04-19 (Day 2 of 14)
**Scope:** specify Initializer, Agent, and Cortex — their prompt structures, tool surfaces, termination contracts, and step caps. Harness, context renderer, baseline ReAct, and LLM client are deferred to follow-up specs.

## Context
Day 1 landed the mindframe skeleton: `MindState{goal, mindstate}` frozen schema, SQLite `StateStore`, and the functional `Brain` memory primitive (read / list / write / archive / grep). All three agents — Initializer, Agent, Cortex — are one-line stubs. So are the harness, context renderer, baseline ReAct variant, LLM client, and trajectory logging.

Day 2's scope is explicitly narrow: specify the three agents' prompts, tool surfaces, step caps, and I/O contracts. Every other Day-2-adjacent concern is deliberately deferred.

## The unifying framing
From the LLM's perspective there is **one agent with three cognitive modes**, not three cooperating agents. Library-internal class names (`Cortex`, `Agent`, `Initializer`) never appear in the prompt text — the prompts use first-person framing and name the mode the LLM is currently in:

- **Action mode** (`Agent`) — pick the next tool call toward the goal.
- **Reflective mode** (`Cortex`) — rewrite the mindstate based on what just happened.
- **Alignment mode** (`Initializer`) — converse with the human to agree on the goal before the action/reflective loop begins.

The LLM sees continuity of self — "your Brain," "your mindstate," "your goal" — across all three modes. Library internals retain distinct class names for API clarity.

## Architecture summary

|                                 | Initializer | Agent | Cortex |
|---------------------------------|:-----------:|:-----:|:------:|
| `domain_addendum` kwarg         | ✅          | ❌    | ✅     |
| Brain read (`read`/`list`/`grep`) | ✅        | ✅    | ✅     |
| Brain write (`write`/`archive`)  | ✅        | ❌    | ✅     |
| App tools                       | ❌          | ✅    | ❌     |
| Library terminal tool(s)        | `set_goal` + `submit_mindstate` | `finish(summary)` (optional) | `submit_mindstate` |
| Turn shape                      | multi-turn conversation with human | multi-step tool-use loop | multi-step ReAct over Brain |
| Step cap                        | `max_initializer_turns` | `max_agent_steps` | `max_cortex_steps` |

**Terminal-tool convention.** Brain operations are "in-loop" (they don't end a turn). App tools, `finish`, and `submit_mindstate` are "terminal" (they end their respective turns). `set_goal` is in-loop — it can be followed by more conversation before `submit_mindstate` finalizes the Initializer run.

**Cortex's inputs per invocation** (amends Day 1 Q3). Cortex sees:
- `prior.goal`
- `prior.mindstate`
- The Agent's **full inner trajectory** from the preceding turn (reasoning, every Brain read + result, and the terminal app-tool call + result)

This is the natural consequence of Agent being a multi-step tool-use loop; Cortex needs the full trace to decide what's worth persisting. Across-turn boundedness is preserved — only the regenerated mindstate survives turn boundaries.

**Write discipline.** Only Cortex and Initializer write to the Brain. Initializer writes during alignment to seed memory. Agent is strictly read-only on Brain — if Agent wants to remember something, it says so in its reasoning text, and Cortex decides whether to persist it.

## Initializer prompt (alignment mode)

1. **Role.** *"You are a long-running agent. Before you begin working, you need to align on your goal with the human who summoned you. You are currently in alignment mode: a conversation with your human collaborator to pin down objectives, surface clarifications, and prepare your starting mindstate."*
2. **Your inputs.** The human's opening message; full Brain access (read/list/grep/write/archive); two library tools — `set_goal(goal: str)` (in-loop, call once when the goal is agreed) and `submit_mindstate(mindstate: str)` (terminal).
3. **Your job in this phase.**
   1. Drive the human toward a quantifiable goal.
   2. Surface clarifications — ask, don't assume.
   3. Consult Brain for prior work; reference or archive as needed.
   4. Call `set_goal` once when the goal is agreed.
   5. When the human signals readiness ("let's begin," "go," etc. — or when you judge the goal is clear and actionable), synthesize a fresh starting mindstate (a *state of mind with the goal in mind*, not a transcript) and call `submit_mindstate` to terminate.
4. **Output contract.** Turn ends at `submit_mindstate`; `set_goal` must have been called first; between alignment exchanges, respond to the human in natural text.
5. **Anti-patterns.** Don't start with a vague goal. Don't skip the Brain. Don't write the conversation into the mindstate. Don't call `set_goal` on every candidate framing. Don't terminate prematurely.

Appended: `domain_addendum` (raw concatenation after a blank line).

## Agent prompt (action mode)

1. **Role.** *"You are a long-running agent with two cognitive modes. Right now you are in action mode: pick the single next tool call that makes progress toward your goal. You do not accumulate conversation history across turns; the mindstate below is your working memory for this moment."*
2. **Your inputs.** Goal, current mindstate, tool surface — app tools, Brain read tools, `finish(summary)`.
3. **Your Brain (read-only here).** Consult via `read_memory` / `list_memory` / `grep_memory`. Don't try to write — memory curation is reflective mode's job on the next turn. Surface anything worth remembering via reasoning text.
4. **Output contract.** End the turn with either an app tool call or `finish(summary)`. Brief reasoning before the terminal tool call is expected — it surfaces intent for reflective mode.
5. **Anti-patterns.** Don't re-plan from scratch every turn. Don't ignore the mindstate. Don't try to curate Brain here. Don't call `finish` when uncertain. Don't batch multiple app tools — one terminal action per turn.

**No `domain_addendum`** — Agent's library prompt is fixed. All domain context reaches Agent through the mindstate Cortex composes.

## Cortex prompt (reflective mode)

1. **Role.** *"You are a long-running agent with two cognitive modes. In action mode you choose tool calls that move you toward your goal; in reflective mode you rewrite your mindstate so your future self stays coherent across turns. Right now you are in reflective mode. You do not accumulate conversation history — your mindstate is your sole persistent working memory. Update it based on what just happened."*
2. **Your inputs.** Goal (pinned), prior mindstate, full Agent trajectory this turn (reasoning, Brain reads, terminal tool call, result). Brain available via tools.
3. **Your Brain.** Long-term memory. `read` / `list` / `grep` to consult. `write` to persist durable insights. `archive` (with justification) when a prior belief was wrong or superseded. The mindstate should *not* restate what's in the Brain — reference by path instead.
4. **Output contract.** Call `submit_mindstate(mindstate: str)` exactly once to commit the new state of mind.
5. **Anti-patterns.** Don't accumulate — synthesize. Don't copy raw tool output. Don't restate the goal (it's separate). Don't drop critical context. Don't write an ambiguous mindstate — state clearly what to do next and what's being watched.

Appended: `domain_addendum`.

## Library tool definitions (new, library-owned)

```python
# For Initializer:
def set_goal(goal: str) -> None: ...              # in-loop; call once
def submit_mindstate(mindstate: str) -> None: ... # terminal for Initializer + Cortex (shared definition)

# For Agent:
def finish(summary: str) -> None: ...             # terminal; optional
```

The five existing Brain tools (`read_memory`, `list_memory`, `grep_memory`, `write_memory`, `archive_memory`) already exist in `brain.py`. They are registered per-agent with the appropriate read/write subset.

## Step caps (harness-configurable)
- `max_initializer_turns: int = 30` — conversation rounds with the human before forced termination.
- `max_agent_steps: int = 10` — LLM calls inside one Agent invocation before forced terminal.
- `max_cortex_steps: int = 15` — LLM calls inside one Cortex invocation before forced `submit_mindstate`.

Caps are constructor kwargs on each agent class; sensible defaults but app-tunable.

## Implementation touchpoints (to be detailed by writing-plans)

- **`src/mindframe/agents.py`** — flesh out with three classes: `Initializer`, `Agent`, `Cortex`. Each takes an LLM-client dependency, the shared `Brain`, mode-specific kwargs (step cap, optional `domain_addendum`).
- **`src/mindframe/tools.py`** — define library-owned tool schemas: `set_goal`, `submit_mindstate`, `finish`. Brain tool schemas are already derivable from `brain.py`.
- **`src/mindframe/types.py`** — shared protocol for the LLM client interface (`call(system, messages, tools) -> (text, tool_uses)`); concrete implementation TBD in a follow-up spec.
- **`tests/test_agents.py`** — new. Unit tests per agent using a stubbed LLM client that returns scripted tool-use sequences. Cover: happy path, step-cap enforcement, terminal-tool dispatch, `domain_addendum` injection where applicable, Agent's tool surface excluding writes.

## Out of scope (explicitly deferred)
- **Harness** — the outer loop that orchestrates Initializer → Agent → Cortex → Agent → ... and calls `StateStore.save` each turn. Separate spec.
- **Context renderer** — module that turns `(goal, mindstate)` into the actual prompt string for Agent (including XML / section formatting). Separate spec.
- **Baseline ReAct** — conversation-history variant. Separate spec.
- **LLM client** — concrete Anthropic SDK wrapper, prompt caching, retry logic. Separate spec. Day-2 agents consume the interface only.
- **User input I/O for Initializer** — whether the library ships a CLI driver or leaves it entirely to the caller. Flag for the follow-up harness spec.
- **Trajectory logging** — duckdb/parquet analytics. Day 3+.

## Verification (after implementation)
- `MindState`, `StateStore`, `Brain` from Day 1 still work unchanged.
- Each of the three agent classes constructs with minimal args, instantiates the right tool list, and fails loudly if required kwargs are missing.
- Stubbed-LLM tests confirm each agent's happy-path flow produces the expected terminal tool call within step-cap bounds.
- `domain_addendum` appears in Initializer and Cortex prompts only — not Agent.
- Agent's tool surface contains no write/archive tools (verified by introspection in a test).
- `ruff` clean, `mypy --strict` clean, `pytest -q` green.
- Domain-leak grep still clean.
