# Three-Agent Prompts + Tool Surfaces — Day 2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Flesh out `Initializer`, `Agent`, and `Cortex` against an LLM client Protocol, with library-owned flow-control tools (`set_goal`, `submit_mindstate`, `finish`) and Brain-tool dispatch. All three agents land with unit tests that drive them via a stub LLM client. Harness, real LLM client, context renderer, and baseline ReAct are deferred to follow-up specs.

**Architecture:** Three classes in `src/mindframe/agents.py`, each driving its own Anthropic-style tool-use loop against an injected `LLMClient` Protocol. Each agent exposes a different tool surface: Initializer gets full Brain + `set_goal` + `submit_mindstate`; Agent gets read-only Brain + app-provided tools + `finish`; Cortex gets full Brain + `submit_mindstate`. LLM responses, tool calls, and Agent trajectories are captured as frozen dataclasses in `src/mindframe/types.py`. Library tool schemas and a Brain-tool dispatcher live in `src/mindframe/tools.py`. Tests in `tests/test_agents.py` drive each agent with a scripted `StubLLM` that returns pre-canned `LLMResponse` objects.

**Tech Stack:** Python 3.11, pydantic>=2 (already in), stdlib `dataclasses` / `typing.Protocol` / `re`. Dev: pytest, ruff, mypy. **No new dependencies.**

**Spec:** `docs/superpowers/specs/2026-04-19-three-agent-prompts-design.md`.

**Commit policy:** Per the approved plan, everything lands in one `Day 2: three-agent prompts + library tools` commit at the end. No intermediate commits.

---

## File structure (post-implementation)

```
MindFrame/
├── docs/superpowers/
│   ├── specs/2026-04-19-three-agent-prompts-design.md   (no change — already written)
│   └── plans/2026-04-19-three-agent-prompts-day2.md     (this file)
├── src/mindframe/
│   ├── __init__.py       (MODIFY: export Initializer, Agent, Cortex, AppTool, LLMClient, LLMResponse, ToolCall, AgentTurn, BrainReadRecord)
│   ├── types.py          (REWRITE: LLMClient Protocol, LLMResponse, ToolCall, AgentTurn, BrainReadRecord dataclasses)
│   ├── tools.py          (REWRITE: library tool schemas + Brain tool dispatcher)
│   ├── agents.py         (REWRITE: Initializer, Agent, Cortex classes + AppTool dataclass)
│   ├── state.py          (no change — Day 1)
│   ├── persistence.py    (no change — Day 1)
│   ├── brain.py          (no change — Day 1)
│   ├── context.py        (no change — stub)
│   ├── harness.py        (no change — stub)
│   ├── baselines.py      (no change — stub)
│   ├── logging.py        (no change — stub)
│   ├── llm.py            (no change — stub)
│   └── py.typed          (no change)
└── tests/
    ├── test_smoke.py     (no change — Day 1)
    ├── test_brain.py     (no change — Day 1)
    └── test_agents.py    (CREATE: StubLLM fixture + happy-path + step-cap + tool-surface tests for each agent)
```

---

## Task 1: `types.py` — LLM Protocol + shared dataclasses (TDD)

**Files:**
- Modify: `tests/test_agents.py` (create)
- Modify: `src/mindframe/types.py` (full rewrite)

- [ ] **Step 1: Create `tests/test_agents.py` with the first failing tests (imports + types).**

```python
"""Unit tests for Initializer / Agent / Cortex against a stub LLM client."""

from __future__ import annotations

from typing import Any

import pytest


def test_types_construct() -> None:
    from mindframe import (
        AgentTurn,
        BrainReadRecord,
        LLMResponse,
        ToolCall,
    )

    tc = ToolCall(id="t1", name="read_memory", arguments={"path": "a.md"})
    assert tc.id == "t1"
    assert tc.name == "read_memory"
    assert tc.arguments == {"path": "a.md"}

    resp = LLMResponse(text="hi", tool_calls=(tc,), stop_reason="tool_use")
    assert resp.text == "hi"
    assert resp.tool_calls == (tc,)
    assert resp.stop_reason == "tool_use"

    rec = BrainReadRecord(tool="read_memory", arguments={"path": "a.md"}, result="contents")
    turn = AgentTurn(
        reasoning="I will read the memory",
        brain_reads=(rec,),
        terminal_tool="finish",
        terminal_input={"summary": "done"},
        terminal_result="done",
    )
    assert turn.terminal_tool == "finish"
    assert turn.brain_reads == (rec,)


def test_llm_client_protocol_accepts_minimal_impl() -> None:
    from mindframe import LLMClient, LLMResponse

    class Minimal:
        def call(
            self,
            *,
            system: str,
            messages: list[dict[str, Any]],
            tools: list[dict[str, Any]],
        ) -> LLMResponse:
            return LLMResponse(text="", tool_calls=(), stop_reason="end_turn")

    client: LLMClient = Minimal()
    resp = client.call(system="x", messages=[], tools=[])
    assert resp.stop_reason == "end_turn"
```

- [ ] **Step 2: Run tests — expected ImportError for missing types.**

```bash
cd C:/Users/RjKim/Documents/MindFrame && uv run pytest tests/test_agents.py -q
```

Expected: `ImportError: cannot import name 'AgentTurn' from 'mindframe'` (or similar).

- [ ] **Step 3: Rewrite `src/mindframe/types.py` with the full contents below.**

```python
"""Shared types: LLM client Protocol, tool-call/response records, agent-turn trace."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class ToolCall:
    """A single tool invocation requested by the LLM.

    ``id`` is the provider-assigned id used to pair a tool call with its
    result in the message history. ``arguments`` is the parsed JSON input
    object the LLM chose for the call.
    """

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class LLMResponse:
    """The response from a single ``LLMClient.call`` invocation.

    ``text`` is the concatenation of any text content blocks in the
    assistant's response. ``tool_calls`` is the tuple of tool_use blocks
    the LLM emitted, in order. ``stop_reason`` mirrors the provider's
    stop reason (``"end_turn"``, ``"tool_use"``, ``"max_tokens"``, etc.)
    so callers can distinguish an LLM that finished its turn cleanly
    from one that was interrupted or still wanted to use tools.
    """

    text: str
    tool_calls: tuple[ToolCall, ...]
    stop_reason: str


class LLMClient(Protocol):
    """Protocol for the LLM backend the agents consume.

    Implementations are free to use any provider (the initial real
    implementation will target Anthropic); agents pass messages and tool
    schemas in Anthropic-native dict form and expect an ``LLMResponse``
    back.
    """

    def call(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse: ...


@dataclass(frozen=True)
class BrainReadRecord:
    """One Brain read the Agent performed during an action turn.

    Captured so that Cortex can see what the Agent consulted when
    deciding its terminal action — Cortex uses this to decide what is
    worth persisting into the Brain or folding into the next mindstate.
    """

    tool: str
    arguments: dict[str, Any]
    result: Any


@dataclass(frozen=True)
class AgentTurn:
    """The full trajectory of one Agent turn, handed to Cortex.

    ``reasoning`` is the concatenation of every text block the Agent
    emitted across its inner tool-use loop. ``brain_reads`` records the
    Brain reads Agent performed in order. ``terminal_tool``/
    ``terminal_input``/``terminal_result`` capture the app tool (or
    ``finish``) that ended the turn and the stringified result the
    harness got from dispatching it.
    """

    reasoning: str
    brain_reads: tuple[BrainReadRecord, ...]
    terminal_tool: str
    terminal_input: dict[str, Any]
    terminal_result: str
```

- [ ] **Step 4: Modify `src/mindframe/__init__.py` to export the new types.**

Replace the current contents with:

```python
"""mindframe: state-regeneration agent harness (domain-generic)."""

from mindframe.brain import Brain
from mindframe.persistence import StateStore
from mindframe.state import MindState
from mindframe.types import (
    AgentTurn,
    BrainReadRecord,
    LLMClient,
    LLMResponse,
    ToolCall,
)

__all__ = [
    "AgentTurn",
    "Brain",
    "BrainReadRecord",
    "LLMClient",
    "LLMResponse",
    "MindState",
    "StateStore",
    "ToolCall",
]
```

(Note: `Agent`, `Cortex`, `Initializer`, `AppTool` get added in Task 5's `__init__.py` update after `agents.py` is fleshed out.)

- [ ] **Step 5: Run the types tests — expect pass.**

```bash
cd C:/Users/RjKim/Documents/MindFrame && uv run pytest tests/test_agents.py::test_types_construct tests/test_agents.py::test_llm_client_protocol_accepts_minimal_impl -q
```

Expected: 2 passed.

---

## Task 2: `tools.py` — library tool schemas + Brain dispatcher (TDD)

**Files:**
- Modify: `tests/test_agents.py` (append)
- Modify: `src/mindframe/tools.py` (full rewrite)

- [ ] **Step 1: Append failing tests to `tests/test_agents.py`.**

Append these tests below the existing ones:

```python
def test_library_tool_schemas_valid() -> None:
    from mindframe.tools import FINISH_TOOL, SET_GOAL_TOOL, SUBMIT_MINDSTATE_TOOL

    for schema in (SET_GOAL_TOOL, SUBMIT_MINDSTATE_TOOL, FINISH_TOOL):
        assert "name" in schema
        assert "description" in schema
        assert "input_schema" in schema
        assert schema["input_schema"]["type"] == "object"
        assert set(schema["input_schema"]["required"]) <= set(
            schema["input_schema"]["properties"].keys()
        )

    assert SET_GOAL_TOOL["name"] == "set_goal"
    assert SUBMIT_MINDSTATE_TOOL["name"] == "submit_mindstate"
    assert FINISH_TOOL["name"] == "finish"


def test_brain_tool_surfaces_compose_correctly() -> None:
    from mindframe.tools import BRAIN_FULL_TOOLS, BRAIN_READ_ONLY_TOOLS

    read_names = {t["name"] for t in BRAIN_READ_ONLY_TOOLS}
    full_names = {t["name"] for t in BRAIN_FULL_TOOLS}

    assert read_names == {"read_memory", "list_memory", "grep_memory"}
    assert full_names == read_names | {"write_memory", "archive_memory"}


def test_dispatch_brain_tool_reads_and_writes(tmp_path: Any) -> None:
    from mindframe import Brain, ToolCall
    from mindframe.tools import dispatch_brain_tool

    brain = Brain(tmp_path / "brain")
    brain.write_memory("a.md", "hello")

    read = dispatch_brain_tool(brain, ToolCall(id="1", name="read_memory", arguments={"path": "a.md"}))
    assert read == "hello"

    listed = dispatch_brain_tool(brain, ToolCall(id="2", name="list_memory", arguments={}))
    assert "a.md" in listed

    write_result = dispatch_brain_tool(
        brain, ToolCall(id="3", name="write_memory", arguments={"path": "b.md", "body": "world"})
    )
    assert "b.md" in write_result
    assert brain.read_memory("b.md") == "world"

    grep_result = dispatch_brain_tool(
        brain, ToolCall(id="4", name="grep_memory", arguments={"pattern": "hello"})
    )
    assert "a.md" in grep_result

    archive_result = dispatch_brain_tool(
        brain,
        ToolCall(
            id="5",
            name="archive_memory",
            arguments={"path": "a.md", "justification": "obsolete"},
        ),
    )
    assert "a.md" in archive_result
    assert brain.list_memory() == ["b.md"]


def test_dispatch_brain_tool_rejects_unknown() -> None:
    from mindframe import Brain, ToolCall
    from mindframe.tools import dispatch_brain_tool
    from pathlib import Path

    brain = Brain(Path("."))  # won't be used; the error path short-circuits
    with pytest.raises(ValueError, match="Unknown Brain tool"):
        dispatch_brain_tool(brain, ToolCall(id="x", name="not_a_tool", arguments={}))
```

- [ ] **Step 2: Run tests to confirm failure.**

```bash
cd C:/Users/RjKim/Documents/MindFrame && uv run pytest tests/test_agents.py -q
```

Expected: ImportError on `mindframe.tools` symbols (the current `tools.py` is a one-line stub).

- [ ] **Step 3: Rewrite `src/mindframe/tools.py` with the full contents below.**

```python
"""Library-owned tool schemas and Brain-tool dispatch.

Defines the three flow-control tools the agent classes surface to the
LLM (`set_goal`, `submit_mindstate`, `finish`), plus Anthropic-format
tool schemas for the five Brain operations already implemented in
``brain.py``. Exposes two curated tool-surface tuples
(``BRAIN_READ_ONLY_TOOLS``, ``BRAIN_FULL_TOOLS``) and a
``dispatch_brain_tool`` helper the agent loops use to execute a Brain
``ToolCall`` against a ``Brain`` instance.
"""

from __future__ import annotations

from typing import Any

from mindframe.brain import Brain
from mindframe.types import ToolCall

# ------------------------------------------------------------------
# Flow-control tool schemas (library-owned)
# ------------------------------------------------------------------

SET_GOAL_TOOL: dict[str, Any] = {
    "name": "set_goal",
    "description": (
        "Pin the agent's goal after alignment with the human user. Call exactly once "
        "during the alignment conversation, before submit_mindstate."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "goal": {
                "type": "string",
                "description": "The agreed goal, stated as a single quantifiable objective.",
            },
        },
        "required": ["goal"],
    },
}

SUBMIT_MINDSTATE_TOOL: dict[str, Any] = {
    "name": "submit_mindstate",
    "description": (
        "Terminal action. Commit the new mindstate (free-form text the agent's future "
        "self will read). Ends the current reflective or alignment turn."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "mindstate": {"type": "string", "description": "The full mindstate to commit."},
        },
        "required": ["mindstate"],
    },
}

FINISH_TOOL: dict[str, Any] = {
    "name": "finish",
    "description": (
        "Terminal action. Signal that the goal is achieved. Ends the action turn and "
        "stops the outer loop."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "summary": {"type": "string", "description": "Brief summary of the outcome."},
        },
        "required": ["summary"],
    },
}

# ------------------------------------------------------------------
# Brain tool schemas
# ------------------------------------------------------------------

READ_MEMORY_TOOL: dict[str, Any] = {
    "name": "read_memory",
    "description": (
        "Read a Brain memory file by path (relative to Brain root, forward slashes). "
        "Returns the full UTF-8 contents."
    ),
    "input_schema": {
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": ["path"],
    },
}

LIST_MEMORY_TOOL: dict[str, Any] = {
    "name": "list_memory",
    "description": (
        "List Brain memory files matching a glob (default '**/*.md'). Files under "
        "_archive/ are always excluded."
    ),
    "input_schema": {
        "type": "object",
        "properties": {"glob": {"type": "string", "default": "**/*.md"}},
        "required": [],
    },
}

GREP_MEMORY_TOOL: dict[str, Any] = {
    "name": "grep_memory",
    "description": (
        "Search Brain memory for a regex pattern across files matching a glob. "
        "Returns matching `path:line_no: line` triples joined with newlines."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "pattern": {"type": "string"},
            "glob": {"type": "string", "default": "**/*.md"},
        },
        "required": ["pattern"],
    },
}

WRITE_MEMORY_TOOL: dict[str, Any] = {
    "name": "write_memory",
    "description": (
        "Create or overwrite a Brain memory file at `path` with `body`. Paths must be "
        "relative; absolute paths or '..' escapes are rejected."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "body": {"type": "string"},
        },
        "required": ["path", "body"],
    },
}

ARCHIVE_MEMORY_TOOL: dict[str, Any] = {
    "name": "archive_memory",
    "description": (
        "Archive a Brain memory file, moving it under _archive/ with an auto-injected "
        "YAML frontmatter recording the justification."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "justification": {"type": "string"},
        },
        "required": ["path", "justification"],
    },
}

BRAIN_READ_ONLY_TOOLS: list[dict[str, Any]] = [
    READ_MEMORY_TOOL,
    LIST_MEMORY_TOOL,
    GREP_MEMORY_TOOL,
]

BRAIN_FULL_TOOLS: list[dict[str, Any]] = BRAIN_READ_ONLY_TOOLS + [
    WRITE_MEMORY_TOOL,
    ARCHIVE_MEMORY_TOOL,
]

# ------------------------------------------------------------------
# Dispatch helper
# ------------------------------------------------------------------

def dispatch_brain_tool(brain: Brain, tool_call: ToolCall) -> str:
    """Execute a Brain tool call and return its stringified result.

    Raises ``ValueError`` for unknown tool names; underlying ``Brain``
    exceptions (``ValueError`` for path violations, ``FileNotFoundError``
    for missing files) propagate unchanged so agent loops can surface
    them as tool errors.
    """
    name = tool_call.name
    args = tool_call.arguments
    if name == "read_memory":
        return brain.read_memory(args["path"])
    if name == "list_memory":
        paths = brain.list_memory(args.get("glob", "**/*.md"))
        return "\n".join(paths)
    if name == "grep_memory":
        matches = brain.grep_memory(args["pattern"], args.get("glob", "**/*.md"))
        return "\n".join(f"{p}:{n}: {line}" for p, n, line in matches)
    if name == "write_memory":
        brain.write_memory(args["path"], args["body"])
        return f"Wrote {args['path']}"
    if name == "archive_memory":
        brain.archive_memory(args["path"], args["justification"])
        return f"Archived {args['path']}"
    raise ValueError(f"Unknown Brain tool: {name!r}")
```

- [ ] **Step 4: Run the tools tests — expect pass.**

```bash
cd C:/Users/RjKim/Documents/MindFrame && uv run pytest tests/test_agents.py -q
```

Expected: 6 passed (2 from Task 1 + 4 new).

---

## Task 3: `StubLLM` test fixture (TDD)

**Files:**
- Modify: `tests/test_agents.py` (append)

The three agent tests (Tasks 4-6) all drive agents via a stub LLM that returns scripted responses in order. Define it once up front.

- [ ] **Step 1: Append `StubLLM` + first tests to `tests/test_agents.py`.**

Append below the previous tests:

```python
from dataclasses import dataclass


@dataclass
class StubLLM:
    """Scripted LLM client for unit tests. Returns queued responses in order."""

    responses: list["LLMResponse"]
    calls: list[dict[str, Any]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.calls is None:
            self.calls = []

    def call(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> "LLMResponse":
        self.calls.append({"system": system, "messages": messages, "tools": tools})
        if not self.responses:
            raise AssertionError("StubLLM ran out of scripted responses")
        return self.responses.pop(0)


def test_stub_llm_returns_responses_in_order() -> None:
    from mindframe import LLMResponse, ToolCall

    r1 = LLMResponse(text="first", tool_calls=(), stop_reason="end_turn")
    r2 = LLMResponse(
        text="",
        tool_calls=(ToolCall(id="t", name="finish", arguments={"summary": "done"}),),
        stop_reason="tool_use",
    )
    stub = StubLLM(responses=[r1, r2])

    assert stub.call(system="s", messages=[], tools=[]) is r1
    assert stub.call(system="s", messages=[], tools=[]) is r2
    assert len(stub.calls) == 2
    assert stub.calls[0]["system"] == "s"


def test_stub_llm_raises_when_exhausted() -> None:
    stub = StubLLM(responses=[])
    with pytest.raises(AssertionError, match="ran out of scripted responses"):
        stub.call(system="", messages=[], tools=[])
```

Also add the `LLMResponse` import at the top of the test file (merge with prior imports):

```python
# Ensure this import exists near the top of tests/test_agents.py:
from mindframe import LLMResponse
```

- [ ] **Step 2: Run tests — expect pass (StubLLM has no external deps).**

```bash
cd C:/Users/RjKim/Documents/MindFrame && uv run pytest tests/test_agents.py -q
```

Expected: 8 passed (6 + 2).

---

## Task 4: `Cortex` (TDD)

**Files:**
- Modify: `tests/test_agents.py` (append Cortex tests)
- Modify: `src/mindframe/agents.py` (replace stub; add `Cortex` + helpers)

### Task 4a: Failing Cortex tests

- [ ] **Step 1: Append Cortex tests to `tests/test_agents.py`.**

```python
# ------------------------------------------------------------------
# Cortex
# ------------------------------------------------------------------


def _agent_turn_stub() -> "AgentTurn":
    from mindframe import AgentTurn, BrainReadRecord

    return AgentTurn(
        reasoning="I considered X and decided to call foo",
        brain_reads=(
            BrainReadRecord(tool="list_memory", arguments={}, result="how_to/a.md"),
        ),
        terminal_tool="foo",
        terminal_input={"arg": 1},
        terminal_result="foo-result",
    )


def test_cortex_happy_path(tmp_path: Any) -> None:
    from mindframe import Brain, LLMResponse, MindState, ToolCall
    from mindframe.agents import Cortex

    brain = Brain(tmp_path / "brain")
    stub = StubLLM(
        responses=[
            LLMResponse(
                text="Synthesizing...",
                tool_calls=(
                    ToolCall(
                        id="m1",
                        name="submit_mindstate",
                        arguments={"mindstate": "turn 1 done; watching for Y"},
                    ),
                ),
                stop_reason="tool_use",
            )
        ]
    )
    cortex = Cortex(llm=stub, brain=brain)

    prior = MindState(goal="g", mindstate="prior")
    new_state = cortex.run(prior, _agent_turn_stub())

    assert new_state.goal == "g"  # goal is preserved
    assert new_state.mindstate == "turn 1 done; watching for Y"
    assert len(stub.calls) == 1


def test_cortex_uses_brain_then_terminates(tmp_path: Any) -> None:
    from mindframe import Brain, LLMResponse, MindState, ToolCall
    from mindframe.agents import Cortex

    brain = Brain(tmp_path / "brain")
    brain.write_memory("how_to/x.md", "# how to x\n\nbody")

    stub = StubLLM(
        responses=[
            LLMResponse(
                text="",
                tool_calls=(
                    ToolCall(id="r1", name="read_memory", arguments={"path": "how_to/x.md"}),
                ),
                stop_reason="tool_use",
            ),
            LLMResponse(
                text="",
                tool_calls=(
                    ToolCall(
                        id="w1",
                        name="write_memory",
                        arguments={"path": "notes/x.md", "body": "note"},
                    ),
                ),
                stop_reason="tool_use",
            ),
            LLMResponse(
                text="",
                tool_calls=(
                    ToolCall(
                        id="m1",
                        name="submit_mindstate",
                        arguments={"mindstate": "see notes/x.md"},
                    ),
                ),
                stop_reason="tool_use",
            ),
        ]
    )
    cortex = Cortex(llm=stub, brain=brain)
    new_state = cortex.run(MindState(goal="g", mindstate=""), _agent_turn_stub())

    assert new_state.mindstate == "see notes/x.md"
    assert brain.read_memory("notes/x.md") == "note"
    assert len(stub.calls) == 3


def test_cortex_respects_step_cap(tmp_path: Any) -> None:
    from mindframe import Brain, LLMResponse, MindState, ToolCall
    from mindframe.agents import Cortex

    brain = Brain(tmp_path / "brain")
    brain.write_memory("a.md", "x")
    # LLM keeps calling read_memory forever; never submits.
    looping = LLMResponse(
        text="",
        tool_calls=(ToolCall(id="r", name="read_memory", arguments={"path": "a.md"}),),
        stop_reason="tool_use",
    )
    stub = StubLLM(responses=[looping, looping, looping])
    cortex = Cortex(llm=stub, brain=brain, max_steps=3)

    with pytest.raises(RuntimeError, match="max_steps=3"):
        cortex.run(MindState(goal="g", mindstate=""), _agent_turn_stub())


def test_cortex_rejects_no_tool_calls(tmp_path: Any) -> None:
    from mindframe import Brain, LLMResponse, MindState
    from mindframe.agents import Cortex

    brain = Brain(tmp_path / "brain")
    stub = StubLLM(
        responses=[LLMResponse(text="I'm thinking", tool_calls=(), stop_reason="end_turn")]
    )
    cortex = Cortex(llm=stub, brain=brain)

    with pytest.raises(RuntimeError, match="did not terminate"):
        cortex.run(MindState(goal="g", mindstate=""), _agent_turn_stub())


def test_cortex_system_prompt_includes_domain_addendum(tmp_path: Any) -> None:
    from mindframe import Brain, LLMResponse, MindState, ToolCall
    from mindframe.agents import Cortex

    brain = Brain(tmp_path / "brain")
    stub = StubLLM(
        responses=[
            LLMResponse(
                text="",
                tool_calls=(
                    ToolCall(id="m", name="submit_mindstate", arguments={"mindstate": "x"}),
                ),
                stop_reason="tool_use",
            )
        ]
    )
    cortex = Cortex(llm=stub, brain=brain, domain_addendum="DOMAIN_X_MARKER")
    cortex.run(MindState(goal="g", mindstate=""), _agent_turn_stub())

    assert "DOMAIN_X_MARKER" in stub.calls[0]["system"]


def test_cortex_tool_surface_is_full_brain_plus_submit(tmp_path: Any) -> None:
    from mindframe import Brain, LLMResponse, MindState, ToolCall
    from mindframe.agents import Cortex

    brain = Brain(tmp_path / "brain")
    stub = StubLLM(
        responses=[
            LLMResponse(
                text="",
                tool_calls=(
                    ToolCall(id="m", name="submit_mindstate", arguments={"mindstate": "x"}),
                ),
                stop_reason="tool_use",
            )
        ]
    )
    cortex = Cortex(llm=stub, brain=brain)
    cortex.run(MindState(goal="g", mindstate=""), _agent_turn_stub())

    tool_names = {t["name"] for t in stub.calls[0]["tools"]}
    assert tool_names == {
        "read_memory",
        "list_memory",
        "grep_memory",
        "write_memory",
        "archive_memory",
        "submit_mindstate",
    }
```

- [ ] **Step 2: Run tests — expect failure (Cortex doesn't exist yet).**

```bash
cd C:/Users/RjKim/Documents/MindFrame && uv run pytest tests/test_agents.py -q
```

Expected: `ImportError` for `Cortex` or `cannot import name 'Cortex' from 'mindframe.agents'`.

### Task 4b: Implement `Cortex`

- [ ] **Step 3: Rewrite `src/mindframe/agents.py` (first pass — `Cortex` + shared helpers).**

Full replacement:

```python
"""Initializer, Agent, Cortex — the three LLM-backed agent classes."""

from __future__ import annotations

from typing import Any, Callable

from mindframe.brain import Brain
from mindframe.state import MindState
from mindframe.tools import (
    BRAIN_FULL_TOOLS,
    BRAIN_READ_ONLY_TOOLS,
    FINISH_TOOL,
    SET_GOAL_TOOL,
    SUBMIT_MINDSTATE_TOOL,
    dispatch_brain_tool,
)
from mindframe.types import (
    AgentTurn,
    BrainReadRecord,
    LLMClient,
    LLMResponse,
    ToolCall,
)

# ------------------------------------------------------------------
# Shared helpers
# ------------------------------------------------------------------


def _response_as_blocks(response: LLMResponse) -> list[dict[str, Any]]:
    """Convert an ``LLMResponse`` into Anthropic-format content blocks.

    The returned list is what the assistant message carried in the
    conversation history so that the next LLM call sees the prior
    tool_use blocks and can be fed matching tool_result blocks.
    """
    blocks: list[dict[str, Any]] = []
    if response.text:
        blocks.append({"type": "text", "text": response.text})
    for tc in response.tool_calls:
        blocks.append(
            {
                "type": "tool_use",
                "id": tc.id,
                "name": tc.name,
                "input": tc.arguments,
            }
        )
    return blocks


def _find_tool_call(
    calls: tuple[ToolCall, ...], name: str
) -> ToolCall | None:
    """Return the first ``ToolCall`` with the given name, or ``None``."""
    return next((c for c in calls if c.name == name), None)


# ------------------------------------------------------------------
# Cortex — reflective mode
# ------------------------------------------------------------------


_CORTEX_BASE_PROMPT = """\
You are a long-running agent with two cognitive modes. In action mode you \
choose tool calls that move you toward your goal; in reflective mode you \
rewrite your mindstate so your future self stays coherent across turns. \
Right now you are in reflective mode. You do not accumulate conversation \
history — your mindstate is your sole persistent working memory. Update it \
based on what just happened.

Your inputs this turn: your goal (pinned at run start), your prior \
mindstate (what you wrote last turn), and your own turn just completed \
(your reasoning, any brain reads, and the terminal tool call + its \
result). Your Brain is available via tools.

Your Brain is your long-term memory. Consult it with read_memory, \
list_memory, grep_memory. Persist durable insights with write_memory. \
When a prior memory is wrong or superseded, use archive_memory with a \
short justification — nothing is ever truly lost, just moved out of live \
thinking. Your mindstate should not restate what's already in your Brain \
— reference by path instead.

Call submit_mindstate(mindstate: str) exactly once to commit your new \
state of mind.

Avoid: accumulating instead of synthesizing; copying raw tool output into \
the mindstate; restating the goal (it is pinned separately); dropping \
critical context that is still load-bearing; writing an ambiguous \
mindstate — state clearly what you should do next and what you are \
watching for."""


class Cortex:
    """Reflective-mode agent: regenerates the mindstate each turn.

    Given the prior ``MindState`` and the ``AgentTurn`` that just
    executed, Cortex runs a tool-use loop over the Brain and terminates
    by calling ``submit_mindstate`` with the new mindstate string.
    """

    def __init__(
        self,
        *,
        llm: LLMClient,
        brain: Brain,
        domain_addendum: str = "",
        max_steps: int = 15,
    ) -> None:
        self._llm = llm
        self._brain = brain
        self._domain_addendum = domain_addendum
        self._max_steps = max_steps

    def run(self, prior_state: MindState, agent_turn: AgentTurn) -> MindState:
        """Regenerate the mindstate. Returns a new ``MindState`` with the same goal."""
        system = self._system_prompt()
        tools = list(BRAIN_FULL_TOOLS) + [SUBMIT_MINDSTATE_TOOL]
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": self._format_turn(prior_state, agent_turn)}
        ]

        for _ in range(self._max_steps):
            response = self._llm.call(system=system, messages=messages, tools=tools)
            messages.append({"role": "assistant", "content": _response_as_blocks(response)})

            submit = _find_tool_call(response.tool_calls, "submit_mindstate")
            if submit is not None:
                new_mindstate = submit.arguments.get("mindstate")
                if not isinstance(new_mindstate, str):
                    raise RuntimeError(
                        "Cortex called submit_mindstate without a string mindstate argument"
                    )
                return MindState(goal=prior_state.goal, mindstate=new_mindstate)

            if not response.tool_calls:
                raise RuntimeError(
                    "Cortex produced no tool calls and did not terminate via submit_mindstate"
                )

            messages.append(
                {"role": "user", "content": self._run_brain_tools(response.tool_calls)}
            )

        raise RuntimeError(
            f"Cortex exceeded max_steps={self._max_steps} without submit_mindstate"
        )

    def _system_prompt(self) -> str:
        if self._domain_addendum:
            return f"{_CORTEX_BASE_PROMPT}\n\n{self._domain_addendum}"
        return _CORTEX_BASE_PROMPT

    def _format_turn(self, prior: MindState, turn: AgentTurn) -> str:
        brain_reads = (
            "\n".join(
                f"- {r.tool}({r.arguments}) -> {r.result!r}" for r in turn.brain_reads
            )
            or "(no brain reads)"
        )
        return (
            f"<goal>{prior.goal}</goal>\n\n"
            f"<prior_mindstate>\n{prior.mindstate}\n</prior_mindstate>\n\n"
            f"<agent_reasoning>\n{turn.reasoning}\n</agent_reasoning>\n\n"
            f"<brain_reads>\n{brain_reads}\n</brain_reads>\n\n"
            f"<terminal_action>\n"
            f"tool: {turn.terminal_tool}\n"
            f"input: {turn.terminal_input}\n"
            f"result: {turn.terminal_result}\n"
            f"</terminal_action>\n\n"
            f"Write the new mindstate now. Call submit_mindstate when ready."
        )

    def _run_brain_tools(
        self, calls: tuple[ToolCall, ...]
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for tc in calls:
            try:
                output = dispatch_brain_tool(self._brain, tc)
                results.append(
                    {"type": "tool_result", "tool_use_id": tc.id, "content": output}
                )
            except Exception as exc:
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tc.id,
                        "content": f"Error: {exc}",
                        "is_error": True,
                    }
                )
        return results
```

- [ ] **Step 4: Run Cortex tests — expect pass.**

```bash
cd C:/Users/RjKim/Documents/MindFrame && uv run pytest tests/test_agents.py -q
```

Expected: 14 passed (8 + 6 Cortex).

---

## Task 5: `Agent` + `AppTool` (TDD)

**Files:**
- Modify: `tests/test_agents.py` (append Agent tests)
- Modify: `src/mindframe/agents.py` (append Agent class and AppTool dataclass)
- Modify: `src/mindframe/__init__.py` (export Agent, AppTool, Cortex)

### Task 5a: Failing Agent tests

- [ ] **Step 1: Append Agent tests to `tests/test_agents.py`.**

```python
# ------------------------------------------------------------------
# Agent
# ------------------------------------------------------------------


def _echo_tool():
    from mindframe.agents import AppTool

    def handler(args: dict[str, Any]) -> str:
        return f"echoed: {args.get('text', '')}"

    schema = {
        "name": "echo",
        "description": "Echo text back.",
        "input_schema": {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
    }
    return AppTool(schema=schema, handler=handler)


def test_agent_finish_path(tmp_path: Any) -> None:
    from mindframe import Brain, LLMResponse, MindState, ToolCall
    from mindframe.agents import Agent

    brain = Brain(tmp_path / "brain")
    stub = StubLLM(
        responses=[
            LLMResponse(
                text="goal achieved",
                tool_calls=(
                    ToolCall(id="f", name="finish", arguments={"summary": "all done"}),
                ),
                stop_reason="tool_use",
            )
        ]
    )
    agent = Agent(llm=stub, brain=brain, app_tools=[_echo_tool()])
    turn = agent.run(MindState(goal="g", mindstate="plan"))

    assert turn.terminal_tool == "finish"
    assert turn.terminal_input == {"summary": "all done"}
    assert turn.terminal_result == "all done"
    assert turn.reasoning == "goal achieved"
    assert turn.brain_reads == ()


def test_agent_app_tool_dispatch(tmp_path: Any) -> None:
    from mindframe import Brain, LLMResponse, MindState, ToolCall
    from mindframe.agents import Agent

    brain = Brain(tmp_path / "brain")
    stub = StubLLM(
        responses=[
            LLMResponse(
                text="calling echo",
                tool_calls=(
                    ToolCall(id="e", name="echo", arguments={"text": "hi"}),
                ),
                stop_reason="tool_use",
            )
        ]
    )
    agent = Agent(llm=stub, brain=brain, app_tools=[_echo_tool()])
    turn = agent.run(MindState(goal="g", mindstate=""))

    assert turn.terminal_tool == "echo"
    assert turn.terminal_input == {"text": "hi"}
    assert turn.terminal_result == "echoed: hi"


def test_agent_brain_reads_recorded(tmp_path: Any) -> None:
    from mindframe import Brain, LLMResponse, MindState, ToolCall
    from mindframe.agents import Agent

    brain = Brain(tmp_path / "brain")
    brain.write_memory("notes/plan.md", "step 1: echo")

    stub = StubLLM(
        responses=[
            LLMResponse(
                text="check the plan",
                tool_calls=(
                    ToolCall(id="r", name="read_memory", arguments={"path": "notes/plan.md"}),
                ),
                stop_reason="tool_use",
            ),
            LLMResponse(
                text="now echo",
                tool_calls=(
                    ToolCall(id="e", name="echo", arguments={"text": "hi"}),
                ),
                stop_reason="tool_use",
            ),
        ]
    )
    agent = Agent(llm=stub, brain=brain, app_tools=[_echo_tool()])
    turn = agent.run(MindState(goal="g", mindstate=""))

    assert len(turn.brain_reads) == 1
    assert turn.brain_reads[0].tool == "read_memory"
    assert turn.brain_reads[0].arguments == {"path": "notes/plan.md"}
    assert turn.brain_reads[0].result == "step 1: echo"
    assert "check the plan" in turn.reasoning
    assert "now echo" in turn.reasoning


def test_agent_tool_surface_excludes_brain_writes(tmp_path: Any) -> None:
    from mindframe import Brain, LLMResponse, MindState, ToolCall
    from mindframe.agents import Agent

    brain = Brain(tmp_path / "brain")
    stub = StubLLM(
        responses=[
            LLMResponse(
                text="",
                tool_calls=(
                    ToolCall(id="f", name="finish", arguments={"summary": ""}),
                ),
                stop_reason="tool_use",
            )
        ]
    )
    agent = Agent(llm=stub, brain=brain, app_tools=[_echo_tool()])
    agent.run(MindState(goal="g", mindstate=""))

    tool_names = {t["name"] for t in stub.calls[0]["tools"]}
    assert "write_memory" not in tool_names
    assert "archive_memory" not in tool_names
    # But read tools + echo + finish must be there
    assert {"read_memory", "list_memory", "grep_memory", "echo", "finish"} <= tool_names


def test_agent_rejects_write_attempt(tmp_path: Any) -> None:
    """If the LLM tries to call a write tool despite it not being offered,
    the Agent returns a tool_result error and keeps looping."""
    from mindframe import Brain, LLMResponse, MindState, ToolCall
    from mindframe.agents import Agent

    brain = Brain(tmp_path / "brain")
    stub = StubLLM(
        responses=[
            LLMResponse(
                text="",
                tool_calls=(
                    ToolCall(id="w", name="write_memory", arguments={"path": "x", "body": ""}),
                ),
                stop_reason="tool_use",
            ),
            LLMResponse(
                text="",
                tool_calls=(
                    ToolCall(id="f", name="finish", arguments={"summary": "ok"}),
                ),
                stop_reason="tool_use",
            ),
        ]
    )
    agent = Agent(llm=stub, brain=brain, app_tools=[_echo_tool()])
    turn = agent.run(MindState(goal="g", mindstate=""))
    assert turn.terminal_tool == "finish"


def test_agent_respects_step_cap(tmp_path: Any) -> None:
    from mindframe import Brain, LLMResponse, MindState, ToolCall
    from mindframe.agents import Agent

    brain = Brain(tmp_path / "brain")
    brain.write_memory("x.md", "x")
    looping = LLMResponse(
        text="",
        tool_calls=(ToolCall(id="r", name="read_memory", arguments={"path": "x.md"}),),
        stop_reason="tool_use",
    )
    stub = StubLLM(responses=[looping, looping, looping])
    agent = Agent(llm=stub, brain=brain, app_tools=[_echo_tool()], max_steps=3)

    with pytest.raises(RuntimeError, match="max_steps=3"):
        agent.run(MindState(goal="g", mindstate=""))


def test_agent_has_no_domain_addendum_kwarg() -> None:
    """Agent's library prompt is fixed; domain context reaches Agent only via the mindstate."""
    from mindframe.agents import Agent
    import inspect

    sig = inspect.signature(Agent.__init__)
    assert "domain_addendum" not in sig.parameters
```

- [ ] **Step 2: Run tests — expect failure (Agent, AppTool not defined).**

```bash
cd C:/Users/RjKim/Documents/MindFrame && uv run pytest tests/test_agents.py -q
```

Expected: ImportError for `Agent` / `AppTool`.

### Task 5b: Implement `Agent` + `AppTool`

- [ ] **Step 3: Append to `src/mindframe/agents.py`.**

Append at the end of the file (after the `Cortex` class):

```python
# ------------------------------------------------------------------
# Agent — action mode
# ------------------------------------------------------------------


from dataclasses import dataclass


@dataclass(frozen=True)
class AppTool:
    """An application-provided tool exposed to the Agent.

    ``schema`` is the Anthropic-format tool schema the LLM sees;
    ``handler`` is the Python callable that executes the tool given its
    arguments and returns a stringified result that will be recorded as
    the terminal result of the Agent turn.
    """

    schema: dict[str, Any]
    handler: Callable[[dict[str, Any]], str]


_AGENT_BASE_PROMPT = """\
You are a long-running agent with two cognitive modes. Right now you are \
in action mode: pick the single next tool call that makes progress toward \
your goal. You do not accumulate conversation history across turns; the \
mindstate below is your working memory for this moment.

You see your goal, your current mindstate, and the tools available to \
you — tools that let you act on the outside world, tools that let you \
consult your Brain (read-only here), and a finish tool for when the goal \
is achieved.

You can consult your Brain via read_memory, list_memory, grep_memory. \
Don't try to write to the Brain in action mode — memory curation happens \
in reflective mode on your next turn. If you want to remember something, \
say so in your reasoning text; your reflective self will see it and \
decide what to persist.

End your turn with either an app tool call or finish(summary). Brief \
reasoning before the terminal tool call is expected — it surfaces intent \
for reflective mode.

Avoid: re-planning from scratch every turn; ignoring the mindstate; \
trying to curate Brain here; calling finish when uncertain; batching \
multiple app tools — one terminal action per turn."""


class Agent:
    """Action-mode agent: picks the next tool call given a mindstate.

    Runs a tool-use loop over app-provided tools plus Brain read tools.
    Terminates by calling an app tool or ``finish``. Brain writes and
    archives are never offered; if the LLM attempts one, a tool_result
    error is returned and the loop continues.
    """

    _READ_TOOL_NAMES = frozenset({"read_memory", "list_memory", "grep_memory"})

    def __init__(
        self,
        *,
        llm: LLMClient,
        brain: Brain,
        app_tools: list[AppTool],
        max_steps: int = 10,
    ) -> None:
        self._llm = llm
        self._brain = brain
        self._app_tools = list(app_tools)
        self._max_steps = max_steps
        self._app_tool_names = {t.schema["name"] for t in self._app_tools}

    def run(self, state: MindState) -> AgentTurn:
        """One Agent turn. Returns the full trajectory including terminal dispatch."""
        tools = [t.schema for t in self._app_tools] + list(BRAIN_READ_ONLY_TOOLS) + [FINISH_TOOL]
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": self._format_state(state)}
        ]
        reasoning_parts: list[str] = []
        brain_reads: list[BrainReadRecord] = []

        for _ in range(self._max_steps):
            response = self._llm.call(system=_AGENT_BASE_PROMPT, messages=messages, tools=tools)
            if response.text:
                reasoning_parts.append(response.text)
            messages.append({"role": "assistant", "content": _response_as_blocks(response)})

            if not response.tool_calls:
                raise RuntimeError(
                    "Agent produced no tool calls and did not terminate via finish or app tool"
                )

            # Check for terminal tools first (finish or app tool).
            for tc in response.tool_calls:
                if tc.name == "finish":
                    summary = str(tc.arguments.get("summary", ""))
                    return AgentTurn(
                        reasoning="\n".join(reasoning_parts),
                        brain_reads=tuple(brain_reads),
                        terminal_tool="finish",
                        terminal_input=dict(tc.arguments),
                        terminal_result=summary,
                    )
                if tc.name in self._app_tool_names:
                    handler = self._handler_for(tc.name)
                    output = str(handler(dict(tc.arguments)))
                    return AgentTurn(
                        reasoning="\n".join(reasoning_parts),
                        brain_reads=tuple(brain_reads),
                        terminal_tool=tc.name,
                        terminal_input=dict(tc.arguments),
                        terminal_result=output,
                    )

            # No terminal tool in this response — dispatch Brain reads (or error for writes).
            tool_results: list[dict[str, Any]] = []
            for tc in response.tool_calls:
                if tc.name not in self._READ_TOOL_NAMES:
                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": tc.id,
                            "content": (
                                f"Error: tool {tc.name!r} is not available in action mode; "
                                "writes are reflective-mode only"
                            ),
                            "is_error": True,
                        }
                    )
                    continue
                try:
                    output = dispatch_brain_tool(self._brain, tc)
                    brain_reads.append(
                        BrainReadRecord(
                            tool=tc.name, arguments=dict(tc.arguments), result=output
                        )
                    )
                    tool_results.append(
                        {"type": "tool_result", "tool_use_id": tc.id, "content": output}
                    )
                except Exception as exc:
                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": tc.id,
                            "content": f"Error: {exc}",
                            "is_error": True,
                        }
                    )
            messages.append({"role": "user", "content": tool_results})

        raise RuntimeError(
            f"Agent exceeded max_steps={self._max_steps} without calling a terminal tool"
        )

    def _format_state(self, state: MindState) -> str:
        return (
            f"<goal>{state.goal}</goal>\n\n"
            f"<mindstate>\n{state.mindstate}\n</mindstate>\n\n"
            f"Pick your next action now."
        )

    def _handler_for(self, name: str) -> Callable[[dict[str, Any]], str]:
        for t in self._app_tools:
            if t.schema["name"] == name:
                return t.handler
        raise KeyError(f"No handler for app tool {name!r}")
```

**Note on import placement:** The `from dataclasses import dataclass` import is added mid-file in the block above to keep this task's diff self-contained. When you finish this task and before moving to Task 6, **move** that `from dataclasses import dataclass` statement up to the top-of-file imports block (right after `from typing import Any, Callable`). This is a small cleanup — no behavior change.

- [ ] **Step 4: Move the `dataclasses` import to the top of the file.**

At the top of `src/mindframe/agents.py`, replace:

```python
from typing import Any, Callable
```

with:

```python
from dataclasses import dataclass
from typing import Any, Callable
```

and delete the mid-file `from dataclasses import dataclass` line you added in Step 3.

- [ ] **Step 5: Update `src/mindframe/__init__.py` to export `Agent`, `AppTool`, `Cortex`.**

Replace the existing `__init__.py` with:

```python
"""mindframe: state-regeneration agent harness (domain-generic)."""

from mindframe.agents import Agent, AppTool, Cortex
from mindframe.brain import Brain
from mindframe.persistence import StateStore
from mindframe.state import MindState
from mindframe.types import (
    AgentTurn,
    BrainReadRecord,
    LLMClient,
    LLMResponse,
    ToolCall,
)

__all__ = [
    "Agent",
    "AgentTurn",
    "AppTool",
    "Brain",
    "BrainReadRecord",
    "Cortex",
    "LLMClient",
    "LLMResponse",
    "MindState",
    "StateStore",
    "ToolCall",
]
```

- [ ] **Step 6: Run all tests — expect pass.**

```bash
cd C:/Users/RjKim/Documents/MindFrame && uv run pytest tests/test_agents.py -q
```

Expected: 21 passed (14 + 7 Agent).

---

## Task 6: `Initializer` (TDD)

**Files:**
- Modify: `tests/test_agents.py` (append Initializer tests)
- Modify: `src/mindframe/agents.py` (append `Initializer` class)
- Modify: `src/mindframe/__init__.py` (add `Initializer` export)

### Task 6a: Failing Initializer tests

- [ ] **Step 1: Append Initializer tests to `tests/test_agents.py`.**

```python
# ------------------------------------------------------------------
# Initializer
# ------------------------------------------------------------------


def _scripted_user(replies: list[str]) -> Callable[[str], str]:
    """Return a user_input callable that yields scripted replies in order."""
    from typing import Callable

    iter_replies = iter(replies)

    def _input(_assistant_message: str) -> str:
        try:
            return next(iter_replies)
        except StopIteration as exc:
            raise AssertionError("user_input exhausted scripted replies") from exc

    return _input


def test_initializer_happy_path(tmp_path: Any) -> None:
    from mindframe import Brain, LLMResponse, ToolCall
    from mindframe.agents import Initializer

    brain = Brain(tmp_path / "brain")
    stub = StubLLM(
        responses=[
            LLMResponse(
                text="What's your goal?",
                tool_calls=(),
                stop_reason="end_turn",
            ),
            LLMResponse(
                text="",
                tool_calls=(
                    ToolCall(id="g", name="set_goal", arguments={"goal": "solve X"}),
                ),
                stop_reason="tool_use",
            ),
            LLMResponse(
                text="",
                tool_calls=(
                    ToolCall(
                        id="m",
                        name="submit_mindstate",
                        arguments={"mindstate": "ready to begin solving X"},
                    ),
                ),
                stop_reason="tool_use",
            ),
        ]
    )
    user = _scripted_user(["solve X"])

    init = Initializer(llm=stub, brain=brain, user_input=user)
    state = init.run(opening_message="hi")

    assert state.goal == "solve X"
    assert state.mindstate == "ready to begin solving X"


def test_initializer_errors_if_submit_without_set_goal(tmp_path: Any) -> None:
    from mindframe import Brain, LLMResponse, ToolCall
    from mindframe.agents import Initializer

    brain = Brain(tmp_path / "brain")
    stub = StubLLM(
        responses=[
            LLMResponse(
                text="",
                tool_calls=(
                    ToolCall(
                        id="m",
                        name="submit_mindstate",
                        arguments={"mindstate": "jumping ahead"},
                    ),
                ),
                stop_reason="tool_use",
            )
        ]
    )
    user = _scripted_user([])
    init = Initializer(llm=stub, brain=brain, user_input=user)

    with pytest.raises(RuntimeError, match="submit_mindstate before set_goal"):
        init.run(opening_message="hi")


def test_initializer_respects_max_turns(tmp_path: Any) -> None:
    from mindframe import Brain, LLMResponse
    from mindframe.agents import Initializer

    brain = Brain(tmp_path / "brain")
    looping = LLMResponse(text="tell me more", tool_calls=(), stop_reason="end_turn")
    stub = StubLLM(responses=[looping, looping, looping])
    user = _scripted_user(["more", "more"])

    init = Initializer(llm=stub, brain=brain, user_input=user, max_turns=3)
    with pytest.raises(RuntimeError, match="max_turns=3"):
        init.run(opening_message="hi")


def test_initializer_system_prompt_includes_domain_addendum(tmp_path: Any) -> None:
    from mindframe import Brain, LLMResponse, ToolCall
    from mindframe.agents import Initializer

    brain = Brain(tmp_path / "brain")
    stub = StubLLM(
        responses=[
            LLMResponse(
                text="",
                tool_calls=(
                    ToolCall(id="g", name="set_goal", arguments={"goal": "g"}),
                ),
                stop_reason="tool_use",
            ),
            LLMResponse(
                text="",
                tool_calls=(
                    ToolCall(
                        id="m",
                        name="submit_mindstate",
                        arguments={"mindstate": "ready"},
                    ),
                ),
                stop_reason="tool_use",
            ),
        ]
    )
    user = _scripted_user([])
    init = Initializer(
        llm=stub, brain=brain, user_input=user, domain_addendum="DOMAIN_INIT_MARKER"
    )
    init.run(opening_message="hi")

    assert "DOMAIN_INIT_MARKER" in stub.calls[0]["system"]


def test_initializer_tool_surface_has_full_brain_and_set_goal(tmp_path: Any) -> None:
    from mindframe import Brain, LLMResponse, ToolCall
    from mindframe.agents import Initializer

    brain = Brain(tmp_path / "brain")
    stub = StubLLM(
        responses=[
            LLMResponse(
                text="",
                tool_calls=(
                    ToolCall(id="g", name="set_goal", arguments={"goal": "g"}),
                ),
                stop_reason="tool_use",
            ),
            LLMResponse(
                text="",
                tool_calls=(
                    ToolCall(id="m", name="submit_mindstate", arguments={"mindstate": "m"}),
                ),
                stop_reason="tool_use",
            ),
        ]
    )
    init = Initializer(llm=stub, brain=brain, user_input=_scripted_user([]))
    init.run(opening_message="hi")

    names = {t["name"] for t in stub.calls[0]["tools"]}
    assert names == {
        "read_memory",
        "list_memory",
        "grep_memory",
        "write_memory",
        "archive_memory",
        "set_goal",
        "submit_mindstate",
    }


def test_initializer_can_use_brain_during_alignment(tmp_path: Any) -> None:
    from mindframe import Brain, LLMResponse, ToolCall
    from mindframe.agents import Initializer

    brain = Brain(tmp_path / "brain")
    brain.write_memory("objectives/prior.md", "prior context")

    stub = StubLLM(
        responses=[
            LLMResponse(
                text="",
                tool_calls=(
                    ToolCall(id="r", name="read_memory", arguments={"path": "objectives/prior.md"}),
                ),
                stop_reason="tool_use",
            ),
            LLMResponse(
                text="",
                tool_calls=(
                    ToolCall(
                        id="w",
                        name="write_memory",
                        arguments={"path": "objectives/new.md", "body": "new plan"},
                    ),
                ),
                stop_reason="tool_use",
            ),
            LLMResponse(
                text="",
                tool_calls=(ToolCall(id="g", name="set_goal", arguments={"goal": "g"}),),
                stop_reason="tool_use",
            ),
            LLMResponse(
                text="",
                tool_calls=(
                    ToolCall(id="m", name="submit_mindstate", arguments={"mindstate": "m"}),
                ),
                stop_reason="tool_use",
            ),
        ]
    )
    init = Initializer(llm=stub, brain=brain, user_input=_scripted_user([]))
    state = init.run(opening_message="hi")

    assert state.goal == "g"
    assert brain.read_memory("objectives/new.md") == "new plan"
```

Also append this import at the top of the test file (near the existing imports):

```python
from typing import Callable  # if not already imported
```

- [ ] **Step 2: Run tests — expect failure (Initializer not defined).**

```bash
cd C:/Users/RjKim/Documents/MindFrame && uv run pytest tests/test_agents.py -q
```

Expected: ImportError for `Initializer`.

### Task 6b: Implement `Initializer`

- [ ] **Step 3: Append `Initializer` to `src/mindframe/agents.py`.**

Append at the end of the file:

```python
# ------------------------------------------------------------------
# Initializer — alignment mode
# ------------------------------------------------------------------


_INITIALIZER_BASE_PROMPT = """\
You are a long-running agent. Before you begin working, you need to align \
on your goal with the human who summoned you. You are currently in \
alignment mode: a conversation with your human collaborator to pin down \
objectives, surface clarifications, and prepare your starting mindstate.

You see the human's opening message. Your Brain from prior runs is \
available (read_memory, list_memory, grep_memory, write_memory, \
archive_memory) — the human may reference past work, or you may remember \
past tangents worth surfacing now. You also have two library tools: \
set_goal(goal) — call exactly once when the goal is agreed — and \
submit_mindstate(mindstate) — terminal, called when alignment is complete.

Your job in this phase: (1) drive the human toward a quantifiable goal; \
(2) surface clarifications — ask, don't assume; (3) consult your Brain \
for related prior work; reference or archive as needed; (4) call set_goal \
once when the goal is agreed; (5) when the human signals readiness \
("let's begin", "go", "start") or when you judge the goal is clear and \
actionable, synthesize a fresh starting mindstate (not a transcript) and \
call submit_mindstate to terminate.

Your alignment turn ends when you call submit_mindstate; set_goal must \
have been called first. Between alignment exchanges, respond to the human \
in natural text.

Avoid: starting with a vague goal; skipping the Brain; writing the \
conversation into the mindstate; calling set_goal on every candidate \
framing; terminating prematurely."""


class Initializer:
    """Alignment-mode agent: conversational goal-alignment with the human.

    Runs a tool-use loop that alternates between assistant LLM calls and
    human text replies. Terminates when the LLM calls ``submit_mindstate``
    (after a prior ``set_goal`` call). Each LLM response counts toward
    ``max_turns``; the cap catches runaway loops.
    """

    _BRAIN_TOOL_NAMES = frozenset(
        {"read_memory", "list_memory", "grep_memory", "write_memory", "archive_memory"}
    )

    def __init__(
        self,
        *,
        llm: LLMClient,
        brain: Brain,
        user_input: Callable[[str], str],
        domain_addendum: str = "",
        max_turns: int = 30,
    ) -> None:
        self._llm = llm
        self._brain = brain
        self._user_input = user_input
        self._domain_addendum = domain_addendum
        self._max_turns = max_turns

    def run(self, opening_message: str) -> MindState:
        """Run the alignment conversation. Returns the agreed MindState."""
        system = self._system_prompt()
        tools = list(BRAIN_FULL_TOOLS) + [SET_GOAL_TOOL, SUBMIT_MINDSTATE_TOOL]
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": opening_message}
        ]
        goal: str | None = None

        for _ in range(self._max_turns):
            response = self._llm.call(system=system, messages=messages, tools=tools)
            messages.append({"role": "assistant", "content": _response_as_blocks(response)})

            if not response.tool_calls:
                user_reply = self._user_input(response.text)
                messages.append({"role": "user", "content": user_reply})
                continue

            submit = _find_tool_call(response.tool_calls, "submit_mindstate")
            if submit is not None:
                if goal is None:
                    raise RuntimeError(
                        "Initializer called submit_mindstate before set_goal"
                    )
                new_mindstate = submit.arguments.get("mindstate")
                if not isinstance(new_mindstate, str):
                    raise RuntimeError(
                        "Initializer called submit_mindstate without a string mindstate"
                    )
                return MindState(goal=goal, mindstate=new_mindstate)

            tool_results: list[dict[str, Any]] = []
            for tc in response.tool_calls:
                if tc.name == "set_goal":
                    new_goal = tc.arguments.get("goal")
                    if not isinstance(new_goal, str):
                        tool_results.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": tc.id,
                                "content": "Error: set_goal requires a string goal",
                                "is_error": True,
                            }
                        )
                    else:
                        goal = new_goal
                        tool_results.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": tc.id,
                                "content": f"Goal pinned: {goal}",
                            }
                        )
                elif tc.name in self._BRAIN_TOOL_NAMES:
                    try:
                        output = dispatch_brain_tool(self._brain, tc)
                        tool_results.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": tc.id,
                                "content": output,
                            }
                        )
                    except Exception as exc:
                        tool_results.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": tc.id,
                                "content": f"Error: {exc}",
                                "is_error": True,
                            }
                        )
                else:
                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": tc.id,
                            "content": f"Error: unknown tool {tc.name!r}",
                            "is_error": True,
                        }
                    )
            messages.append({"role": "user", "content": tool_results})

        raise RuntimeError(
            f"Initializer exceeded max_turns={self._max_turns} without submit_mindstate"
        )

    def _system_prompt(self) -> str:
        if self._domain_addendum:
            return f"{_INITIALIZER_BASE_PROMPT}\n\n{self._domain_addendum}"
        return _INITIALIZER_BASE_PROMPT
```

- [ ] **Step 4: Update `src/mindframe/__init__.py` to export `Initializer`.**

Replace the contents with:

```python
"""mindframe: state-regeneration agent harness (domain-generic)."""

from mindframe.agents import Agent, AppTool, Cortex, Initializer
from mindframe.brain import Brain
from mindframe.persistence import StateStore
from mindframe.state import MindState
from mindframe.types import (
    AgentTurn,
    BrainReadRecord,
    LLMClient,
    LLMResponse,
    ToolCall,
)

__all__ = [
    "Agent",
    "AgentTurn",
    "AppTool",
    "Brain",
    "BrainReadRecord",
    "Cortex",
    "Initializer",
    "LLMClient",
    "LLMResponse",
    "MindState",
    "StateStore",
    "ToolCall",
]
```

- [ ] **Step 5: Run all tests — expect all green.**

```bash
cd C:/Users/RjKim/Documents/MindFrame && uv run pytest tests/test_agents.py -q
```

Expected: 27 passed (21 + 6 Initializer).

---

## Task 7: Full verification sweep

**Files:** none modified — this is the gate before committing.

- [ ] **Step 1: Run the complete test suite (Day 1 + Day 2).**

```bash
cd C:/Users/RjKim/Documents/MindFrame && uv run pytest -q
```

Expected: all tests pass — 24 from Day 1 (`test_smoke.py` + `test_brain.py`) + 27 from Day 2 (`test_agents.py`) = **51 passed**.

- [ ] **Step 2: Auto-format with ruff.**

```bash
cd C:/Users/RjKim/Documents/MindFrame && uv run ruff format .
```

Expected: "N files reformatted" or "N files already formatted". Both fine.

- [ ] **Step 3: Lint with ruff.**

```bash
cd C:/Users/RjKim/Documents/MindFrame && uv run ruff check .
```

Expected: "All checks passed!". If errors, fix them — no ignores unless the formatter itself disagrees.

- [ ] **Step 4: Type-check with mypy strict.**

```bash
cd C:/Users/RjKim/Documents/MindFrame && uv run mypy
```

Expected: "Success: no issues found in N source files". N will have grown to 14 or 15 (adds `types.py`, `tools.py`, `agents.py` as real code).

- [ ] **Step 5: Domain-leak grep.**

```bash
cd C:/Users/RjKim/Documents/MindFrame && git grep -iE 'pareto|nsga|smote|imbalanced|minority class' -- src tests README.md 2>&1 || echo "CLEAN"
```

Expected: `CLEAN`. If any match in `src`, `tests`, or `README.md`, fix before commit.

- [ ] **Step 6: Sanity-check imports in a fresh Python invocation.**

```bash
cd C:/Users/RjKim/Documents/MindFrame && uv run python -c "from mindframe import Agent, AppTool, Cortex, Initializer, MindState, StateStore, Brain, LLMClient, LLMResponse, ToolCall, AgentTurn, BrainReadRecord; print('all exports OK')"
```

Expected: `all exports OK` on a single line. No ImportError.

---

## Task 8: Day 2 commit

**Files:** all changed / new files staged.

- [ ] **Step 1: Review staged changes.**

```bash
cd C:/Users/RjKim/Documents/MindFrame && git status && git diff --stat
```

Expected modified / new:
- Modified: `src/mindframe/__init__.py`, `src/mindframe/types.py`, `src/mindframe/tools.py`, `src/mindframe/agents.py`
- Created: `tests/test_agents.py`, `docs/superpowers/specs/2026-04-19-three-agent-prompts-design.md`, `docs/superpowers/plans/2026-04-19-three-agent-prompts-day2.md`

- [ ] **Step 2: Stage explicitly (no blanket `git add`).**

```bash
cd C:/Users/RjKim/Documents/MindFrame && git add \
  src/mindframe/__init__.py \
  src/mindframe/types.py \
  src/mindframe/tools.py \
  src/mindframe/agents.py \
  tests/test_agents.py \
  docs/superpowers/specs/2026-04-19-three-agent-prompts-design.md \
  docs/superpowers/plans/2026-04-19-three-agent-prompts-day2.md
```

- [ ] **Step 3: Verify nothing unexpected is staged.**

```bash
cd C:/Users/RjKim/Documents/MindFrame && git diff --cached --name-only
```

Expected: exactly the seven files listed above.

- [ ] **Step 4: Commit with the Day-2 message.**

```bash
cd C:/Users/RjKim/Documents/MindFrame && git commit -m "$(cat <<'EOF'
Day 2: three-agent prompts + library tools

Flesh out Initializer, Agent, and Cortex in src/mindframe/agents.py
against the LLMClient Protocol introduced in src/mindframe/types.py.
Library-owned flow-control tools (set_goal, submit_mindstate, finish)
and Brain-tool dispatch land in src/mindframe/tools.py. Unified-persona
prompting: all three classes share the 'you are a long-running agent
with cognitive modes' frame; class names never leak into the prompt
text. Agent's tool surface is strictly read-only on the Brain; only
Cortex and Initializer can write/archive memory. domain_addendum kwarg
exists on Initializer and Cortex only. Step caps (max_initializer_turns,
max_agent_steps, max_cortex_steps) bound each agent's inner loop.
tests/test_agents.py drives each agent via a scripted StubLLM client.
Harness, real LLM client, context renderer, and baseline ReAct remain
stubbed — follow-up specs.

Spec: docs/superpowers/specs/2026-04-19-three-agent-prompts-design.md
Plan: docs/superpowers/plans/2026-04-19-three-agent-prompts-day2.md

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

- [ ] **Step 5: Verify the commit.**

```bash
cd C:/Users/RjKim/Documents/MindFrame && git log --oneline -5
```

Expected two-line log:
```
<new-sha> Day 2: three-agent prompts + library tools
13faae3 Day 1: scaffold + context-management design v1 (frozen MindState schema)
```

---

## Post-commit notes (not tasks)

- Do not push to any remote unless the user explicitly asks.
- Day 3+ specs will land: LLM client (Anthropic SDK wrapper + prompt caching), harness (outer loop glueing Initializer → Agent → Cortex), context renderer, baseline ReAct variant, trajectory logging (duckdb/parquet). Each gets its own brainstorm → spec → plan cycle.
