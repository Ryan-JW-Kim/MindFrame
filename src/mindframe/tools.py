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
