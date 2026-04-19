# Context Management — Day 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the scaffold's 7-field `AgentState` / `Evidence` schema with a frozen 2-field `MindState`, add a functional `Brain` memory primitive, and leave the remaining modules (Initializer / Agent / Cortex / harness / baseline / logging / LLM / context) as stubs — all landing in a single `Day 1: scaffold + context-management design v1` commit.

**Architecture:** Mindframe rejects autoregressive trajectory accumulation. The state primitive becomes a thin envelope `MindState{goal, mindstate}` — a pinned goal plus a free-form string rewritten by Cortex each turn. A `Brain` directory provides cross-run per-project memory exposed to Cortex and Initializer via five tools (`read_memory`, `list_memory`, `write_memory`, `archive_memory`, `grep_memory`). Archived files get auto-injected YAML frontmatter (timestamp, original path, justification). Everything else stays stubbed until Day 2.

**Tech Stack:** Python 3.11, uv, pydantic>=2, stdlib `sqlite3`, stdlib `pathlib`/`re`/`fnmatch`/`datetime`. Dev: pytest, pytest-cov, ruff, mypy. No new runtime or dev dependencies.

**Spec:** `docs/superpowers/specs/2026-04-18-context-management-design.md`.

**Commit policy:** Per the approved plan, everything lands in one `Day 1: scaffold + context-management design v1` commit at the end. No intermediate commits.

---

## File structure (post-implementation)

```
MindFrame/
├── .gitignore                                       (modify: add .superpowers/)
├── README.md                                        (modify: AgentState → MindState in diagram)
├── pyproject.toml                                   (no change)
├── docs/
│   ├── ARCHITECTURE.md                              (no change)
│   └── superpowers/
│       ├── specs/2026-04-18-context-management-design.md   (no change)
│       └── plans/2026-04-18-context-management-day1.md     (this file)
├── src/mindframe/
│   ├── __init__.py                                  (rewrite: export MindState, StateStore, Brain)
│   ├── state.py                                     (REWRITE: MindState replaces AgentState+Evidence)
│   ├── persistence.py                               (REWRITE: typed against MindState; table rename)
│   ├── brain.py                                     (CREATE: functional; 5 memory tools + archive frontmatter)
│   ├── agents.py                                    (CREATE: one-line stub — Initializer/Agent/Cortex land Day 2)
│   ├── context.py                                   (no change — stub)
│   ├── harness.py                                   (no change — stub)
│   ├── tools.py                                     (no change — stub)
│   ├── baselines.py                                 (no change — stub)
│   ├── logging.py                                   (no change — stub)
│   ├── llm.py                                       (no change — stub)
│   └── types.py                                     (no change — stub)
└── tests/
    ├── __init__.py                                  (no change)
    ├── conftest.py                                  (no change)
    ├── test_smoke.py                                (REWRITE: MindState round-trip; drop Evidence tests)
    └── test_brain.py                                (CREATE: functional Brain tests)
```

---

## Task 1: Bootstrap the uv environment

**Files:** none yet; this just prepares the interpreter + dev deps.

- [ ] **Step 1: Run `uv sync` from the project root.**

```bash
cd C:/Users/RjKim/Documents/MindFrame
uv sync
```

Expected: uv resolves, creates `.venv/`, writes `uv.lock`, installs runtime + dev deps.

- [ ] **Step 2: Confirm the current (pre-rewrite) test suite runs.**

```bash
uv run pytest -q
```

Expected: all five existing tests pass (`test_evidence_constructs`, `test_agent_state_defaults`, `test_render_not_implemented_yet`, `test_state_store_round_trip`, `test_state_store_rejects_duplicate_step`). If any fail, stop and diagnose — the scaffold shouldn't be broken before we start editing.

---

## Task 2: Rewrite `state.py` with `MindState` (TDD)

**Files:**
- Modify: `tests/test_smoke.py` (full rewrite)
- Modify: `src/mindframe/state.py` (full rewrite)

- [ ] **Step 1: Replace `tests/test_smoke.py` with the new smoke suite (this is the failing test).**

Full replacement contents:

```python
"""Smoke tests: MindState constructs and round-trips through StateStore."""

from pathlib import Path

import pytest

from mindframe import MindState, StateStore


def test_mindstate_constructs_with_both_fields() -> None:
    s = MindState(goal="g", mindstate="m")
    assert s.goal == "g"
    assert s.mindstate == "m"


def test_mindstate_requires_both_fields() -> None:
    # goal and mindstate are both required — no defaults.
    with pytest.raises(Exception):
        MindState(mindstate="m")  # type: ignore[call-arg]
    with pytest.raises(Exception):
        MindState(goal="g")  # type: ignore[call-arg]


def test_state_store_round_trip(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "state.sqlite")
    s0 = MindState(goal="demonstrate persistence", mindstate="")
    s1 = MindState(
        goal="demonstrate persistence",
        mindstate="turn 1: observed X; hypothesizing Y",
    )

    store.save("run-1", 0, s0)
    store.save("run-1", 1, s1)

    assert store.load("run-1", 0) == s0
    assert store.load("run-1", 1) == s1
    assert store.load("run-1", 99) is None

    latest = store.load_latest("run-1")
    assert latest is not None
    assert latest[0] == 1
    assert latest[1] == s1

    hist = store.history("run-1")
    assert [step for step, _ in hist] == [0, 1]
    assert [state for _, state in hist] == [s0, s1]

    store.close()


def test_state_store_rejects_duplicate_step(tmp_path: Path) -> None:
    import sqlite3

    store = StateStore(tmp_path / "state.sqlite")
    s = MindState(goal="g", mindstate="")
    store.save("run-1", 0, s)
    with pytest.raises(sqlite3.IntegrityError):
        store.save("run-1", 0, s)
    store.close()
```

- [ ] **Step 2: Run the tests to verify they fail (import error).**

```bash
uv run pytest tests/test_smoke.py -q
```

Expected: failure with `ImportError: cannot import name 'MindState' from 'mindframe'` (or similar). This confirms the new schema is absent.

- [ ] **Step 3: Replace `src/mindframe/state.py` with the new schema.**

Full replacement contents:

```python
"""Generic, domain-agnostic state schema v1 (FROZEN).

Replaces the conventional conversation trajectory with a thin envelope:
a pinned ``goal`` that stays constant through a run, and a free-form
``mindstate`` string that Cortex regenerates every turn. No other
top-level fields exist; domain-specific structure — if any — belongs
inside the ``mindstate`` text itself, shaped by Cortex prompting.
"""

from __future__ import annotations

from pydantic import BaseModel


class MindState(BaseModel):
    """Two-field envelope for the state-regeneration loop.

    ``goal`` is set once by the Initializer and treated as immutable for
    the rest of the run — it is the anchor every regeneration conditions
    on. ``mindstate`` is free-form text, wholly rewritten by Cortex at
    each turn; its internal structure is a prompt-engineering concern,
    not a library concern.
    """

    goal: str
    """Stable north-star objective, set at Initializer completion.

    Immutable for the remainder of the run. Rewriting mid-run is a
    protocol violation, not a schema concern.
    """

    mindstate: str
    """Free-form text: the agent's current state of mind.

    Regenerated by Cortex from ``(prior.goal, prior.mindstate,
    agent.reasoning, agent.tool_call, tool.result)`` plus any memories
    Cortex chose to pull from the Brain. The library imposes no
    structure on this field — format is whatever Cortex settles on.
    """
```

- [ ] **Step 4: Run the new tests — they still fail because `__init__.py` and `persistence.py` haven't caught up.**

```bash
uv run pytest tests/test_smoke.py -q
```

Expected: still failing — `MindState` exists but `mindframe` package doesn't re-export it yet and `StateStore` still imports `AgentState`. We'll unblock in Tasks 3 and 4.

---

## Task 3: Rewrite `persistence.py` against `MindState` (TDD continuation)

**Files:**
- Modify: `src/mindframe/persistence.py` (full rewrite)

- [ ] **Step 1: Replace `src/mindframe/persistence.py` entirely.**

Full replacement contents:

```python
"""SQLite-backed durable store for :class:`mindframe.state.MindState` snapshots.

Each row is one ``(run_id, step)`` snapshot of the full ``MindState`` as
JSON. Append-only in practice: the ``(run_id, step)`` primary key means
re-saving the same step raises ``sqlite3.IntegrityError`` — state is a
snapshot per turn, not a mutable record.

Stdlib ``sqlite3`` only; no new dependency. Domain-generic: the schema
stores whatever is in ``MindState`` without caring what application
built it. Cross-run trajectory analytics (duckdb/parquet) land later in
a separate ``logging.py``.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from mindframe.state import MindState

_SCHEMA = """
CREATE TABLE IF NOT EXISTS mind_state (
    run_id      TEXT    NOT NULL,
    step        INTEGER NOT NULL,
    state_json  TEXT    NOT NULL,
    created_at  TEXT    NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (run_id, step)
);
CREATE INDEX IF NOT EXISTS idx_mind_state_run ON mind_state(run_id, step DESC);
"""


class StateStore:
    """Durable store for per-turn ``MindState`` snapshots."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._path))
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def save(self, run_id: str, step: int, state: MindState) -> None:
        """Persist ``state`` under ``(run_id, step)``. Raises on duplicate key."""
        self._conn.execute(
            "INSERT INTO mind_state (run_id, step, state_json) VALUES (?, ?, ?)",
            (run_id, step, state.model_dump_json()),
        )
        self._conn.commit()

    def load(self, run_id: str, step: int) -> MindState | None:
        """Return the snapshot at exactly ``(run_id, step)`` or ``None``."""
        row = self._conn.execute(
            "SELECT state_json FROM mind_state WHERE run_id = ? AND step = ?",
            (run_id, step),
        ).fetchone()
        if row is None:
            return None
        return MindState.model_validate_json(row[0])

    def load_latest(self, run_id: str) -> tuple[int, MindState] | None:
        """Return the highest-step snapshot for ``run_id`` or ``None``."""
        row = self._conn.execute(
            "SELECT step, state_json FROM mind_state "
            "WHERE run_id = ? ORDER BY step DESC LIMIT 1",
            (run_id,),
        ).fetchone()
        if row is None:
            return None
        return row[0], MindState.model_validate_json(row[1])

    def history(self, run_id: str) -> list[tuple[int, MindState]]:
        """Return all snapshots for ``run_id`` ordered oldest-to-newest."""
        rows = self._conn.execute(
            "SELECT step, state_json FROM mind_state "
            "WHERE run_id = ? ORDER BY step ASC",
            (run_id,),
        ).fetchall()
        return [(step, MindState.model_validate_json(blob)) for step, blob in rows]

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> StateStore:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
```

- [ ] **Step 2: Re-run smoke tests — still expected to fail because `__init__.py` doesn't export `MindState`.**

```bash
uv run pytest tests/test_smoke.py -q
```

Expected: ImportError for `MindState` in `from mindframe import MindState, StateStore`. Continue to Task 4.

---

## Task 4: Update `__init__.py` exports

**Files:**
- Modify: `src/mindframe/__init__.py` (full rewrite)

- [ ] **Step 1: Replace `src/mindframe/__init__.py` with the new exports.**

Full replacement contents (note: `Brain` is referenced but doesn't exist yet — Task 5 creates it. This will cause an ImportError until then, which is expected.):

```python
"""mindframe: state-regeneration agent harness (domain-generic)."""

from mindframe.brain import Brain
from mindframe.persistence import StateStore
from mindframe.state import MindState

__all__ = ["Brain", "MindState", "StateStore"]
```

- [ ] **Step 2: Re-run smoke tests — still expected to fail (Brain module missing).**

```bash
uv run pytest tests/test_smoke.py -q
```

Expected: ImportError for `mindframe.brain`. This is intentional — Task 5 unblocks it.

---

## Task 5: Create `brain.py` — functional memory primitive (TDD)

**Files:**
- Create: `tests/test_brain.py`
- Create: `src/mindframe/brain.py`

### Task 5a: Write the full Brain test suite (failing tests)

- [ ] **Step 1: Create `tests/test_brain.py` with the full behavioral suite.**

Full contents:

```python
"""Brain: cross-run per-project memory store for Cortex and Initializer."""

from pathlib import Path

import pytest

from mindframe import Brain


def test_brain_creates_root_and_archive(tmp_path: Path) -> None:
    root = tmp_path / "brain"
    Brain(root)
    assert root.is_dir()
    assert (root / "_archive").is_dir()


def test_write_read_round_trip(tmp_path: Path) -> None:
    brain = Brain(tmp_path / "brain")
    brain.write_memory("how_to/hello.md", "# Hello\n\nbody")
    assert brain.read_memory("how_to/hello.md") == "# Hello\n\nbody"


def test_write_creates_nested_dirs(tmp_path: Path) -> None:
    brain = Brain(tmp_path / "brain")
    brain.write_memory("a/b/c/note.md", "x")
    assert (tmp_path / "brain" / "a" / "b" / "c" / "note.md").is_file()


def test_write_overwrites_existing(tmp_path: Path) -> None:
    brain = Brain(tmp_path / "brain")
    brain.write_memory("n.md", "v1")
    brain.write_memory("n.md", "v2")
    assert brain.read_memory("n.md") == "v2"


def test_read_missing_raises(tmp_path: Path) -> None:
    brain = Brain(tmp_path / "brain")
    with pytest.raises(FileNotFoundError):
        brain.read_memory("does_not_exist.md")


def test_list_memory_excludes_archive(tmp_path: Path) -> None:
    brain = Brain(tmp_path / "brain")
    brain.write_memory("a.md", "x")
    brain.write_memory("sub/b.md", "y")
    brain.archive_memory("a.md", "obsolete")
    paths = brain.list_memory()
    assert "sub/b.md" in paths
    assert "a.md" not in paths
    assert not any("_archive" in p for p in paths)


def test_list_memory_with_glob(tmp_path: Path) -> None:
    brain = Brain(tmp_path / "brain")
    brain.write_memory("how_to/x.md", "x")
    brain.write_memory("other/y.md", "y")
    how_to = brain.list_memory("how_to/*.md")
    assert how_to == ["how_to/x.md"]


def test_list_memory_uses_forward_slashes(tmp_path: Path) -> None:
    brain = Brain(tmp_path / "brain")
    brain.write_memory("deep/nested/x.md", "x")
    paths = brain.list_memory()
    assert paths == ["deep/nested/x.md"]


def test_grep_memory_finds_line_matches(tmp_path: Path) -> None:
    brain = Brain(tmp_path / "brain")
    brain.write_memory("a.md", "foo\nbar\nfoo again\n")
    brain.write_memory("b.md", "baz\n")
    matches = brain.grep_memory(r"foo", "**/*.md")
    assert [(p, n, line) for (p, n, line) in matches] == [
        ("a.md", 1, "foo"),
        ("a.md", 3, "foo again"),
    ]


def test_grep_case_sensitive_by_default(tmp_path: Path) -> None:
    brain = Brain(tmp_path / "brain")
    brain.write_memory("a.md", "foo\nFOO\n")
    matches = brain.grep_memory(r"FOO")
    assert len(matches) == 1
    assert matches[0][1] == 2


def test_grep_excludes_archive(tmp_path: Path) -> None:
    brain = Brain(tmp_path / "brain")
    brain.write_memory("a.md", "needle\n")
    brain.archive_memory("a.md", "done")
    # Needle no longer visible via grep
    assert brain.grep_memory(r"needle") == []


def test_archive_moves_file_with_frontmatter(tmp_path: Path) -> None:
    brain = Brain(tmp_path / "brain")
    original = "# Architecture v01\n\nContent here.\n"
    brain.write_memory("how_to/architecture_v01.md", original)
    brain.archive_memory("how_to/architecture_v01.md", "Superseded by v02")

    # Original is gone
    assert not (tmp_path / "brain" / "how_to" / "architecture_v01.md").exists()
    # Archived copy exists at the expected mirror path
    archived_path = tmp_path / "brain" / "_archive" / "how_to" / "architecture_v01.md"
    assert archived_path.is_file()

    # Content has the frontmatter block followed by the original content verbatim
    body = archived_path.read_text(encoding="utf-8")
    assert body.startswith("---\n")
    assert "archived_at: " in body
    assert "archived_from: how_to/architecture_v01.md" in body
    assert "justification: |\n  Superseded by v02\n" in body
    assert body.endswith(original)


def test_archive_handles_multiline_justification(tmp_path: Path) -> None:
    brain = Brain(tmp_path / "brain")
    brain.write_memory("n.md", "x")
    brain.archive_memory("n.md", "line1\nline2")
    archived = (tmp_path / "brain" / "_archive" / "n.md").read_text(encoding="utf-8")
    assert "  line1\n  line2\n" in archived


def test_archive_preserves_empty_justification(tmp_path: Path) -> None:
    brain = Brain(tmp_path / "brain")
    brain.write_memory("n.md", "x")
    brain.archive_memory("n.md", "")
    archived = (tmp_path / "brain" / "_archive" / "n.md").read_text(encoding="utf-8")
    assert "justification: |" in archived
    # No crash on empty justification is the main assertion


def test_archive_missing_raises(tmp_path: Path) -> None:
    brain = Brain(tmp_path / "brain")
    with pytest.raises(FileNotFoundError):
        brain.archive_memory("nope.md", "reason")


def test_rejects_absolute_path(tmp_path: Path) -> None:
    brain = Brain(tmp_path / "brain")
    with pytest.raises(ValueError):
        brain.write_memory("/etc/passwd", "x")


def test_rejects_path_escape(tmp_path: Path) -> None:
    brain = Brain(tmp_path / "brain")
    with pytest.raises(ValueError):
        brain.write_memory("../outside.md", "x")
    with pytest.raises(ValueError):
        brain.read_memory("../something.md")
```

- [ ] **Step 2: Run the Brain suite to confirm it fails at import.**

```bash
uv run pytest tests/test_brain.py -q
```

Expected: `ModuleNotFoundError: No module named 'mindframe.brain'` (or ImportError via `__init__.py`).

### Task 5b: Implement `brain.py`

- [ ] **Step 3: Create `src/mindframe/brain.py`.**

Full contents:

```python
"""External memory store for Cortex and Initializer.

A ``Brain`` is a directory of markdown files whose paths carry meaning
(``Brain/how_to/<topic>.md``, ``Brain/experiment_results_for/<x>.md``).
The library prescribes no taxonomy; Cortex and Initializer invent and
evolve it.

Scope: cross-run, per-project — the directory persists across mindframe
invocations. Single-writer assumed; concurrent runs against the same
Brain are out of scope.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path

_ARCHIVE_DIRNAME = "_archive"


class Brain:
    """File-hierarchy memory store exposing the five Cortex tools.

    All paths passed to the public methods are relative to the Brain
    root, use forward slashes, and are forbidden from escaping the root
    (no ``..``, no absolute paths). Violations raise ``ValueError``.
    """

    def __init__(self, root: str | Path) -> None:
        self._root = Path(root)
        self._root.mkdir(parents=True, exist_ok=True)
        (self._root / _ARCHIVE_DIRNAME).mkdir(parents=True, exist_ok=True)

    @property
    def root(self) -> Path:
        return self._root

    # ------------------------------------------------------------------
    # Read / write
    # ------------------------------------------------------------------

    def read_memory(self, path: str) -> str:
        """Return the full contents of ``path`` as UTF-8 text."""
        full = self._resolve(path)
        return full.read_text(encoding="utf-8")

    def write_memory(self, path: str, body: str) -> None:
        """Create or overwrite ``path`` with ``body`` (UTF-8)."""
        full = self._resolve(path)
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(body, encoding="utf-8")

    # ------------------------------------------------------------------
    # Listing / searching (live memory only — ``_archive/`` excluded)
    # ------------------------------------------------------------------

    def list_memory(self, glob: str = "**/*.md") -> list[str]:
        """Return relative paths (forward-slash) matching ``glob``.

        Files under ``_archive/`` are always excluded — archived content
        is intentionally not surfaced in normal listings.
        """
        root = self._root
        return sorted(
            str(p.relative_to(root)).replace("\\", "/")
            for p in root.glob(glob)
            if p.is_file() and _ARCHIVE_DIRNAME not in p.parts
        )

    def grep_memory(
        self, pattern: str, glob: str = "**/*.md"
    ) -> list[tuple[str, int, str]]:
        """Return ``(path, line_no, line)`` triples for regex matches."""
        regex = re.compile(pattern)
        results: list[tuple[str, int, str]] = []
        for rel in self.list_memory(glob):
            full = self._resolve(rel)
            text = full.read_text(encoding="utf-8")
            for lineno, line in enumerate(text.splitlines(), start=1):
                if regex.search(line):
                    results.append((rel, lineno, line))
        return results

    # ------------------------------------------------------------------
    # Archive (move to _archive/ with auto-injected frontmatter)
    # ------------------------------------------------------------------

    def archive_memory(self, path: str, justification: str) -> None:
        """Move ``path`` to ``_archive/<path>`` with a YAML frontmatter block.

        The library owns the frontmatter format so archived files stay
        consistent and greppable. Caller supplies only ``justification``.
        """
        src = self._resolve(path)
        original = src.read_text(encoding="utf-8")
        src.unlink()

        timestamp = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        frontmatter_lines = [
            "---",
            f"archived_at: {timestamp}",
            f"archived_from: {path}",
            "justification: |",
        ]
        for line in (justification.splitlines() or [""]):
            frontmatter_lines.append(f"  {line}")
        frontmatter_lines.append("---")
        frontmatter_lines.append("")  # blank line before original content
        frontmatter = "\n".join(frontmatter_lines) + "\n"

        dst = self._root / _ARCHIVE_DIRNAME / path
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(frontmatter + original, encoding="utf-8")

    # ------------------------------------------------------------------
    # Path hygiene
    # ------------------------------------------------------------------

    def _resolve(self, path: str) -> Path:
        """Validate and resolve ``path`` to an absolute file under root."""
        p = Path(path.replace("\\", "/"))
        if p.is_absolute():
            raise ValueError(f"Brain path must be relative: {path!r}")
        resolved = (self._root / p).resolve()
        root_resolved = self._root.resolve()
        try:
            resolved.relative_to(root_resolved)
        except ValueError as exc:  # path tried to escape via ..
            raise ValueError(f"Brain path escapes root: {path!r}") from exc
        return resolved
```

- [ ] **Step 4: Run the Brain suite — expected to pass.**

```bash
uv run pytest tests/test_brain.py -q
```

Expected: all 16 brain tests pass.

---

## Task 6: Create `agents.py` stub

**Files:**
- Create: `src/mindframe/agents.py`

- [ ] **Step 1: Create `src/mindframe/agents.py` with a one-line docstring.**

Full contents:

```python
"""Initializer, Agent, Cortex: the three LLM patterns. Day-2+ work."""
```

- [ ] **Step 2: Confirm no regression in the broader test suite.**

```bash
uv run pytest -q
```

Expected: all smoke + brain tests pass (4 + 16 = 20 tests).

---

## Task 7: Update `.gitignore`

**Files:**
- Modify: `.gitignore` (append `.superpowers/`)

- [ ] **Step 1: Append `.superpowers/` to `.gitignore`.**

The file currently contains:

```
.env
__pycache__/
.pytest_cache/
.ruff_cache/
.mypy_cache/
dist/
*.egg-info/
.venv/
```

Append one line so the visual-companion working directory isn't tracked:

```
.superpowers/
```

Final file:

```
.env
__pycache__/
.pytest_cache/
.ruff_cache/
.mypy_cache/
dist/
*.egg-info/
.venv/
.superpowers/
```

---

## Task 8: Update `README.md` diagram (AgentState → MindState)

**Files:**
- Modify: `README.md`

The current ASCII diagram references "AgentState". Keep the structure, update the labels so they match the approved design (state-regeneration loop with the mindstate, Cortex, Agent).

- [ ] **Step 1: Replace the diagram block in `README.md` (lines 5–29 of the current file).**

Replace this block:

```
           ┌──────────────────┐
           │   state store    │  ◄─── persisted snapshot per turn
           └────────┬─────────┘
                    │ load current AgentState
                    ▼
           ┌──────────────────┐
           │ context renderer │  ◄─── state → prompt (no history concat)
           └────────┬─────────┘
                    │ rendered prompt
                    ▼
           ┌──────────────────┐
           │    LLM client    │
           └────────┬─────────┘
                    │ tool call / response
                    ▼
           ┌──────────────────┐
           │   tool router    │
           └────────┬─────────┘
                    │ observation
                    ▼
           ┌──────────────────┐
           │  state update    │  ───► write next AgentState to store
           └──────────────────┘
```

with this block:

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

Leave all other sections of README.md unchanged.

---

## Task 9: Full verification sweep

**Files:** none touched — this is the gate before committing.

- [ ] **Step 1: Run the full test suite.**

```bash
uv run pytest -q
```

Expected: 20 tests pass (4 smoke + 16 brain).

- [ ] **Step 2: Run ruff formatter (auto-format).**

```bash
uv run ruff format .
```

Expected: either "N files reformatted" or "N files already formatted". Both are fine.

- [ ] **Step 3: Run ruff linter.**

```bash
uv run ruff check .
```

Expected: "All checks passed!". If any warnings, inspect and fix before committing.

- [ ] **Step 4: Run mypy in strict mode.**

```bash
uv run mypy
```

Expected: "Success: no issues found in N source files". If type errors appear, fix them — `MindState`, `StateStore`, and `Brain` all have explicit type annotations so any failures are real.

- [ ] **Step 5: Run the domain-leak grep — must return nothing.**

```bash
git grep -iE 'pareto|nsga|smote|imbalanced|minority class' -- src tests docs README.md 2>&1 || true
```

Expected: empty output. If anything matches, it is a domain leak and must be rewritten before commit. (The `|| true` prevents git-grep's "not found" exit code 1 from failing the step.)

- [ ] **Step 6: Sanity-check the package imports in a fresh Python invocation.**

```bash
uv run python -c "from mindframe import MindState, StateStore, Brain; print(MindState, StateStore, Brain)"
```

Expected: three `<class ...>` lines printed, no ImportError.

---

## Task 10: Day 1 commit

**Files:** all staged changes.

- [ ] **Step 1: Review what's staged.**

```bash
git status
git diff --stat
```

Expected staged/untracked set:
- Modified: `.gitignore`, `README.md`, `src/mindframe/__init__.py`, `src/mindframe/state.py`, `src/mindframe/persistence.py`, `tests/test_smoke.py`
- Created: `src/mindframe/brain.py`, `src/mindframe/agents.py`, `tests/test_brain.py`, `docs/superpowers/specs/2026-04-18-context-management-design.md`, `docs/superpowers/plans/2026-04-18-context-management-day1.md`, `uv.lock`, (possibly) `.python-version`

- [ ] **Step 2: Stage everything explicitly (no blanket `git add -A`).**

```bash
git add .gitignore README.md \
  src/mindframe/__init__.py src/mindframe/state.py src/mindframe/persistence.py \
  src/mindframe/brain.py src/mindframe/agents.py src/mindframe/context.py \
  src/mindframe/harness.py src/mindframe/tools.py src/mindframe/baselines.py \
  src/mindframe/logging.py src/mindframe/llm.py src/mindframe/types.py \
  tests/__init__.py tests/conftest.py tests/test_smoke.py tests/test_brain.py \
  docs/ARCHITECTURE.md docs/superpowers/specs/2026-04-18-context-management-design.md \
  docs/superpowers/plans/2026-04-18-context-management-day1.md \
  pyproject.toml uv.lock
```

(Include stub modules in the add list because they're net-new files that haven't been committed yet. `uv.lock` ships too — that's the reproducible pin.)

- [ ] **Step 3: Verify no `.env` or sensitive content is staged.**

```bash
git diff --cached --name-only
```

Expected: only the files listed in Step 2. If you see `.env` or anything unexpected, unstage it.

- [ ] **Step 4: Commit with the Day-1 message.**

```bash
git commit -m "$(cat <<'EOF'
Day 1: scaffold + context-management design v1 (frozen MindState schema)

Lands the mindframe library skeleton together with the context-management
architecture agreed on in the design spec. State schema v1 is frozen as
the two-field MindState envelope (pinned goal + free-form mindstate
string). Brain primitive exposes read/list/write/archive/grep for a
cross-run per-project memory directory; archive auto-injects YAML
frontmatter (archived_at, archived_from, justification). Initializer /
Agent / Cortex / harness / baseline / logging / LLM / context remain
stubbed — Day 2 work.

Spec: docs/superpowers/specs/2026-04-18-context-management-design.md
Plan: docs/superpowers/plans/2026-04-18-context-management-day1.md

Co-Authored-By: Claude Opus 4.7 (1M context) <noreply@anthropic.com>
EOF
)"
```

- [ ] **Step 5: Verify the commit landed cleanly.**

```bash
git log -1 --stat
```

Expected: a single commit titled `Day 1: scaffold + context-management design v1 (frozen MindState schema)` with roughly 20–25 files changed.

---

## Post-commit notes (not tasks)

- Do **not** push to any remote unless the user explicitly asks.
- If the user wants to exercise the visual companion again for Day 2 planning, restart it via `bash C:/Users/RjKim/.claude/skills/brainstorming/scripts/start-server.sh --project-dir C:/Users/RjKim/Documents/MindFrame` with `run_in_background: true`.
- Day 2 (next session) will implement Initializer / Agent / Cortex / harness / baseline against the frozen `MindState` + `Brain` primitives landed here. That work gets its own spec + plan.
