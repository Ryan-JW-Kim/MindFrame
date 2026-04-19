"""SQLite-backed durable store for :class:`mindframe.state.MindState` snapshots.

Each row is one ``(run_id, step)`` snapshot of the full ``MindState`` as
JSON. Append-only in practice: the ``(run_id, step)`` primary key means
re-saving the same step raises ``sqlite3.IntegrityError`` — state is a
snapshot per turn, not a mutable record.

Stdlib ``sqlite3`` only; no new dependency. Domain-generic: the schema
stores whatever is in ``MindState`` without caring what application
built it. Cross-run trajectory analytics (duckdb/parquet) land later in
a separate ``logging.py``.

Single-threaded use only — ``StateStore`` does not synchronise
concurrent access. The sqlite3 connection is created on the thread
that constructs the store and must not be shared across threads.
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
            "SELECT step, state_json FROM mind_state WHERE run_id = ? ORDER BY step DESC LIMIT 1",
            (run_id,),
        ).fetchone()
        if row is None:
            return None
        return row[0], MindState.model_validate_json(row[1])

    def history(self, run_id: str) -> list[tuple[int, MindState]]:
        """Return all snapshots for ``run_id`` ordered oldest-to-newest."""
        rows = self._conn.execute(
            "SELECT step, state_json FROM mind_state WHERE run_id = ? ORDER BY step ASC",
            (run_id,),
        ).fetchall()
        return [(step, MindState.model_validate_json(blob)) for step, blob in rows]

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> StateStore:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
