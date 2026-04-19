"""Smoke tests: MindState constructs and round-trips through StateStore."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from mindframe import MindState, StateStore


def test_mindstate_constructs_with_both_fields() -> None:
    s = MindState(goal="g", mindstate="m")
    assert s.goal == "g"
    assert s.mindstate == "m"


def test_mindstate_requires_both_fields() -> None:
    # goal and mindstate are both required — no defaults.
    with pytest.raises(ValidationError):
        MindState(mindstate="m")  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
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
