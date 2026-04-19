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
    assert brain.grep_memory(r"needle") == []


def test_archive_moves_file_with_frontmatter(tmp_path: Path) -> None:
    brain = Brain(tmp_path / "brain")
    original = "# Architecture v01\n\nContent here.\n"
    brain.write_memory("how_to/architecture_v01.md", original)
    brain.archive_memory("how_to/architecture_v01.md", "Superseded by v02")

    assert not (tmp_path / "brain" / "how_to" / "architecture_v01.md").exists()
    archived_path = tmp_path / "brain" / "_archive" / "how_to" / "architecture_v01.md"
    assert archived_path.is_file()

    body = archived_path.read_text(encoding="utf-8")
    assert body.startswith("---\n")
    assert "archived_at: " in body
    assert "archived_from: how_to/architecture_v01.md" in body
    assert "justification: |\n  Superseded by v02\n" in body
    assert body.endswith(original)

    # Frontmatter block is properly closed with --- before original content.
    lines = body.splitlines()
    dash_line_indices = [i for i, line in enumerate(lines) if line == "---"]
    assert len(dash_line_indices) >= 2, "frontmatter must have opening and closing ---"
    assert dash_line_indices[0] == 0, "opening --- must be the first line"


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


def test_archive_missing_raises(tmp_path: Path) -> None:
    brain = Brain(tmp_path / "brain")
    with pytest.raises(FileNotFoundError):
        brain.archive_memory("nope.md", "reason")


def test_archive_rejects_already_archived_path(tmp_path: Path) -> None:
    brain = Brain(tmp_path / "brain")
    brain.write_memory("a.md", "x")
    brain.archive_memory("a.md", "done")
    with pytest.raises(ValueError, match="already in _archive"):
        brain.archive_memory("_archive/a.md", "redo")


def test_grep_invalid_pattern_raises_value_error(tmp_path: Path) -> None:
    brain = Brain(tmp_path / "brain")
    brain.write_memory("a.md", "content")
    with pytest.raises(ValueError, match="Invalid grep pattern"):
        brain.grep_memory("[unterminated")


def test_write_normalizes_backslash_paths(tmp_path: Path) -> None:
    brain = Brain(tmp_path / "brain")
    brain.write_memory("how_to\\hello.md", "x")
    # Reads via forward-slash path too — backslashes normalised internally.
    assert brain.read_memory("how_to/hello.md") == "x"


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
