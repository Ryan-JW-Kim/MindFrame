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
        # Resolve root once at init so all subsequent path-escape checks
        # compare against a stable, symlink-resolved base.
        self._root = Path(root).resolve()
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
        is intentionally not surfaced in normal listings. Globs that
        explicitly target ``_archive/`` will therefore return an empty
        list; the exclusion is unconditional.
        """
        root = self._root
        return sorted(
            str(p.relative_to(root)).replace("\\", "/")
            for p in root.glob(glob)
            if p.is_file() and _ARCHIVE_DIRNAME not in p.parts
        )

    def grep_memory(self, pattern: str, glob: str = "**/*.md") -> list[tuple[str, int, str]]:
        """Return ``(path, line_no, line)`` triples for regex matches.

        An invalid ``pattern`` raises ``ValueError`` with the offending
        pattern and the underlying ``re.error`` message — callers (and
        Cortex) get a predictable exception type regardless of input.
        """
        try:
            regex = re.compile(pattern)
        except re.error as exc:
            raise ValueError(f"Invalid grep pattern {pattern!r}: {exc}") from exc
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

        The move is atomic from the caller's perspective: the
        destination file is written first; the source is only unlinked
        after the destination write succeeds. If the destination write
        fails the original is left intact.
        """
        # Refuse to archive a path that is already inside _archive/.
        normalized = path.replace("\\", "/").lstrip("/")
        if normalized == _ARCHIVE_DIRNAME or normalized.startswith(f"{_ARCHIVE_DIRNAME}/"):
            raise ValueError(
                f"Cannot archive a path that is already in {_ARCHIVE_DIRNAME}/: {path!r}"
            )

        src = self._resolve(path)
        original = src.read_text(encoding="utf-8")

        timestamp = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        frontmatter_lines = [
            "---",
            f"archived_at: {timestamp}",
            f"archived_from: {path}",
            "justification: |",
        ]
        for line in justification.splitlines() or [""]:
            frontmatter_lines.append(f"  {line}")
        frontmatter_lines.append("---")
        frontmatter_lines.append("")  # blank line before original content
        frontmatter = "\n".join(frontmatter_lines) + "\n"

        # Write destination BEFORE unlinking source — if dst fails, the
        # original stays on disk (no data loss).
        dst = self._root / _ARCHIVE_DIRNAME / path
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(frontmatter + original, encoding="utf-8")
        src.unlink()

    # ------------------------------------------------------------------
    # Path hygiene
    # ------------------------------------------------------------------

    def _resolve(self, path: str) -> Path:
        """Validate and resolve ``path`` to an absolute file under root."""
        p = Path(path.replace("\\", "/"))
        if p.is_absolute():
            raise ValueError(f"Brain path must be relative: {path!r}")
        resolved = (self._root / p).resolve()
        try:
            resolved.relative_to(self._root)
        except ValueError as exc:  # path tried to escape via ..
            raise ValueError(f"Brain path escapes root: {path!r}") from exc
        return resolved
