# Top-level README + quickstart — mindframe Day 12

**Status:** design-locked 2026-05-09 (Day 12 of 14)
**Scope:** replace the placeholder sections in the repo-root `README.md` with substance — what mindframe is, why state-regeneration over history accumulation, the three-agent architecture, install, quickstart, public API map, demo pointers, current status. The diagram already at the top stays.

## Context
Days 1-11 produced a working library + two end-to-end demos. The top-level README is still mostly placeholders ("*(placeholder)*"). Day 12 fills it in so a reader landing on the repo can understand mindframe in one screen and run something working in five minutes.

## Architectural decisions

1. **Single file edit.** Only `README.md` at the repo root changes. Demos `README.md` stays as-is (it's already up to date through Day 11).
2. **Keep the existing ASCII diagram.** It's accurate and concise; replacing it would be cosmetic churn.
3. **No marketing copy, no future-tense promises.** The README describes what's in the repo today.
4. **Quickstart is a copy-paste-runnable Python snippet.** It uses public API only — `AnthropicLLMClient`, `Brain`, `StateStore`, `Harness`, `Agent`, `Cortex`, `MindState`, `AppTool`. Compiles under mypy --strict if dropped into a `.py`.
5. **API surface map is a flat list.** One bullet per public name; one-line description; group by file.
6. **Demos section points at `demos/README.md`.** Don't duplicate.
7. **Status line is concrete.** "Days 1-11 of a 14-day build window complete" — replaces the vague "pre-alpha, day 1 of 14".

## File layout

### `README.md` (rewritten)

Order of sections:

1. **Title + tagline.** Existing one-line tagline stays.
2. **Diagram.** Existing ASCII art stays.
3. **What this is** — 2-3 paragraphs. State regeneration vs. autoregressive history; the bet; what it solves (long horizons, drift) and what it doesn't (short interactive chats).
4. **Three-agent architecture** — short bullet list: Initializer (alignment), Agent (action), Cortex (reflection).
5. **Schema v1 (frozen)** — explain that `MindState{goal: str, mindstate: str}` is intentionally minimal and frozen for the duration of the build window.
6. **Install** — the `uv` commands.
7. **Quickstart** — runnable code block.
8. **Demos** — link to `demos/README.md`; one-line summary of `grid/compare` and `grid/interactive`.
9. **Public API** — flat bullet list, grouped by module.
10. **Comparison & analytics** — short paragraph on `BaselineHarness` + `compare_runs`/`summarize_run`/`load_calls`.
11. **Status** — Days 1-11 complete, current commit, what's left in the window.
12. **License.** MIT (already in `pyproject.toml`).

## Verification

- `uv run pytest -q` — 133 passed + 1 skipped (no test changes).
- `uv run ruff check src tests demos` — clean.
- `uv run mypy --strict src tests demos` — clean.
- `rg -i "pareto|nsga|smote|imbalanced|minority class" .` excluding `.venv` — zero matches.
- Quickstart snippet from the README, copied into a scratch file, type-checks under mypy --strict against the locked imports. (Manual sanity check; not in CI.)
- Single `Day 12: top-level README + quickstart` commit on top of `708990d`.

## Out of scope

- Logo, badges, social cards.
- Detailed API reference (docstrings cover that).
- Changelog (commit log covers that).
- Contributing / code-of-conduct boilerplate.
- Pareto-prospector references — repo 3 doesn't exist yet from this repo's perspective.
- Demos `README.md` edits.
