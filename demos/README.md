# mindframe demos

Self-contained, runnable examples that exercise the mindframe library
end-to-end against the real Anthropic API.

## `grid/` — 5x5 grid navigation (head-to-head)

A small navigation task with `look_around()` and `move(direction)`
tools. The script runs the mindframe agent (Agent + Cortex via
`Harness`) and the baseline agent (`BaselineHarness`) back-to-back on
the same initial `MindState`, both writing to a shared
`TrajectoryLogger`, and prints a side-by-side summary of turns, finish
text, final grid, token totals, and the head-to-head deltas.

### Setup

1. Create a `.env` file at the repo root with:
   ```
   ANTHROPIC_API_KEY=sk-ant-...
   ```

### Run

```
uv run python -m demos.grid.compare
```

### Output

The script prints, for each side:
- Turns taken and the agent's `finish` summary.
- Final grid (player marker `@`, walls `#`, start `S`, goal `G`).
- Token totals, cache hit ratio, mean latency.

Then a `DELTAS` block (`baseline - mindframe`) for each metric.

### Cost

Typical runs use ~10-30k tokens. With prompt caching on Sonnet 4.6
that's well under $0.10 per run.

### Notes

- All artifacts live in `demos/.workspace/` (gitignored): the brain
  directory, state-store snapshots, and the trajectory duckdb file.
- The demo intentionally skips Initializer (which is human-in-the-loop)
  and inlines its own two-side orchestration rather than calling
  `mindframe.run_comparison`, because the grid agent's position is
  mutable state held by the tool handlers and `run_comparison` shares
  one tool list across both sides.

## `grid/interactive` — Initializer-then-Harness alignment loop

A CLI script that walks the operator through the alignment phase:
`Initializer` chats with you against the real Anthropic API to agree on
a `MindState{goal, mindstate}` for the grid task. Once you submit, you
can drop straight into the Harness loop on that mindstate.

### Setup

Same as `grid/compare` — `ANTHROPIC_API_KEY` in `.env` at repo root.

### Run

```
uv run python -m demos.grid.interactive
```

### Output

The script prints `[initializer]> ...` for each Initializer turn and
prompts you with `you> ` for replies. After `submit_mindstate`, the
agreed `MindState` is printed and you're asked whether to run the
Harness on it. If yes, the Harness output (step count, finish summary,
final grid) is printed.

### Cost

Typical alignment runs use 4-10 conversation turns; the optional
Harness run adds another ~10-15 LLM calls. Total ~10-30k tokens; well
under $0.10 per session with Sonnet 4.6 prompt caching.

### Notes

- Trajectory rows from both phases land in the same
  `demos/.workspace/trajectories.duckdb` under run_ids
  `interactive-<ts>-init` and `interactive-<ts>-mindframe`.
- Brain writes from Initializer persist; subsequent runs may benefit
  from prior alignment context. Wipe `demos/.workspace/brain/` for a
  clean slate.
- `Ctrl+C` at any prompt aborts cleanly.
