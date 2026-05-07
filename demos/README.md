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
