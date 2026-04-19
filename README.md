# mindframe

Agent harness where context is regenerated from structured state each turn, not accumulated from conversation history.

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

## Why

*(placeholder)*

## How to install

*(placeholder)*

## How to use

*(placeholder)*

## How to extend

*(placeholder)*

## Baselines for comparison

*(placeholder)*

---

Status: pre-alpha, day 1 of 14.
