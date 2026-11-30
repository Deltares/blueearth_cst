---
title: Delta-change coverage check refuses interval_end stores at the window start
type: todo-item
sequence: 53
status: backlog
area: pipeline
queue:
created: 2026-11-30
updated: 2026-11-30
---

> [!note] Overview
> **Problem** — delta_scenarios.py:1055 compares the store's first stamp with the reference period's first day, so since t052 every source is refused when the reference period starts at the window start.
>
> **Outcome** — The coverage check compares described days (interval_end helper); delta collections re-key once, with owner agreement.
>
> **Size and unknowns** — <Small, Medium or Large, then the main unknown>

## Progress

- [ ] <first step>
