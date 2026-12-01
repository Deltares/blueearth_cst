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
> **Problem** — `delta_scenarios.py` still reads interval_end store stamps as days: the coverage check at :1055 refuses every source when the reference period starts at the window start; `apply_factors` month binning at :489 assigns each month's first day to the previous month; the historical slice at :1440 drops the window's last day.
>
> **Outcome** — The delta route bins through `interval_end.described_days`, like WF0/WF1 (t052) and the stochastic route (t054); delta collections re-key once, with owner agreement.
>
> **Size and unknowns** — Small; the unknown is whether the delta output axis keeps today's shape for WF4.

## Progress

- [ ] <first step>
