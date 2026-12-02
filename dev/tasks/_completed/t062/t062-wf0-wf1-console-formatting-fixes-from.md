---
title: WF0/WF1 console formatting fixes from the Ruhr run
type: todo-item
sequence: 62
status: closed
area: pipeline
queue:
created: 2026-12-02
updated: 2026-12-02
outcome: shipped
closed_at: '2026-12-02T14:48:04.055362+00:00'
result: '21 commits: WF0/WF1 console fixes 1-14,16,18-20,22-24 (comparison legends
  by recipe, gray observations, tree contract for validation/), 17 partial, 15 open;
  rerun defects (observations staging, extraction params) and orography source left
  for owner decision. Gate: test-fast 6573 passed + contract tests passed.'
last_event: 1
---

> [!note] Overview
> **Problem** — The 2026-12-02 Ruhr WF0-WF1 console shows raw HydroMT log lines, a repeated catalog-overwrite warning, mixed job/rule totals, wrong reuse paths, an unnamed warning count and WF1 settings that name only the default forcing set.
>
> **Outcome** — WF0 and WF1 console output follows the house style: one formatter for every row, correct totals, paths and markers, and settings that cover every forcing set.
>
> **Size and unknowns** — Medium; some rows come from HydroMT logging.

## Progress

- [ ] <first step>

## Closure history
<!-- todoboard:closure-history -->
```json
[
  {
    "event": 1,
    "at": "2026-12-02T14:48:04.055362+00:00",
    "action": "close",
    "result": "21 commits: WF0/WF1 console fixes 1-14,16,18-20,22-24 (comparison legends by recipe, gray observations, tree contract for validation/), 17 partial, 15 open; rerun defects (observations staging, extraction params) and orography source left for owner decision. Gate: test-fast 6573 passed + contract tests passed.",
    "outcome": "shipped",
    "prior_state": "active"
  }
]
```
