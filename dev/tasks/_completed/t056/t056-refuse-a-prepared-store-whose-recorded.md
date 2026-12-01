---
title: Refuse a prepared store whose recorded recipe contradicts the configured forcing
  set
type: todo-item
sequence: 56
status: closed
area: pipeline
queue:
created: 2026-12-01
updated: 2026-12-01
outcome: shipped
closed_at: '2026-12-01T18:17:40.545600+00:00'
result: Prepared-store admission refuses a store whose recorded forcing_extraction
  contradicts the configured recipe (result-relevant fields); unrecorded stores admitted
  with a notice (landed 2eb4a69e).
last_event: 1
---

> [!note] Overview
> **Problem** — Prepared-store admission checks coverage and contract but not the store's recorded forcing_extraction; germany-ruhr's eobs_full (E-OBS temperature) admitted a store recording ERA5 temperature/PET, so WF0 labelled ERA5 values as E-OBS.
>
> **Outcome** — Admission compares the store's recorded forcing_extraction (when present) with the configured recipe and refuses a mismatch naming both; a store without a record is admitted with a one-row notice.
>
> **Size and unknowns** — <Small, Medium or Large, then the main unknown>

## Progress

- [ ] <first step>

## Closure history
<!-- todoboard:closure-history -->
```json
[
  {
    "event": 1,
    "at": "2026-12-01T18:17:40.545600+00:00",
    "action": "close",
    "result": "Prepared-store admission refuses a store whose recorded forcing_extraction contradicts the configured recipe (result-relevant fields); unrecorded stores admitted with a notice (landed 2eb4a69e).",
    "outcome": "shipped",
    "prior_state": "backlog"
  }
]
```
