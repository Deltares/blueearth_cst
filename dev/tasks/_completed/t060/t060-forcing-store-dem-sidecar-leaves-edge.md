---
title: Forcing-store DEM sidecar leaves edge cells empty
type: todo-item
sequence: 60
status: closed
area: pipeline
queue:
created: 2026-12-02
updated: 2026-12-02
outcome: shipped
closed_at: '2026-12-02T11:59:55.085168+00:00'
result: Guard against DEM reads that miss store edge cells landed in 12221e42; cause
  was already fixed by 11fa0472; Ruhr prepared store kept as is (owner option 3)
last_event: 1
---

> [!note] Overview
> **Problem** — The target-grid DEM (orography.nc) beside companion-forcing stores has empty edge rows/columns (Ruhr E-OBS: south row and west column; Gabon CHIRPS: north row), so lapse-corrected temperature on those cells is wrong and can skew shared map classes.
>
> **Outcome** — Every target cell of the forcing grid gets a finite elevation; the cause is fixed in extraction with a test, and existing affected stores are listed.
>
> **Size and unknowns** — Small; unknown whether the cause is the 1-DEM-cell clip buffer or grid alignment/orientation.

## Progress

- [ ] <first step>

## Closure history
<!-- todoboard:closure-history -->
```json
[
  {
    "event": 1,
    "at": "2026-12-02T11:59:55.085168+00:00",
    "action": "close",
    "result": "Guard against DEM reads that miss store edge cells landed in 12221e42; cause was already fixed by 11fa0472; Ruhr prepared store kept as is (owner option 3)",
    "outcome": "shipped",
    "prior_state": "active"
  }
]
```
