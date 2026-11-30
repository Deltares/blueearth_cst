---
title: Coarse model grid fragments the basin and misplaces the automatic outlet
type: todo-item
sequence: 47
status: closed
branch: main
area: pipeline
queue:
created: 2026-11-29
updated: 2026-11-30
outcome: shipped
closed_at: '2026-11-30T06:56:51.475724+00:00'
result: Landed at b6ad8e90. The spatial build rejects fragmented parent basins before
  Wflow and reports the basin, resolution, and outlet count. The retained Ruhr grid
  reported eight outlets. All 117 focused landing tests passed.
last_event: 1
---

> [!note] Overview
> **Problem** — germany-ruhr at basin.resolution 0.0333333: the upscaled LDD has 8 pits, the automatic outlet lands on a side pit (6.9167, 51.3833) draining 318 of 508 cells, villigst snaps to a 54-cell branch, 83 river cells fall outside the subcatchment, and Wflow fails with BoundsError in update_lateral_inflow!.
>
> **Outcome** — Model build either keeps one basin pit and places the automatic outlet on the main-stem outlet at any supported resolution, or refuses the resolution with a clear message before Wflow runs.
>
> **Size and unknowns** — Medium; separate HydroMT upscaling behaviour from toolbox outlet placement

## Progress

- [x] Reject a parent basin with multiple outlet cells during shared spatial preparation.
- [x] Verify the refusal on the retained Ruhr grid at 0.0333333 and run the focused spatial and model tests.

## Work location

- Landed on `main` at `b6ad8e90` from `fix/t047` in `session-3` (verified implementation commit `a4f2fd7a`).
- The retained Ruhr grid reported eight outlet cells. All 80 focused tests, scoped Ruff checks and method-pin checks passed. The synchronized landing candidate passed 117 focused tests and all five method-pin checks.

## Closure history
<!-- todoboard:closure-history -->
```json
[
  {
    "event": 1,
    "at": "2026-11-30T06:56:51.475724+00:00",
    "action": "close",
    "result": "Landed at b6ad8e90. The spatial build rejects fragmented parent basins before Wflow and reports the basin, resolution, and outlet count. The retained Ruhr grid reported eight outlets. All 117 focused landing tests passed.",
    "outcome": "shipped",
    "prior_state": "active"
  }
]
```
