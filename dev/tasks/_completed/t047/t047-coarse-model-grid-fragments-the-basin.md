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
last_event: 3
outcome: shipped
closed_at: '2026-11-30T15:23:42.951420+00:00'
result: 'Round 2 landed cce187aa: on upscaled grids each parent basin mask follows
  the IHU-upscaled flow network (hydromt_wflow 1.0.2 basemaps.py:135-175 rule); germany-ruhr
  gives one outlet at 0.0333333 (517 cells, 4441 km2) and 0.0166667 (2069 cells, 4444
  km2), villigst on the river; masks equal hydromt_wflow hydrography() on the same
  domain cell for cell; native 1/120 outputs byte-identical. test-fast: 6445 passed,
  25 skipped, 1 xfailed.'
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
  },
  {
    "event": 2,
    "at": "2026-11-30T11:33:56.690567+00:00",
    "action": "reopen",
    "result": "The guard only refuses fragmented basins; derive the coarse basin mask from the upscaled flow network so any resolution delineates one outlet",
    "destination": "backlog"
  },
  {
    "event": 3,
    "at": "2026-11-30T15:23:42.951420+00:00",
    "action": "close",
    "result": "Round 2 landed cce187aa: on upscaled grids each parent basin mask follows the IHU-upscaled flow network (hydromt_wflow 1.0.2 basemaps.py:135-175 rule); germany-ruhr gives one outlet at 0.0333333 (517 cells, 4441 km2) and 0.0166667 (2069 cells, 4444 km2), villigst on the river; masks equal hydromt_wflow hydrography() on the same domain cell for cell; native 1/120 outputs byte-identical. test-fast: 6445 passed, 25 skipped, 1 xfailed.",
    "outcome": "shipped",
    "prior_state": "backlog"
  }
]
```
