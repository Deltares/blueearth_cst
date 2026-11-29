---
title: Coarse model grid fragments the basin and misplaces the automatic outlet
type: todo-item
sequence: 47
status: active
branch: fix/t047
area: pipeline
queue:
created: 2026-11-29
updated: 2026-11-29
---

> [!note] Overview
> **Problem** — germany-ruhr at basin.resolution 0.0333333: the upscaled LDD has 8 pits, the automatic outlet lands on a side pit (6.9167, 51.3833) draining 318 of 508 cells, villigst snaps to a 54-cell branch, 83 river cells fall outside the subcatchment, and Wflow fails with BoundsError in update_lateral_inflow!.
>
> **Outcome** — Model build either keeps one basin pit and places the automatic outlet on the main-stem outlet at any supported resolution, or refuses the resolution with a clear message before Wflow runs.
>
> **Size and unknowns** — Medium; separate HydroMT upscaling behaviour from toolbox outlet placement

## Progress

Next: Land the verified branch when requested.

- [x] Reject a parent basin with multiple outlet cells during shared spatial preparation.
- [x] Verify the refusal on the retained Ruhr grid at 0.0333333 and run the focused spatial and model tests.

## Work location

- Session `session-3`, branch `fix/t047`, commit `c3e3a486`.
- The retained Ruhr grid reported eight outlet cells. All 80 focused tests, scoped Ruff checks and method-pin checks passed.
