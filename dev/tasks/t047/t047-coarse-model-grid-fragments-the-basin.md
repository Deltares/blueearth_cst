---
title: Coarse model grid fragments the basin and misplaces the automatic outlet
type: todo-item
sequence: 47
status: backlog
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

- [ ] <first step>
