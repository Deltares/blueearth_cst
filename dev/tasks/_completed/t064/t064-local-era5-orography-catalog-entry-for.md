---
title: Local era5_orography catalog entry for WF0/WF1
type: todo-item
sequence: 64
status: closed
branch: main
area: pipeline
queue:
created: 2026-12-02
updated: 2026-12-04
outcome: shipped
closed_at: '2026-12-04T20:44:57.238946+00:00'
result: Added a local-only ERA5 orography overlay generator with the vendored reader.
  Verified HydroMT resolution, geopotential conversion and WF4 preparation with seven
  passing tests. Landed in 45564c4d.
last_event: 1
---

> [!note] Overview
> **Problem** — WF0 0.03c/0.04 and WF1 1.03d read era5_orography from P: although a local copy exists as WF4's content-addressed binding.
>
> **Outcome** — A catalog-level staged or overlay entry that WF0-WF4 all bind, so no workflow depends on another's product and P: is not read.
>
> **Size and unknowns** — Medium; staging design and identity impact

## Progress

- [x] Generate a local-only catalog overlay for an explicitly staged ERA5 orography file.
- [x] Verify HydroMT source resolution and WF4 preparation with the overlay.

## Work location

Landed on `main` in `45564c4d` from `session-1` (`chore/t064`, implementation commit `935435d4`).

## Verification

Scoped Ruff lint and format checks passed. `python -m pytest -q tests/test_staged_catalog.py tests/test_wf4_preparation_v2.py` passed all seven tests. HydroMT resolved the same staged input from the local overlay that WF4 copied into its retained preparation. The test read the elevation through HydroMT and checked the geopotential conversion numerically. The command generated an overlay for the existing regional staging file, and `hydromt check -d` accepted it.

## Closure history
<!-- todoboard:closure-history -->
```json
[
  {
    "event": 1,
    "at": "2026-12-04T20:44:57.238946+00:00",
    "action": "close",
    "result": "Added a local-only ERA5 orography overlay generator with the vendored reader. Verified HydroMT resolution, geopotential conversion and WF4 preparation with seven passing tests. Landed in 45564c4d.",
    "outcome": "shipped",
    "prior_state": "active"
  }
]
```
