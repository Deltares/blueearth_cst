---
title: Admit user catalog datasets in WF0 comparison and as temperature/PET companions
type: todo-item
sequence: 45
status: closed
branch: main
area: pipeline
queue:
created: 2026-11-29
updated: 2026-12-04
outcome: shipped
closed_at: '2026-12-04T20:58:46.167363+00:00'
result: WF0 compares declared catalog rainfall. Canonical daily temperature and direct
  PET use the existing role checks and now track file signatures for reuse. Passed
  focused admission, shared producer and figure checks plus WF0/WF1 dry-runs. Landed
  in da0b53de.
last_event: 1
---

> [!note] Overview
> **Problem** — t044 admits a declared project-catalog entry only as historical precip_source for WF1/WF3; analyze_climate refuses it (about 20 files key diagnostics, figures and colours on dataset names) and temp/PET companions from a user entry are untested.
>
> **Outcome** — A declared catalog dataset can be compared in WF0 and used as temp_source or PET source, through the same admission contract.
>
> **Size and unknowns** — Medium; name-keyed WF0 plotting and diagnostics are the main unknown

## Progress

- [x] Bind declared catalog sources to WF0 comparison stores and preserve shared forcing stores.
- [x] Verify custom temperature and PET admission and record their file signatures for store reuse.
- [x] Check the WF0 and WF1 DAGs, run affected tests and document the supported configuration.

## Work location

Landed on `main` in `da0b53de` from `session-1` (`chore/t045`, implementation commit `9ad72964`).

## Verification

The focused catalog admission and shared-producer run passed 14 tests (`tests/test_catalog_sources.py` and `tests/test_climate_store_contract.py::test_wf0_and_wf1_share_declared_catalog_producers`). The affected configuration, forcing recipe, data reuse, WF0 diagnostic and climate store contract suites passed 344 tests. The final WF0 diagnostic suite passed 32 tests after adding the catalog-source seasonal plot fixture. The rainfall and temperature figures were visually inspected with synthetic inputs. Scoped Ruff and all method pins passed. `scripts/run_workflows.py --config <fixture> -- --dry-run` passed for separate WF0 and WF1 fixture configurations, with the catalog entry as a comparison candidate and active model forcing respectively. No basin-scale workflow execution was performed.

## Closure history
<!-- todoboard:closure-history -->
```json
[
  {
    "event": 1,
    "at": "2026-12-04T20:58:46.167363+00:00",
    "action": "close",
    "result": "WF0 compares declared catalog rainfall. Canonical daily temperature and direct PET use the existing role checks and now track file signatures for reuse. Passed focused admission, shared producer and figure checks plus WF0/WF1 dry-runs. Landed in da0b53de.",
    "outcome": "shipped",
    "prior_state": "active"
  }
]
```
