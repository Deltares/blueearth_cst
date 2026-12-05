---
title: Keep raw HydroMT catalog warnings off the run console
type: todo-item
sequence: 67
status: closed
area: pipeline
queue:
created: 2026-12-05
updated: 2026-12-05
outcome: shipped
closed_at: '2026-12-05T01:29:13.121000+00:00'
result: Run console shows no raw HydroMT catalog records; declared overlays stay in
  logs, the overlay setting is bounded per catalog, full list in console.log. Landed
  at 391fe9a6 (2726e745, 3f482ead, fc1e4880); gate evidence in the note.
last_event: 1
---

> [!note] Overview
> **Problem** — With stacked project catalogs, the run command prints HydroMT's raw 'overwriting data source' records between workflows, dozens of lines per run, although the console style says declared overlays are stated once and those warnings leave the console.
>
> **Outcome** — A whole run shows no raw library log record on the console: declared overlay overwrites stay in the logs only, any other library record prints in the house row format, and the catalog overlay row is bounded per catalog.
>
> **Size and unknowns** — Small: the muting exists but covers one block of the run command. Unknown: whether the fix touches pinned shared modules and so needs method pins re-recorded.

## Progress

- [x] S1 Trace every console site that prints a raw library record in a rapid dry run — admission, rechecks and each Snakefile parse.
- [x] S2 Declare overlays before the first catalog load and route run-command output through the house format — `2726e745`, `fc1e4880`.
- [x] S3 Bound the catalog overlay row per catalog — `2726e745`; full list at the end of `logs/<execution>/console.log`.
- [x] S4 Update the console style reference and changelog; verify with a rapid dry run — `3f482ead`; 0 warning lines, down from 182.

## Work location

Current: primary checkout, `main`. Implementation: session-2, `fix/t067`, landed at `391fe9a6`.

## Evidence

- Rapid preview (`scripts/run_workflows.py ... -- --dry-run`, three stacked catalogs) after the fix: no `overwriting data source` line and no raw library record on the console; the overlay setting shows two bounded rows.
- Landing candidate `fc1e4880`: fast tier 6631 passed and 1 failed; contract cases through the owned launchers 16 passed. The failure, `tests/test_text_digests.py::test_every_raw_file_hash_is_classified`, also fails on `main` without this change: commit `0d15a8d7` added an unregistered file hash in `blueearth_cst/model/plot_map_forcing.py`.
- Not exercised by a real run: delta-change scenario runs (covered by a test) and the simulation-step sites of a real run.

## Closure history
<!-- todoboard:closure-history -->
```json
[
  {
    "event": 1,
    "at": "2026-12-05T01:29:13.121000+00:00",
    "action": "close",
    "result": "Run console shows no raw HydroMT catalog records; declared overlays stay in logs, the overlay setting is bounded per catalog, full list in console.log. Landed at 391fe9a6 (2726e745, 3f482ead, fc1e4880); gate evidence in the note.",
    "outcome": "shipped",
    "prior_state": "active"
  }
]
```
