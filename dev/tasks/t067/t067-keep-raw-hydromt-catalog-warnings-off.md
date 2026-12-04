---
title: Keep raw HydroMT catalog warnings off the run console
type: todo-item
sequence: 67
status: active
area: pipeline
queue:
created: 2026-12-05
updated: 2026-12-05
---

> [!note] Overview
> **Problem** — With stacked project catalogs, the run command prints HydroMT's raw 'overwriting data source' records between workflows, dozens of lines per run, although the console style says declared overlays are stated once and those warnings leave the console.
>
> **Outcome** — A whole run shows no raw library log record on the console: declared overlay overwrites stay in the logs only, any other library record prints in the house row format, and the catalog overlay row is bounded per catalog.
>
> **Size and unknowns** — Small: the muting exists but covers one block of the run command. Unknown: whether the fix touches pinned shared modules and so needs method pins re-recorded.

## Progress

Next: Reproduce with a rapid dry run and list the sites that print raw records.

- [ ] S1 Trace every console site that prints a raw library record in a rapid dry run
- [ ] S2 Declare overlays before the first catalog load and route run-command output through the house format
- [ ] S3 Bound the catalog overlay row per catalog
- [ ] S4 Update the console style reference and changelog; verify with a rapid dry run
