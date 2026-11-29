---
title: 'Permissive data reuse: admit data by checks, not hashes'
type: todo-item
sequence: 44
status: closed
area: pipeline
queue:
created: 2026-11-29
updated: 2026-11-29
outcome: shipped
closed_at: '2026-11-29T19:14:05.229928+00:00'
result: 'Landed at 876d63a4: reuse and admission by value keys, coverage and data
  contracts; external data routes. test-fast 6433 passed, test-contract green. Follow-ups
  t045-t049.'
last_event: 2
---

> [!note] Overview
> **Problem** — Historical climate stores and CMIP6 slices are keyed on exact polygon and code-closure hashes, so a Wflow resolution change or a plumbing edit re-extracts (3.5 h for the Ruhr case) and user-processed data cannot be admitted.
>
> **Outcome** — Reuse and admission decide on what can change values (source entry, method revision, key packages, settings) plus spatial/temporal coverage and data-contract checks; resolution changes re-extract nothing; user data enter through catalog entries and the same checks.
>
> **Size and unknowns** — Large; slice-equals-fresh guarantee per recipe and Snakemake rerun-trigger change are the main unknowns

## Progress

The plan was revised after the external review (GPT-6.2-astra, high, verdict "redesign"). The rerun-trigger change was dropped in favour of cache-first producer jobs; phases follow [design revision 2](design.md) §8.

- [x] Phase 0: design and external review; policy text in the owner references (landed with Phase 1 docs)
- [x] Phase 1: historical stores — `historical-extraction` revision 2, record `/3` with resolved bindings, shared `admit_historical`, per-output-cell footprints, `update()` outputs with cache-first store jobs, adoption of equivalent `/2` ERA5 stores
- [x] Phase 2: CMIP6 raw slices — identity without the polygon, native-axis containment (Gaussian grids), cache-first fetch, consumers and staging moved
- [x] Phase 3: WF3 `netcdf-content/2` without region labels; WF0 map reference on resolved bindings
- [x] Phase 4: external routes — `prepared_store_dir`, user projection catalog, `delta_change.factors_path`, declared project-catalog precipitation source
- [x] Phase 5: observations acceptance tests across trials and region changes; WF1 forcing audit
- [ ] Land on `main` after `test-fast` and `test-contract` on the rebased candidate

Follow-ups: [t045](../../t045/) user datasets in WF0 and as companions; [t046](../../t046/) catalog URI re-rooting; [t047](../../t047/) coarse-grid outlet placement; [t048](../../t048/) WF1 cascade after value-neutral store reruns.

## Work location

- Session `session-1`, branch `chore/t044`, rebased onto `main` at `5ec44412` (25 commits).
- Accepted limits: a failed store job deletes its kept store (Snakemake cleanup); every pre-t044 store except equivalent native ERA5 `/2` stores re-extracts once; WF2 series re-reduce once (schema 7); plausibility guards `HISTORICAL_BOUNDS` are provisional sanity bounds; refresh a store by deleting its folder.

## Closure history
<!-- todoboard:closure-history -->
```json
[
  {
    "event": 1,
    "at": "2026-11-29T19:14:05.229928+00:00",
    "action": "close",
    "result": "Landed on main at 876d63a4 (28 commits): reuse and admission decide on value-affecting keys plus coverage and data contracts across historical stores, CMIP6 slices, WF3 and WF0 identities; external routes for prepared stores, user projection catalogs, change-factor files and catalog precipitation. Gates on 8ecfd151: test-fast 6433 passed; test-contract exit 0; post-rebase check 39 passed. Follow-ups t045-t048; identity redesign assessed in t049.",
    "outcome": "shipped",
    "prior_state": "active"
  },
  {
    "event": 2,
    "at": "2026-11-29T19:14:17.224538+00:00",
    "action": "correct",
    "result": "Landed at 876d63a4: reuse and admission by value keys, coverage and data contracts; external data routes. test-fast 6433 passed, test-contract green. Follow-ups t045-t049.",
    "target": 1
  }
]
```
