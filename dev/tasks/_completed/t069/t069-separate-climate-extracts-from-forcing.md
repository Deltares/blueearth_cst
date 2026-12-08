---
title: Separate historical climate extracts from forcing preparation
type: todo-item
sequence: 69
status: closed
area: pipeline
queue:
created: 2026-12-06
updated: 2026-12-08
outcome: shipped
closed_at: '2026-12-08T00:08:58.576870+00:00'
result: 'Landed ca58f0a0: WF0 analyses native source extracts in data/climate/analysis;
  forcing stores live in models/hydrology/source_forcing and are prepared from those
  extracts; staging writes coverage records and extraction names staged-coverage deficits;
  CHIRPS reads 315 s -> 4 s; source-clipped stores serve later windows; dry runs plan
  against the staged execution config. Gabon-Ntoum gate: forcing, orography and WF0
  tables equal the 730fe06a baseline apart from provenance columns; reuse across trials
  verified. Fast tier 6667 passed, contract 235 passed.'
last_event: 1
---

> [!note] Overview
> **Problem** — Historical analysis can assemble mixed CHIRPS and ERA5 forcing because it shares a store contract with the model workflows.
>
> **Outcome** — Reuse source-specific study extracts across trials, prepare mixed fields only for forcing consumers, and verify local extraction performance.
>
> **Size and unknowns** — Medium. Confirm compatibility of retained forcing stores and measure the full-period cost of local CHIRPS reads and writes.

## Progress

Next: Use the reviewed brief to pin the Gabon-Ntoum baseline and inventory the required source inputs before changing store declarations.

- [ ] S1 Define source extract coverage and cache identity and establish the Gabon-Ntoum baseline.
- [ ] S2 Decouple historical analysis from forcing assembly and reuse staged source extracts in downstream preparation.
- [ ] S3 Benchmark local CHIRPS and verify source diagnostics, cache reuse, and Wflow forcing parity.

## Refs

- [Implementation brief](brief.md)

## Closure history
<!-- todoboard:closure-history -->
```json
[
  {
    "event": 1,
    "at": "2026-12-08T00:08:58.576870+00:00",
    "action": "close",
    "result": "Landed ca58f0a0: WF0 analyses native source extracts in data/climate/analysis; forcing stores live in models/hydrology/source_forcing and are prepared from those extracts; staging writes coverage records and extraction names staged-coverage deficits; CHIRPS reads 315 s -> 4 s; source-clipped stores serve later windows; dry runs plan against the staged execution config. Gabon-Ntoum gate: forcing, orography and WF0 tables equal the 730fe06a baseline apart from provenance columns; reuse across trials verified. Fast tier 6667 passed, contract 235 passed.",
    "outcome": "shipped",
    "prior_state": "backlog"
  }
]
```
