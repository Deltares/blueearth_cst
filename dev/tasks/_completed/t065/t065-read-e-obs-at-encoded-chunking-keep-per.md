---
title: Keep per-source catalog roots in chunk alignment (E-OBS chunking ruled out)
type: todo-item
sequence: 65
status: closed
area: pipeline
queue:
created: 2026-12-02
updated: 2026-12-02
branch: chore/t065
outcome: shipped
closed_at: '2026-12-02T18:28:58.964452+00:00'
result: Chunk alignment keeps per-source catalog roots (2cee8548, merged ea1e5b14);
  regression test on real HydroMT. E-OBS chunk over-read ruled out by probe (eobs-chunk-probe.md).
last_event: 1
---

> [!note] Overview
> **Problem** — `_align_chunks_to_store` rebuilt the catalog through `to_dict()`/`from_dict()`, which re-roots every relative URI on the last catalog's root (t046). The Ruhr 30-year trial hit it: with separate ERA5 and E-OBS overlays, era5 resolved under the E-OBS folder and WF0 failed. A suspected E-OBS chunk over-read was tested and ruled out ([probe](eobs-chunk-probe.md)).
>
> **Outcome** — Chunk alignment sets `chunks: {}` on per-source copies, so each entry keeps its own catalog root regardless of order; a real-HydroMT regression test covers it.
>
> **Size and unknowns** — Small. Historical-extraction pin re-recorded as no-numerical-change (revision 3 kept).

## Progress

- [x] Per-source copy in `_align_chunks_to_store` (fixes t046)
- [x] E-OBS encoded-chunk read probed: no gain, identical values; extractor left unchanged
- [x] Tests (95 passed), method pin re-recorded, ruff clean
- [x] Landed on main

## Work location

- Landed on `main` at merge `ea1e5b14` (implementation `2cee8548`); former session `session-2`, branch `chore/t065` (deleted after ancestry check). Land gate: `test_extract_historical_climate.py` + `test_method_pins.py`, 49 passed.

## Closure history
<!-- todoboard:closure-history -->
```json
[
  {
    "event": 1,
    "at": "2026-12-02T18:28:58.964452+00:00",
    "action": "close",
    "result": "Chunk alignment keeps per-source catalog roots (2cee8548, merged ea1e5b14); regression test on real HydroMT. E-OBS chunk over-read ruled out by probe (eobs-chunk-probe.md).",
    "outcome": "shipped",
    "prior_state": "active"
  }
]
```
