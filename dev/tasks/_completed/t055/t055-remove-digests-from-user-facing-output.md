---
title: Remove digests from user-facing output names and enforce the rule
type: todo-item
sequence: 55
status: closed
area: pipeline
queue:
created: 2026-12-01
updated: 2026-12-01
outcome: shipped
closed_at: '2026-12-01T17:35:23.496773+00:00'
result: Readable store and ancillary names (<source>_<window>_<forcing set>[_external]);
  one store per name with hardlink-protected replacement; require_readable_name check
  plus DAG-wide output-name contract test; naming doc updated.
last_event: 1
---

> [!note] Overview
> **Problem** — Historical store folders carry an extraction-fingerprint suffix (germany-ruhr eobs_20060101_20211231_e030506b0ca5_external) and data/climate/ancillary/<source>/<hex12>/ is digest-named, against dev-naming-conventions 'No digests in names outside _engine/'; nothing stops new producers from minting digest names.
>
> **Outcome** — Every user-facing output name is readable (forcing-set name, source, window); digests live in _engine records; one enforced check refuses digest-like path segments outside _engine/, with a test sweeping all declared outputs.
>
> **Size and unknowns** — <Small, Medium or Large, then the main unknown>

## Progress

- [ ] <first step>

## Closure history
<!-- todoboard:closure-history -->
```json
[
  {
    "event": 1,
    "at": "2026-12-01T17:35:23.496773+00:00",
    "action": "close",
    "result": "Readable store and ancillary names (<source>_<window>_<forcing set>[_external]); one store per name with hardlink-protected replacement; require_readable_name check plus DAG-wide output-name contract test; naming doc updated.",
    "outcome": "shipped",
    "prior_state": "active"
  }
]
```
