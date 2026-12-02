---
title: Read E-OBS at encoded chunking; keep per-source catalog roots
type: todo-item
sequence: 65
status: active
area: pipeline
queue:
created: 2026-12-02
updated: 2026-12-02
---

> [!note] Overview
> **Problem** — WF0/WF1 E-OBS extraction reads with the catalog's 100x100x100 dask chunks over one-day full-Europe HDF5 chunks (Ruhr WF1 1.03b: 27 GB read, 51 min for ~6 MB); the ERA5 path's chunk alignment rebuilds the catalog via to_dict() and re-roots relative URIs on the last catalog root (t046).
>
> **Outcome** — Both extractors read at the store's encoded chunking through one helper that preserves each source's root; E-OBS extraction from P: is bounded by the touched disk chunks.
>
> **Size and unknowns** — Small-medium. Unknown: E-OBS speed-up size; method-pin re-record class (expect no numerical change).

## Progress

Next: Claim a free session

- [ ] Shared helper copying sources with chunks {} and their own roots (fixes t046)
- [ ] Use it in extract_eobs_store.py
- [ ] Tests; re-record method pins
- [ ] Before/after timing: 2 years Ruhr E-OBS rr from P:
- [ ] Land; close t046 as covered
