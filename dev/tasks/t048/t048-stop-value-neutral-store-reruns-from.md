---
title: Stop value-neutral store reruns from cascading into WF1 forcing and Wflow runs
type: todo-item
sequence: 48
status: backlog
area: pipeline
queue:
created: 2026-11-29
updated: 2026-11-29
---

> [!note] Overview
> **Problem** — After t044 a cache-served store rerun reads no sources, but Snakemake 9.6.2 still touches the update() output and schedules 1.09 forcing preparation and 1.13 Wflow (about 39 s + 167 s per forcing set on test_local); checkout-path params (data_catalog, driver) also rerun WF1 when the same project runs from another checkout (t044 Phase 5 audit).
>
> **Outcome** — WF1 forcing and historical runs rerun only when forcing values or model inputs change: value-keyed consumer edges (e.g. ancient() plus a content stamp) and path-free params.
>
> **Size and unknowns** — Medium; keep genuine store changes visible while hiding no-op rewrites

## Progress

- [ ] <first step>
