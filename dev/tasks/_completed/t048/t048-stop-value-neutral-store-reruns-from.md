---
title: Stop value-neutral store reruns from cascading into WF1 forcing and Wflow runs
type: todo-item
sequence: 48
status: closed
branch: main
area: pipeline
queue:
created: 2026-11-29
updated: 2026-11-30
outcome: shipped
closed_at: '2026-11-30T06:50:08.711371+00:00'
result: Landed at 251514ee. Unchanged store rewrites skip forcing preparation and
  Wflow. Real rainfall changes reach both in one invocation. Rapid ERA5, model-update
  scheduling, checkout reuse, and the landing tests passed.
last_event: 1
---

> [!note] Overview
> **Problem** — After t044 a cache-served store rerun reads no sources, but Snakemake 9.6.2 still touches the update() output and schedules 1.09 forcing preparation and 1.13 Wflow (about 39 s + 167 s per forcing set on test_local); checkout-path params (data_catalog, driver) also rerun WF1 when the same project runs from another checkout (t044 Phase 5 audit).
>
> **Outcome** — WF1 forcing and historical runs rerun only when forcing values or model inputs change: value-keyed consumer edges (e.g. ancient() plus a content stamp) and path-free params.
>
> **Size and unknowns** — Medium; keep genuine store changes visible while hiding no-op rewrites

## Progress

- [x] Compare the completed climate and orography contents before rebuilding historical forcing.
- [x] Stabilize paths to toolbox configuration and the Wflow driver across checkouts.
- [x] Verify no-op and changed ERA5 store runs, model-update scheduling, and checkout reuse.

## Work location

- Landed on `main` at `251514ee` from `fix/t048` in `session-1` (verified implementation commit `eb222656`).
- Rapid ERA5 qualification preserved forcing and response outputs after a no-op store rewrite and rebuilt them in the same invocation after a rainfall edit. The model-update dry run scheduled forcing and Wflow. The checkout round trip scheduled zero jobs using identical source bytes and retained Snakemake metadata.
- 101 focused contract tests, 78 forcing and model tests, scoped Ruff and method pins passed. The synchronized candidate differed from the rapid-qualified commit only in board files. The 24 landing tests passed.

## Closure history
<!-- todoboard:closure-history -->
```json
[
  {
    "event": 1,
    "at": "2026-11-30T06:50:08.711371+00:00",
    "action": "close",
    "result": "Landed at 251514ee. Unchanged store rewrites skip forcing preparation and Wflow. Real rainfall changes reach both in one invocation. Rapid ERA5, model-update scheduling, checkout reuse, and the landing tests passed.",
    "outcome": "shipped",
    "prior_state": "active"
  }
]
```
