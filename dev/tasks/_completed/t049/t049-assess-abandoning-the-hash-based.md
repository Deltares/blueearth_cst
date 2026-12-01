---
title: Assess abandoning the hash-based identity system
type: todo-item
sequence: 49
status: closed
area: pipeline
queue:
created: 2026-11-29
updated: 2026-12-01
outcome: shipped
closed_at: '2026-12-01T15:32:57.526341+00:00'
result: Permissive reuse adopted (t044); full replacement of the hash-based identity
  system not pursued. Assessment retained in the task folder.
last_event: 1
---

> [!note] Overview
> **Problem** — Content and code hashes decide reuse and identity across WF0-WF4 (collection, simulation and indicator ids, store records, CMIP6 digests, map references, method pins); they have caused repeated schema revisions, re-records and refusals since introduction.
>
> **Outcome** — A decision-ready assessment: evidence of the hash system's cost and benefit, alternatives from keep-and-relax to full replacement (named runs, explicit manifests, data contracts), migration cost and a recommendation.
>
> **Size and unknowns** — Medium; separating the guarantees users rely on from those nobody uses is the main unknown

## Progress

- [ ] <first step>

## Closure history
<!-- todoboard:closure-history -->
```json
[
  {
    "event": 1,
    "at": "2026-12-01T15:32:57.526341+00:00",
    "action": "close",
    "result": "Permissive reuse adopted (t044); full replacement of the hash-based identity system not pursued. Assessment retained in the task folder.",
    "outcome": "shipped",
    "prior_state": "active"
  }
]
```
