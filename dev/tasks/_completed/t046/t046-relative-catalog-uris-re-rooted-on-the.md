---
title: Relative catalog URIs re-rooted on the last catalog root
type: todo-item
sequence: 46
status: closed
area: pipeline
queue:
created: 2026-11-29
updated: 2026-12-02
outcome: shipped
closed_at: '2026-12-02T18:29:01.863412+00:00'
result: 'Fixed by t065 (2cee8548): _align_chunks_to_store copies sources instead of
  the to_dict/from_dict round trip; overlay order no longer re-roots entries.'
last_event: 1
---

> [!note] Overview
> **Problem** — _align_chunks_to_store re-roots relative uris on the last catalog root, so a project overlay catalog listed after the base catalog resolves its files under the wrong root (found in t044 Phase 4; workaround: list the project catalog first).
>
> **Outcome** — Each entry resolves relative URIs against its own catalog's root regardless of catalog order.
>
> **Size and unknowns** — Small; confirm against HydroMT root semantics

## Progress

- [ ] <first step>

## Closure history
<!-- todoboard:closure-history -->
```json
[
  {
    "event": 1,
    "at": "2026-12-02T18:29:01.863412+00:00",
    "action": "close",
    "result": "Fixed by t065 (2cee8548): _align_chunks_to_store copies sources instead of the to_dict/from_dict round trip; overlay order no longer re-roots entries.",
    "outcome": "shipped",
    "prior_state": "backlog"
  }
]
```
