---
title: 'Linux CI: reader-change test misses the raw-byte digest'
type: todo-item
sequence: 61
status: closed
area: pipeline
queue:
created: 2026-12-02
updated: 2026-12-02
outcome: shipped
closed_at: '2026-12-02T12:36:07.023565+00:00'
result: Reader-change test patches _reader_digest so it refuses on LF and CRLF checkouts;
  landed on main
last_event: 1
---

> [!note] Overview
> **Problem** — test_reader_source_change_requires_new_experiment patches only response_reader_revision; on an LF checkout the raw-byte digest still matches, so CI ubuntu fails (run 46876837546).
>
> **Outcome** — The test simulates a reader source change on every checkout; CI is green on both platforms.
>
> **Size and unknowns** — Small; test-only.

## Progress

- [ ] <first step>

## Closure history
<!-- todoboard:closure-history -->
```json
[
  {
    "event": 1,
    "at": "2026-12-02T12:36:07.023565+00:00",
    "action": "close",
    "result": "Reader-change test patches _reader_digest so it refuses on LF and CRLF checkouts; landed on main",
    "outcome": "shipped",
    "prior_state": "active"
  }
]
```
