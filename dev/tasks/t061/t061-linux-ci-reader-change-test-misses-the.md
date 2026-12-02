---
title: "Linux CI: reader-change test misses the raw-byte digest"
type: todo-item
sequence: 61
status: active
area: pipeline
queue:
created: 2026-12-02
updated: 2026-12-02
---

> [!note] Overview
> **Problem** — test_reader_source_change_requires_new_experiment patches only response_reader_revision; on an LF checkout the raw-byte digest still matches, so CI ubuntu fails (run 46876837546).
>
> **Outcome** — The test simulates a reader source change on every checkout; CI is green on both platforms.
>
> **Size and unknowns** — Small; test-only.

## Progress

- [ ] <first step>
