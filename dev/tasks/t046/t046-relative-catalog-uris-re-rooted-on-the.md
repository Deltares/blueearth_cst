---
title: Relative catalog URIs re-rooted on the last catalog root
type: todo-item
sequence: 46
status: backlog
area: pipeline
queue:
created: 2026-11-29
updated: 2026-11-29
---

> [!note] Overview
> **Problem** — _align_chunks_to_store re-roots relative uris on the last catalog root, so a project overlay catalog listed after the base catalog resolves its files under the wrong root (found in t044 Phase 4; workaround: list the project catalog first).
>
> **Outcome** — Each entry resolves relative URIs against its own catalog's root regardless of catalog order.
>
> **Size and unknowns** — Small; confirm against HydroMT root semantics

## Progress

- [ ] <first step>
