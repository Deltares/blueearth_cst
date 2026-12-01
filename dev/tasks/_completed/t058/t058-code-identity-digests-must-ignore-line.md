---
title: Code identity digests must ignore line endings
type: todo-item
sequence: 58
status: closed
area: pipeline
queue:
created: 2026-12-01
updated: 2026-12-01
outcome: shipped
closed_at: '2026-12-01T21:48:37.910737+00:00'
result: Identity, reuse and staleness digests of text hash newline-normalized content
  (provenance.text_sha256); WF4 evidence keys on normalized catalog + extraction revision;
  Snakefile param digests normalized; classification guard over all raw-hash sites;
  test subprocess output decoded as UTF-8.
last_event: 1
---

> [!note] Overview
> **Problem** — The climate-index implementation_digest hashes raw file bytes (file_sha256), so a checkout with other line endings marks valid index results stale and recomputes them; other code-byte digests may share the defect.
>
> **Outcome** — Every digest of source code or text used for identity, reuse or staleness hashes newline-normalized text; existing records stay valid where the normalized content is unchanged.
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
    "at": "2026-12-01T21:48:37.910737+00:00",
    "action": "close",
    "result": "Identity, reuse and staleness digests of text hash newline-normalized content (provenance.text_sha256); WF4 evidence keys on normalized catalog + extraction revision; Snakefile param digests normalized; classification guard over all raw-hash sites; test subprocess output decoded as UTF-8.",
    "outcome": "shipped",
    "prior_state": "active"
  }
]
```
