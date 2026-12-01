---
title: Code identity digests must ignore line endings
type: todo-item
sequence: 58
status: active
area: pipeline
queue:
created: 2026-12-01
updated: 2026-12-01
---

> [!note] Overview
> **Problem** — The climate-index implementation_digest hashes raw file bytes (file_sha256), so a checkout with other line endings marks valid index results stale and recomputes them; other code-byte digests may share the defect.
>
> **Outcome** — Every digest of source code or text used for identity, reuse or staleness hashes newline-normalized text; existing records stay valid where the normalized content is unchanged.
>
> **Size and unknowns** — <Small, Medium or Large, then the main unknown>

## Progress

- [ ] <first step>
