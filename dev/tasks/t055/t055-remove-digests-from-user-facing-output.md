---
title: Remove digests from user-facing output names and enforce the rule
type: todo-item
sequence: 55
status: active
area: pipeline
queue:
created: 2026-12-01
updated: 2026-12-01
---

> [!note] Overview
> **Problem** — Historical store folders carry an extraction-fingerprint suffix (germany-ruhr eobs_20060101_20211231_e030506b0ca5_external) and data/climate/ancillary/<source>/<hex12>/ is digest-named, against dev-naming-conventions 'No digests in names outside _engine/'; nothing stops new producers from minting digest names.
>
> **Outcome** — Every user-facing output name is readable (forcing-set name, source, window); digests live in _engine records; one enforced check refuses digest-like path segments outside _engine/, with a test sweeping all declared outputs.
>
> **Size and unknowns** — <Small, Medium or Large, then the main unknown>

## Progress

- [ ] <first step>
