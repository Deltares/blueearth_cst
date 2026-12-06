---
title: Separate historical climate extracts from forcing preparation
type: todo-item
sequence: 69
status: backlog
area: pipeline
queue:
created: 2026-12-06
updated: 2026-12-06
---

> [!note] Overview
> **Problem** — Historical analysis can assemble mixed CHIRPS and ERA5 forcing because it shares a store contract with the model workflows.
>
> **Outcome** — Reuse source-specific study extracts across trials, prepare mixed fields only for forcing consumers, and verify local extraction performance.
>
> **Size and unknowns** — Medium. Confirm compatibility of retained forcing stores and measure the full-period cost of local CHIRPS reads and writes.

## Progress

Next: Use the reviewed brief to pin the Gabon-Ntoum baseline and inventory the required source inputs before changing store declarations.

- [ ] S1 Define source extract coverage and cache identity and establish the Gabon-Ntoum baseline.
- [ ] S2 Decouple historical analysis from forcing assembly and reuse staged source extracts in downstream preparation.
- [ ] S3 Benchmark local CHIRPS and verify source diagnostics, cache reuse, and Wflow forcing parity.

## Refs

- [Implementation brief](brief.md)
