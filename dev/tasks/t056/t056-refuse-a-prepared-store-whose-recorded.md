---
title: Refuse a prepared store whose recorded recipe contradicts the configured forcing set
type: todo-item
sequence: 56
status: backlog
area: pipeline
queue:
created: 2026-12-01
updated: 2026-12-01
---

> [!note] Overview
> **Problem** — Prepared-store admission checks coverage and contract but not the store's recorded forcing_extraction; germany-ruhr's eobs_full (E-OBS temperature) admitted a store recording ERA5 temperature/PET, so WF0 labelled ERA5 values as E-OBS.
>
> **Outcome** — Admission compares the store's recorded forcing_extraction (when present) with the configured recipe and refuses a mismatch naming both; a store without a record is admitted with a one-row notice.
>
> **Size and unknowns** — <Small, Medium or Large, then the main unknown>

## Progress

- [ ] <first step>
