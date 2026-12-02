---
title: Forcing-store DEM sidecar leaves edge cells empty
type: todo-item
sequence: 60
status: active
area: pipeline
queue:
created: 2026-12-02
updated: 2026-12-02
---

> [!note] Overview
> **Problem** — The target-grid DEM (orography.nc) beside companion-forcing stores has empty edge rows/columns (Ruhr E-OBS: south row and west column; Gabon CHIRPS: north row), so lapse-corrected temperature on those cells is wrong and can skew shared map classes.
>
> **Outcome** — Every target cell of the forcing grid gets a finite elevation; the cause is fixed in extraction with a test, and existing affected stores are listed.
>
> **Size and unknowns** — Small; unknown whether the cause is the 1-DEM-cell clip buffer or grid alignment/orientation.

## Progress

- [ ] <first step>
