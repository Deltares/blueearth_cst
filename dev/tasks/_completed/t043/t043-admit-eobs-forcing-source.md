---
title: Admit E-OBS as a precipitation and temperature/PET forcing source
type: todo-item
sequence: 43
status: closed
area: data
queue:
created: 2026-11-27
updated: 2026-11-28
branch: feat/t043
outcome: shipped
closed_at: '2026-11-28T18:33:36.016978+00:00'
result: Landed E-OBS v31.0e historical and scenario forcing with both base catalogs
  at `5139c5e7`. Catalog reuse tracks selected readers. Ruhr qualification and Gabon-Ntoum
  extraction parity passed.
last_event: 1
---

> [!note] Overview
> **Problem** — E-OBS is in the catalog but excluded since P3-2a, so European cases cannot select it for precipitation or for temperature and PET.
>
> **Outcome** — Any supported precipitation source can be combined with ERA5 or E-OBS temperature and PET through climate.forcings, end to end from WF0 to WF4.
>
> **Size and unknowns** — Medium-large. Unknown whether every non-default precipitation/companion combination already works beyond the controlled fixtures.

## Progress

- [x] Confirm the design checkpoint in the brief.
- [x] Implement, verify and land per the brief.

## Work location

- Landed on `main` at `5139c5e7` from `feat/t043` in `session-3`.
- Ruhr qualification exercised historical forcing and scenario simulation. The Gabon-Ntoum ERA5 extraction matched the retained 1991–2020 values and coordinates, and the merged catalog scheduled no extraction jobs.

## Closure history
<!-- todoboard:closure-history -->
```json
[
  {
    "event": 1,
    "at": "2026-11-28T18:33:36.016978+00:00",
    "action": "close",
    "result": "Landed E-OBS v31.0e historical and scenario forcing with both base catalogs at `5139c5e7`. Catalog reuse tracks selected readers. Ruhr qualification and Gabon-Ntoum extraction parity passed.",
    "outcome": "shipped",
    "prior_state": "active"
  }
]
```
