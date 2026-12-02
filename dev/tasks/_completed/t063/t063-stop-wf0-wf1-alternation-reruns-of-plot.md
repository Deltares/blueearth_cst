---
title: Stop WF0/WF1 alternation reruns of plot_basin_map and era5 extraction
type: todo-item
sequence: 63
status: closed
area: pipeline
queue:
created: 2026-12-02
updated: 2026-12-02
outcome: shipped
closed_at: '2026-12-02T16:45:43.325191+00:00'
result: 'Landed 81983336: observations staged by name for WF0+WF1; equal store params
  across WF0/WF1/WF3; WF1 map-candidate extractor binding fixed. Full gate passed
  on ed21e9a2.'
last_event: 1
---

> [!note] Overview
> **Problem** — Each WF0/WF1 alternation reruns plot_basin_map (observations staged only for build_model) and the era5 extraction (WF0's per-source rule carries an extraction_script param WF1 lacks).
>
> **Outcome** — Observations staged in every workflow that includes basin_overview.smk; symmetric extraction params; alternating WF0/WF1 schedules neither rule.
>
> **Size and unknowns** — Small; whether staging changes WF3/WF4 identity

## Progress

- [ ] <first step>

## Closure history
<!-- todoboard:closure-history -->
```json
[
  {
    "event": 1,
    "at": "2026-12-02T16:45:43.325191+00:00",
    "action": "close",
    "result": "Landed 81983336: observations staged by name for WF0+WF1; equal store params across WF0/WF1/WF3; WF1 map-candidate extractor binding fixed. Full gate passed on ed21e9a2.",
    "outcome": "shipped",
    "prior_state": "active"
  }
]
```
