---
title: Stop WF0/WF1 alternation reruns of plot_basin_map and era5 extraction
type: todo-item
sequence: 63
status: active
area: pipeline
queue:
created: 2026-12-02
updated: 2026-12-02
---

> [!note] Overview
> **Problem** — Each WF0/WF1 alternation reruns plot_basin_map (observations staged only for build_model) and the era5 extraction (WF0's per-source rule carries an extraction_script param WF1 lacks).
>
> **Outcome** — Observations staged in every workflow that includes basin_overview.smk; symmetric extraction params; alternating WF0/WF1 schedules neither rule.
>
> **Size and unknowns** — Small; whether staging changes WF3/WF4 identity

## Progress

- [ ] <first step>
