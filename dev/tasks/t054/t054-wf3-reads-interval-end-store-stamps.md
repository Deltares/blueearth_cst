---
title: WF3 reads interval_end store stamps literally and loses the first year
type: todo-item
sequence: 54
status: active
area: pipeline
queue:
created: 2026-12-01
updated: 2026-12-01
---

> [!note] Overview
> **Problem** — generate_weather.R reads extract_historical.nc dates as days; since t052 the store spans 2006-01-02..2022-01-01, so weathergenr drops 2006 and a 16-year window yields 15 years (germany-ruhr WF3 fails: series must have at least 16 observations).
>
> **Outcome** — WF3 bins store stamps by the day they describe; a 16-year window gives 16 generator years.
>
> **Size and unknowns** — <Small, Medium or Large, then the main unknown>

## Progress

- [ ] <first step>
