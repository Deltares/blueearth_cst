---
title: WF3 reads interval_end store stamps literally and loses the first year
type: todo-item
sequence: 54
status: closed
area: pipeline
queue:
created: 2026-12-01
updated: 2026-12-01
outcome: shipped
closed_at: '2026-12-01T08:51:48.577718+00:00'
result: WF3 maps interval_end store stamps to described days after read (generate_weather.R);
  16-year window yields 16 generator years; stochastic-collection pin revision 2 (landed
  51667a58).
last_event: 1
---

> [!note] Overview
> **Problem** — generate_weather.R reads extract_historical.nc dates as days; since t052 the store spans 2006-01-02..2022-01-01, so weathergenr drops 2006 and a 16-year window yields 15 years (germany-ruhr WF3 fails: series must have at least 16 observations).
>
> **Outcome** — WF3 bins store stamps by the day they describe; a 16-year window gives 16 generator years.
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
    "at": "2026-12-01T08:51:48.577718+00:00",
    "action": "close",
    "result": "WF3 maps interval_end store stamps to described days after read (generate_weather.R); 16-year window yields 16 generator years; stochastic-collection pin revision 2 (landed 51667a58).",
    "outcome": "shipped",
    "prior_state": "active"
  }
]
```
