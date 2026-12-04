---
title: Delta-change coverage check refuses interval_end stores at the window start
type: todo-item
sequence: 53
status: closed
branch: main
area: pipeline
queue:
created: 2026-11-30
updated: 2026-12-04
outcome: shipped
closed_at: '2026-12-04T20:39:43.652688+00:00'
result: WF3 now uses described calendar days for coverage, selection and monthly factors
  while preserving interval-end timestamps. Delta method revision 2 landed in 72a1e7b5.
  All 126 focused tests passed.
last_event: 1
---

> [!note] Overview
> **Problem** — `delta_scenarios.py` still reads interval_end store stamps as days: the coverage check at :1055 refuses every source when the reference period starts at the window start; `apply_factors` month binning at :489 assigns each month's first day to the previous month; the historical slice at :1440 drops the window's last day.
>
> **Outcome** — The delta route bins through `interval_end.described_days`, like WF0/WF1 (t052) and the stochastic route (t054); delta collections re-key once, with owner agreement.
>
> **Size and unknowns** — Small; the unknown is whether the delta output axis keeps today's shape for WF4.

## Progress

- [x] Correct coverage, historical slicing and month selection for interval-end forcing.
- [x] Verify delta generation and land the corrected collection method revision.

## Work location

Landed on `main` in `72a1e7b5` from `session-1` (`chore/t053`, implementation commit `f67fb6d9`).

## Verification

Scoped `ruff check` and `ruff format --check` passed for both changed Python files. `python -m pytest -q tests/test_delta_scenarios.py tests/test_delta_wf2.py tests/test_delta_factors.py tests/test_delta_annual.py tests/test_generation_methods.py tests/test_collection_method.py tests/test_method_pins.py` passed all 126 tests. `python dev/scripts/record_method_pins.py --check` passed on the landing candidate. The regression checks exact daily coverage and month-boundary arithmetic on the retained interval-end axis.

## Closure history
<!-- todoboard:closure-history -->
```json
[
  {
    "event": 1,
    "at": "2026-12-04T20:39:43.652688+00:00",
    "action": "close",
    "result": "WF3 now uses described calendar days for coverage, selection and monthly factors while preserving interval-end timestamps. Delta method revision 2 landed in 72a1e7b5. All 126 focused tests passed.",
    "outcome": "shipped",
    "prior_state": "active"
  }
]
```
