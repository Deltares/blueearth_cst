---
title: Verify WF4 member log attribution
type: todo-item
sequence: 26
status: blocked
area: pipeline
waiting_on: time
waiting_for: a suitable run with several members at once
created: 2026-08-07
updated: 2026-12-25
---

> [!note] Overview
> **Problem** — Concurrent WF4 runs need coverage for log messages attributed to the right ensemble member.
>
> **Outcome** — A concurrent test verifies that member identifiers match the work reported in the logs.
>
> **Effort** — Low. One fixture and one test.
>
> **Risk** — Low. It adds test coverage only. Unknown: which fixture reproduces concurrent execution.

## Progress

*Blocked — A representative concurrent WF4 run is needed. Revisit when a suitable fixture is available.*

- [ ] Prepare a fixture with multiple ensemble members.
