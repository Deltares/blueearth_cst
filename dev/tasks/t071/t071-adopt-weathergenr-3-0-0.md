---
title: Adopt weathergenr 3.0.0
type: todo-item
sequence: 71
status: active
area: pipeline
waiting_on: agent
waiting_for: implement and verify on the session branch
queue:
branch: feat/t071
created: 2026-12-24
updated: 2026-12-24
---

> [!note] Overview
> **Problem** — Scenario generation is pinned to weathergenr 2.2.2. Version 3.0.0 changes generated weather, retires `annual_knn_n`, adds settings and output files, and redraws the figures.
>
> **Outcome** — Scenarios are generated with weathergenr 3.0.0 on a checked local branch, with matching settings, contracts, figures, documentation and baseline, ready for the owner's review.
>
> **Effort** — Medium. Pin, settings contract, figure adapter, documentation, rapid run and a new baseline.
>
> **Risk** — Medium. Generated weather and flow change for the same seed. Unknown: whether the lower floods and low flows of the first rapid comparison are only other random draws.

## Progress

Next: Install the pinned release in the session runtime and confirm its version and commit

- [ ] S1 Install 3.0.0 in an isolated session runtime
- [ ] S2 Update settings, contracts, output listings and figures
- [ ] S3 Update documentation and migration notes
- [ ] S4 Pass affected tests and run the rapid case through WF3 and WF4
- [ ] S5 Compare a fresh baseline run with the manifest, then record it
- [ ] S6 Owner reviews the branch and decides on landing

## Limits

- **Hold.** Do not merge the branch into `main` and do not push. This overrides the automatic landing of the session workflow; landing needs the owner's approval after review.
- Install 3.0.0 only in the session's own environment. The main checkout stays on 2.2.2 while other sessions borrow its runtime.
- Do not change the weathergenr repository. Report package problems to its maintainer session.
- Pin: version `3.0.0`, commit `2a689c52fbc336b62fc40456adf96426fbb5e516`.

## Decisions

- `annual_knn_n` follows the `enforce_target_mean` precedent: a new request that sets it is refused by name, and saved sets that hold it stay readable.
- New settings keep the package defaults. The list goes to the owner with the review.

## Findings

- The baseline manifest dates from 2026-11-29, before the updates to 2.2.1 (2026-12-11) and 2.2.2 (2026-12-12). Differences in the WF4 targets are therefore cumulative since 2.1.0 and do not measure the effect of 3.0.0 alone.
- In a rapid comparison of 2.2.2 and 3.0.0 with 2 realizations, the mean annual maximum flow was 5 to 10% lower, the 10-year flood 11 to 15% lower and the 7-day minimum flow up to 82% lower (from values below 0.2 m3/s). Whether this is only sampling is not tested; do not report it as harmless.

## Open decisions for the owner

- Approve landing on `main`.
- Whether to test the flow differences with more realizations.

## After landing

- Run `pixi run install-rdeps` in the main checkout when no session borrows its runtime.
- Baseline fixtures in the other worktrees become stale; refresh them from the new baseline run.

## Work location

- Session: `session-2`, branch `feat/t071`, not merged.

## References

- [weathergenr 3.0.0 release](https://github.com/Deltares-research/weathergenr/releases/tag/v3.0.0) and its [upgrade guide](https://github.com/Deltares-research/weathergenr/blob/v3.0.0/NEWS.md)
