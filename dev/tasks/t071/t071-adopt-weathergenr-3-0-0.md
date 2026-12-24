---
title: Adopt weathergenr 3.0.0
type: todo-item
sequence: 71
status: active
area: pipeline
waiting_on: owner
waiting_for: review the branch and approve or decline landing
queue:
branch: chore/t071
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

Next: The owner reviews the branch and decides on landing

- [x] S1 Install 3.0.0 in an isolated session runtime
- [x] S2 Update settings, contracts, output listings and figures
- [x] S3 Update documentation and migration notes
- [x] S4 Pass affected tests and run the rapid case through WF3 and WF4
- [x] S5 Compare a fresh baseline run with the manifest, then record it
- [ ] S6 Owner reviews the branch and decides on landing

## Limits

- **Hold.** Do not merge the branch into `main` and do not push. This overrides the automatic landing of the session workflow; landing needs the owner's approval after review.
- Install 3.0.0 only in the session's own environment. The main checkout stays on 2.2.2 while other sessions borrow its runtime.
- Do not change the weathergenr repository. Report package problems to its maintainer session.
- Pin: version `3.0.0`, commit `2a689c52fbc336b62fc40456adf96426fbb5e516`.

## Decisions

- `annual_knn_n` follows the `enforce_target_mean` precedent: a new request that sets it is refused by name, and saved sets that hold it stay readable.
- Seven settings are added with the package defaults and required in every settings file: `n_components: 3` and `obs_period: null` change the weather; `wet_threshold: 1`, `heat_var: null`, `cold_var: null`, `hot_q: 0.95` and `cold_q: 0.05` change only the evaluation. A new request without one is refused by name; saved sets without them stay readable. `plot_caption` is left out, because CST exports the figures itself.
- The method pins are recorded as no numerical change: the package version already keys the changed values, and the rapid run reproduces a 3.0.0 run made with the old settings.
- The annual traces keep CST's opacity of 0.6, because the package's own value leaves a few traces barely visible.

## Findings

- The baseline manifest dates from 2026-11-29, before the updates to 2.2.1 (2026-12-11) and 2.2.2 (2026-12-12). Differences in the WF4 targets are therefore cumulative since 2.1.0 and do not measure the effect of 3.0.0 alone.
- In a rapid comparison of 2.2.2 and 3.0.0 with 2 realizations, the mean annual maximum flow was 5 to 10% lower, the 10-year flood 11 to 15% lower and the 7-day minimum flow up to 82% lower (from values below 0.2 m3/s). Whether this is only sampling is not tested; do not report it as harmless.

- The sealed local end-to-end bundle no longer works with `main`: model construction needs an ERA5 value stamped 2017-01-01, and the bundle ends on 2016-12-31. This is unrelated to weathergenr; the bundle needs to be staged again.
- In the `perturbation_*` figures the line for a level without change is nearly white, so its legend entry looks empty. This is the same with 2.2.2 and is not changed here.

## Verification

On the content of `e1dd5107`, in the session's own runtime with weathergenr 3.0.0:

- `test-fast` selection: 6737 passed, 1 failed. The failure, `test_wg3_integration`, read the baseline fixture made with the old settings; it passes with the new one.
- `test-contract` selection: 235 passed.
- Rapid case, all five workflows from an empty project: exit 0, log names 3.0.0, 558 output paths and none undeclared. Weather statistics and flow indicators equal those of the earlier 3.0.0 run with the old settings.
- Fresh baseline run, all five workflows: exit 0. The moved targets were reviewed in [the comparison](baseline-comparison.md) and then recorded; `check_baseline.py check` exits with 0.
- With the new fixture, on `229ed932`: every test file that reads it passes in both tiers. One of them looked for the climate store in its folder from before 2026-12-07 and is corrected.
- Generation with R warnings shown: no warning about `annual_knn_n`, only the ARIMA convergence warning that 2.2.2 also gives.
- Sets saved with 2.1.0 and 2.2.2 read as ready. The figures were inspected with 2 and 12 realizations.

## Open decisions for the owner

- Approve landing on `main`.
- Whether to test the flow differences between 2.2.2 and 3.0.0 with more realizations before landing: about 20 realizations and 40 Wflow runs per version, roughly one hour in total.

## After landing

- Run `pixi run install-rdeps` in the main checkout when no session borrows its runtime.
- Copy `test_case/test_local` from `session-2` to the main checkout before `session-2` is reused or reseeded: it is the only copy of the new baseline run. The other worktrees need it too. Until then `test_wg1_integration` and `test_wg3_integration` fail against the old fixture.

## Work location

- Session: `session-2`, branch `chore/t071`, implementation commit `e1dd5107`, head `229ed932` with the baseline, not merged.

## References

- [Baseline comparison](baseline-comparison.md): the moved targets, their causes and the generated weather, reviewed before recording
- [weathergenr 3.0.0 release](https://github.com/Deltares-research/weathergenr/releases/tag/v3.0.0) and its [upgrade guide](https://github.com/Deltares-research/weathergenr/blob/v3.0.0/NEWS.md)
