---
title: WF2 improvements
type: todo-item
sequence: 66
status: closed
branch:
area: pipeline
queue:
created: 2026-12-02
updated: 2026-12-04
outcome: shipped
closed_at: '2026-12-04T20:10:26.507387+00:00'
result: All three WF2 batches, Ruhr guide examples, baseline figure coverage and the
  full-Rhine hatch and legend check landed through 58d7a188.
last_event: 1
---

> [!note] Overview
> **Problem** — A review of the WF2 figures on the Ruhr case found change clouds without model identity, sign agreement that cannot separate no change from model conflict, near-uniform maps for a basin of one to three cells, and no seasonal change cloud.
>
> **Outcome** — Change clouds identify models and exist per season, agreement uses the AR6 robustness classes, and maps that cannot show a pattern are omitted. Batch two adds the uncertainty partition.
>
> **Size and unknowns** — Large. Unknown: which prototype variants the owner accepts, and whether later batches may overturn recorded style decisions.

## Progress

All three batches and the guide, baseline and large-basin follow-ups landed on local main.

- [x] Review the existing WF2 figures against AR6 practice
- [x] Prototype batch one and review before/after with the owner
- [x] Implement the accepted batch-one designs in the package, with captions, availability, tests and style-doc updates
- [x] Apply the owner's reviews of the production renders: arrows and transparency in the clouds, AR6 class names in the robustness matrix, an always-produced model-agreement map in IPCC AR6 style; then review the branch independently and fix the findings
- [x] Land batch one on `main`
- [x] Batch two: ensemble uncertainty partition for annual temperature and precipitation changes
- [x] Batch three: warming-level framing, evaluation against observations, map colour ramps

## Scope and acceptance

Owner review on 2026-12-04 retained only the uncertainty partition from batch two. The removal of the cross-horizon, PET and P−PET, and running-mean figures and their dedicated tables landed at `8a42e0d0` (implementation `5304bfcc`). The 119 affected tests and rapid WF2 DAG dry-run passed. The retained Ruhr figure matched the reviewed PNG pixel for pixel.

Owner rulings for batch one, 2026-12-02: numbered markers for model identity; the per-scenario combined-periods cloud and the seasonal cloud as prototyped; the agreement matrix with four classes (AR6 approach C plus "agreed sign, within variability"); spatial maps omitted when the median model has fewer than 4 native cells in the basin, as a code constant.

Owner review of the production renders, 2026-12-03: the combined-periods cloud shows direction with an arrow; the combined and seasonal clouds get slight marker transparency; a model-agreement map on a common 1° grid, hatched where fewer than 80% of models share the sign, is produced for every basin.

Owner review of the model-agreement map, 2026-12-03: it uses the IPCC AR6 WGI `prec_div` and `temp_div` colour maps, the AR6 simple-approach hatching and key wording, and at most two scenario panels per row; a figure whose values share one sign shows only that half of the map, from zero. The native-grid change maps keep their recorded ramps.

Pre-landing review, 2026-12-03: an independent code review found no blocker. Fixed from it: the cloud layout is frozen before the key and arrows are placed; panels keep at least a 45 mm plotting area and the canvas grows taller for large ensembles; a model without the latest window is numbered at its latest available one; unclassified robustness cells carry one reason in legend and caption; the native-cell count is vectorised. Owner ruling: a robustness cell is classed only when more than half of its models with a change have a variability estimate (`n_variability > n / 2`). Coordinator ruling: all three clouds anchor square panels at the top of their slot.

Open after batch one: the WF2 analysis record enters the delta-change collection identity, so adding a figure product or a record entry re-keys GCM delta collections once WF2 reruns; the user-guide cloud and agreement illustrations are stale; `check_baseline.py` still lists the old figure targets; the new `ipcc_ar6_diverging` palette changes the plot-setup digest, so every figure rule reruns once in existing projects (figures only); the agreement map's hatch spacing is untested on a basin spanning many 1° cells.

## Work location

Batch two landed on local `main` at `3bae7373` (implementation `81df1a1d`). The managed session is parked.

Batch one landed on local `main` on 2026-12-03 as `841dee73` to `7df0ce7e` (merge `e92ed80c`), not pushed. Landing rebased the branch, so the earlier hashes in this note name the same twenty changes in order but are no longer in history. `session-2` is parked; a later batch starts a new session.

## Evidence

Batch three landed at `48ebfcd2` and the Ruhr figure-format review fixes at `d8832fd2`. Follow-ups landed at `58d7a188` (implementation `16191c8d`). The guide uses the numbered Ruhr change cloud and AR6 robustness matrix. All 13 guide image hashes matched. The three optional WF2 baseline targets exist in the retained seed run, including the robustness matrix. All 34 baseline scope tests and 44 projection suite figure tests passed. The full Rhine basin intersects 38 one-degree cells. Two controlled sign patterns verified hatch legibility on light and dark fills and revealed a clipped legend. The corrected key fits in two rows on the Rhine example and one on the Ruhr example. Legend containment was checked on the Rhine diagnostic and four retained-input Ruhr maps. The Rhine fields were constructed for the display check.

Batch two passed 409 affected tests at landing. Eleven parity tests skipped because the local Gabon analysis and lab fixtures were unavailable. The rapid WF2 DAG dry-run passed and all five producer pins were current. Independent calculations from retained Ruhr tables reproduced the common-model horizon medians, the model and scenario variance shares, and the final twenty-year means. The Ruhr ensemble had twelve models and four scenarios at both horizons, one member per model and scenario, and no calculated PET. A controlled 360-day case gave +360 mm/year for both annual PET and P−PET changes. All four figure families were rendered and inspected.

Tested at `76435eb3`: `test-fast` with 4 workers, 6585 passed, 25 skipped, 1 xfailed, 1 failed. The failure is `tests/test_snake_utils.py::test_console_aliases_preserve_saved_commands[\\-child]`; the branch changes none of its inputs, and it fails when pytest's base temp sits outside the executing checkout, which the linked task scratch always does in a session. Method pins are current for all five producers.

Tested at `f3b18268`: the same `test-fast` invocation, 6587 passed, 25 skipped, 1 xfailed, 1 failed (the same `test_snake_utils` case). The three later commits change one manual page, one caption, the agreement-map drawing and the colour configuration; at `68f03143` the targeted run of `tests/test_projection_suite_figures.py`, `tests/test_plot_colors.py`, `tests/test_text_digests.py` and `tests/test_projection_figures.py` gave 91 passed, `tests/test_weather_plot_identity.py` passed, and the pins are current. `test-fast` has not been rerun at `68f03143`.

Tested at `200bbaa2`: the same `test-fast` invocation, 6610 passed, 25 skipped, 1 xfailed, 1 failed (the same `test_snake_utils` case). Method pins are current. The 1° remap was recomputed twice independently of the package: on synthetic grids by the reviewer and on the Ruhr fields by the coordinator, which agree with `remap_by_overlap` to 3.6e-15 and reproduce the hatching of the 2081–2100 precipitation maps. On the Ruhr tables `sign_agreement` is unchanged by the majority rule (exact frame equality, 1496 × 26). Against the `68f03143` render only the five change clouds differ; the matrices, agreement maps and captions are pixel-identical.

Landing gate at `7df0ce7e` (the rebased tip, run by `task-land --verify` in the session): `test-fast` with 4 workers and pytest's default scratch, 6611 passed, 25 skipped, 1 xfailed, none failed. The earlier `test_snake_utils` failure came from the explicit `--basetemp` behind the task link, not from the code. The merged tree equals the verified one. When bisecting the landed range, note that the layout-freeze and large-ensemble commits render a clipped Period legend until "Reserve the WF2 cloud key legend's width before freezing the layout".

## Closure history
<!-- todoboard:closure-history -->
```json
[
  {
    "event": 1,
    "at": "2026-12-04T20:10:26.507387+00:00",
    "action": "close",
    "result": "All three WF2 batches, Ruhr guide examples, baseline figure coverage and the full-Rhine hatch and legend check landed through 58d7a188.",
    "outcome": "shipped",
    "prior_state": "active"
  }
]
```
