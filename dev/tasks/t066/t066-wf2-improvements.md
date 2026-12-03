---
title: WF2 improvements
type: todo-item
sequence: 66
status: active
branch: feat/t066
area: pipeline
queue:
created: 2026-12-02
updated: 2026-12-02
---

> [!note] Overview
> **Problem** — A review of the WF2 figures on the Ruhr case found change clouds without model identity, sign agreement that cannot separate no change from model conflict, near-uniform maps for a basin of one to three cells, and no seasonal change cloud.
>
> **Outcome** — Change clouds identify models and exist per season, agreement uses the AR6 robustness classes, and maps that cannot show a pattern are omitted. Later batches add cross-horizon, uncertainty and PET views.
>
> **Size and unknowns** — Large. Unknown: which prototype variants the owner accepts, and whether later batches may overturn recorded style decisions.

## Progress

Next: Reconcile the engineer's round-2 return and show the owner the new renders

- [x] Review the existing WF2 figures against AR6 practice
- [x] Prototype batch one and review before/after with the owner
- [x] Implement the accepted batch-one designs in the package, with captions, availability, tests and style-doc updates
- [ ] Apply the owner's review of the production renders: arrows and transparency in the clouds, AR6 class names in the robustness matrix, an always-produced model-agreement map
- [ ] Land batch one on `main`
- [ ] Batch two: cross-horizon summary, uncertainty partitioning, PET and P−PET, running-mean trajectories
- [ ] Batch three: warming-level framing, evaluation against observations, map colour ramps

## Scope and acceptance

Owner rulings for batch one, 2026-12-02: numbered markers for model identity; the per-scenario combined-periods cloud and the seasonal cloud as prototyped; the agreement matrix with four classes (AR6 approach C plus "agreed sign, within variability"); spatial maps omitted when the median model has fewer than 4 native cells in the basin, as a code constant.

Owner review of the production renders, 2026-12-03: the combined-periods cloud shows direction with an arrow; the combined and seasonal clouds get slight marker transparency; a model-agreement map on a common 1° grid, hatched where fewer than 80% of models share the sign, is produced for every basin.

Open after batch one: the WF2 analysis record enters the delta-change collection identity, so adding a figure product or a record entry re-keys GCM delta collections once WF2 reruns; the user-guide cloud and agreement illustrations are stale; `check_baseline.py` still lists the old figure targets.

## Work location

Session `session-2`, branch `feat/t066`, branched from `main` at `3b113169`. Batch one is implemented in five commits, `ffc66bc2` to `76435eb3`, not landed.

## Evidence

Tested at `76435eb3`: `test-fast` with 4 workers, 6585 passed, 25 skipped, 1 xfailed, 1 failed. The failure is `tests/test_snake_utils.py::test_console_aliases_preserve_saved_commands[\\-child]`; the branch changes none of its inputs, and it fails when pytest's base temp sits outside the executing checkout, which the linked task scratch always does in a session. Method pins are current for all five producers.
