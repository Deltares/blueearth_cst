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

Next: Review the batch-one before/after prototypes with the owner

- [x] Review the existing WF2 figures against AR6 practice
- [ ] Prototype batch one and review before/after with the owner
- [ ] Implement the accepted batch-one designs in the package, with captions, availability, tests and style-doc updates
- [ ] Batch two: cross-horizon summary, uncertainty partitioning, PET and P−PET, running-mean trajectories
- [ ] Batch three: warming-level framing, evaluation against observations, map colour ramps

## Work location

Session `session-2`, branch `feat/t066`, branched from `main` at `3b113169`. No implementation commits yet. Prototype scratch lives in this task's `.tmp/`.
