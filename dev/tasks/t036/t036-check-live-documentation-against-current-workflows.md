---
title: Check live documentation against current workflows
type: todo-item
sequence: 36
status: active
area: docs
created: 2026-11-16
updated: 2026-12-04
---

> [!note] Overview
> **Problem** — A 2026-12-04 review found the README and documentation site mostly current, but the quick start gives a wrong result path, the rule reference misses four rules and the dataset pages omit E-OBS.
>
> **Outcome** — The live documentation describes the current supported workflow and identifies its principal entry points; every finding in the review is fixed, verified by a run or settled by a recorded decision.
>
> **Size and unknowns** — Medium: six page fixes, one run of the rapid example and four owner decisions. Unknown: whether that run changes the rule names and output paths the pages give for model building.

## Progress

Next: In `docs/guide/quick-start.md`, change the result path to `experiments/experiment_rapid_01/`, then add the four missing rules to `docs/technical-manual/workflow-rule-reference.md`.

- [x] S1 Inventory the README and published workflow pages. — 81 pages cross-checked on 2026-12-04; findings in [documentation-review.md](documentation-review.md).
- [ ] S2 Fix the confirmed defects F1–F4: quick-start result path, rule reference, E-OBS on the dataset pages, chapter count.
- [ ] S3 Replace workflow shorthand and superseded terms in published prose (F5, F6).
- [ ] S4 Run the rapid example and settle V1–V4: model-building target names, output paths, quick-start details, results-viewer description.
- [ ] S5 Record owner decisions D1–D4: advanced settings, notebooks, platform statement, README repository sentence.
- [ ] S6 Read the method and reference pages the scripted checks cannot judge, starting with those whose workflows changed since v0.5.0.
- [ ] S7 Rebuild the site and manuals, inspect the changed pages, and confirm the deployed site after the next push.

## Scope and acceptance

In scope: `README.md`, `docs/README.md`, `docs/guide/`, `docs/technical-manual/` and `docs/site/`. Fixes go to the canonical sources named in the [documentation conventions](../../reference/dev-documentation.md), never to staged site copies.

Out of scope: new scientific writing for the Methodology pages, rewriting the notebooks (unless D2 decides so), developer references under `dev/reference/`, and pre-release migration notes.

Pages for the remaining read (S6), in order of code change since v0.5.0: `workflow-analyze-projections.md`, `workflow-analyze-climate.md` with `forcing-comparison.md` and `rain-gauge-comparison.md`, `delta-change-scenarios.md`, `workflow-build-model.md`, then the stated defaults in `configuration.md`, the quoted messages in `docs/guide/troubleshooting.md`, and `docs/guide/outputs.md`.

Done when: every F and V item in the review is fixed or shown correct, D1–D4 are recorded here, `pixi run docs-build` succeeds, and the changed pages have been inspected on the deployed site.

## Evidence

- 2026-12-04 review: links and anchors, repository paths, script flags, Pixi tasks and starter-template keys are consistent across all 81 pages. Details and the full finding list: [documentation-review.md](documentation-review.md).
- 70 of 84 documented output paths match the tracked rapid-run tree `tests/data/layout5-project-tree.txt` (2026-11-13); eight need a current run (V2).

## Refs

- The v0.5.0 release (2026-11-19) carried the page-by-page rewrite of the User Guide and Technical Manual; see `CHANGELOG.md`. This task continues from that state.
- [Documentation conventions](../../reference/dev-documentation.md) own terminology and presentation; the [validation ladder](../../reference/dev-validation.md) owns the checks for changed commands and examples.
