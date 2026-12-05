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

Next: Put decisions D1–D5 to the owner and record each answer under Scope and acceptance (S5).

- [x] S1 Inventory the README and published workflow pages. — 81 pages cross-checked on 2026-12-04; findings in [documentation-review.md](documentation-review.md).
- [x] S2 Fix the confirmed defects F1–F4: quick-start result path, rule reference, E-OBS on the dataset pages, chapter count. — `2cd5e5ca`, `7731ca30`.
- [x] S3 Replace workflow shorthand and superseded terms in published prose (F5, F6). — `2030e165`; printed viewer and map tags go to D5.
- [x] S4 Run the rapid example and settle V1–V4: model-building target names, output paths, quick-start details, results-viewer description. — `d7f71d79`, `e204a597`; preview defect moved to t068.
- [ ] S5 Record owner decisions D1–D5: advanced settings, notebooks, platform statement, README repository sentence, printed workflow tags.
- [ ] S6 Read the method and reference pages the scripted checks cannot judge, starting with those whose workflows changed since v0.5.0.
- [ ] S7 Rebuild the site and manuals, inspect the changed pages, and confirm the deployed site after the next push.

## Work location

Current: primary checkout, `main`. Implementation: session-1, `chore/t036` landed at `487caf62` and `docs/t036` at `75a6fde2`.

## Scope and acceptance

In scope: `README.md`, `docs/README.md`, `docs/guide/`, `docs/technical-manual/` and `docs/site/`. Fixes go to the canonical sources named in the [documentation conventions](../../reference/dev-documentation.md), never to staged site copies.

Out of scope: new scientific writing for the Methodology pages, rewriting the notebooks (unless D2 decides so), developer references under `dev/reference/`, and pre-release migration notes.

Pages for the remaining read (S6), in order of code change since v0.5.0: `workflow-analyze-projections.md`, `workflow-analyze-climate.md` with `forcing-comparison.md` and `rain-gauge-comparison.md`, `delta-change-scenarios.md`, `workflow-build-model.md`, then the stated defaults in `configuration.md`, the quoted messages in `docs/guide/troubleshooting.md`, and `docs/guide/outputs.md`.

Done when: every F and V item in the review is fixed or shown correct, D1–D5 are recorded here, `pixi run docs-build` succeeds, and the changed pages have been inspected on the deployed site.

## Evidence

- 2026-12-04 review: links and anchors, repository paths, script flags, Pixi tasks and starter-template keys are consistent across all 81 pages. Details and the full finding list: [documentation-review.md](documentation-review.md).
- 70 of 84 documented output paths match the tracked rapid-run tree `tests/data/layout5-project-tree.txt` (2026-11-13); eight need a current run (V2).

- 2026-12-04 landing of S2 and S3 (`487caf62`): `python -m pytest tests/test_publications.py tests/test_site_guides.py` passed (18 tests) on the landed candidate; links and anchors in the changed pages resolve. The site build was not run (S7).

- 2026-12-05 rapid-example run for S4 on `cbd78f32`: all five workflows completed (exit 0), and a rerun of the unchanged command reported every workflow up to date. Landing of the resulting corrections (`75a6fde2`) passed the same two test files (18 tests).

## Refs

- The v0.5.0 release (2026-11-19) carried the page-by-page rewrite of the User Guide and Technical Manual; see `CHANGELOG.md`. This task continues from that state.
- [Documentation conventions](../../reference/dev-documentation.md) own terminology and presentation; the [validation ladder](../../reference/dev-validation.md) owns the checks for changed commands and examples.
