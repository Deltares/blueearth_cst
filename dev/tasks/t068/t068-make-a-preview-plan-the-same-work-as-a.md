---
title: Make a preview plan the same work as a real run
type: todo-item
sequence: 68
status: backlog
area: pipeline
waiting_on: agent
waiting_for: reproduce the difference on the rapid example
queue:
created: 2026-12-05
updated: 2026-12-25
---

> [!note] Overview
> **Problem** — After a completed run, a '-- --dry-run' preview of the same command lists jobs a real rerun does not execute: 12 in historical climate analysis, 17 in model building (a full rebuild) and 12 in projection analysis for the rapid example, where the real rerun reports every workflow up to date.
>
> **Outcome** — On an unchanged, completed project a preview reports each workflow up to date, exactly as the real command does, so the guide's advice to check the preview before running holds.
>
> **Effort** — Medium. Reproduce the difference, fix how previews resolve inputs, and add a contract test.
>
> **Risk** — Medium. The fix touches how workflows decide what to run. Unknown: whether a preview can resolve the saved execution configuration without writing to the project.

## Progress

- [ ] S1 Reproduce on the rapid example: full run, then preview, then real rerun
- [ ] S2 Make previews resolve the same rule inputs as real runs
- [ ] S3 Cover the case with a contract test and recheck the guide's preview advice

## Evidence

- 2026-12-05, rapid example on `main` at `cbd78f32`: after a complete five-workflow run, `python scripts/run_workflows.py --config test_case/project_config_rapid.yml --project-dir test_case/test_rapid --cores 3 -- --dry-run` planned `delineate_subbasins_and_rivers` and everything downstream in three workflows; the same command without `--dry-run` then finished in 3:51 with all five workflows up to date. `scripts/run_workflow.py build_model ... --dry-run` shows the same 17-job plan.
- Cause as far as traced: a real run records content-addressed copies of the project catalogs and the output-location file as rule inputs (`<project>/config/_engine/execution_configs/_shared/...`), while a preview skips that capture (`scripts/run_workflows.py`, the `not preview` condition around the `prepare_workflow` call) and presents the authored files, so Snakemake sees a changed input set.

## Refs

- Found while checking the documentation against a real run (t036, check V1). `docs/guide/advanced-tasks.md` and `docs/guide/quick-start.md` tell readers to check the preview before running.
