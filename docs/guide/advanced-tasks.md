---
title: "Advanced tasks"
subtitle: "Regenerate figures, rebuild outputs, transfer results and prune logs"
---

These tasks are occasional additions to the routine described in [Running the workflows](running.md). The
commands use `$config` and `$project_dir` as set in
[Run everything enabled in the project file](running.md#run-everything-enabled-in-the-project-file).

## Regenerate figures after visual changes

To refresh a figure after a change to its appearance, rerun only its plotting target, with the same
configuration and output directory as the original run. For example, for the projection figures:

```powershell
pixi run python scripts/run_workflow.py analyze_projections --config $config --project-dir $project_dir --target plot_climate_projections --dry-run -- --force --notemp
```

`--force` reruns the selected target and `--notemp` keeps temporary inputs. **Check** that the preview lists
only plotting tasks, then remove `--dry-run`. Missing or outdated inputs may still require earlier tasks to
run; avoid `--forceall` when you only want new figures.

| Figures | Workflow argument | Target |
|---|---|---|
| Historical source diagnostics | `analyze_climate` | `plot_climate_diagnostics_<source>` |
| Climate-source comparison | `analyze_climate` | `plot_climate_comparison` |
| Basin maps | `build_model` | `plot_basin_map` |
| Land-cover, leaf-area and soil maps | `build_model` | `plot_thematic_maps` |
| Model forcing | `build_model` | `plot_model_forcing_<forcing-set>` |
| Historical model evaluation | `build_model` | `plot_model_evaluation_<forcing-set>` |
| Projected climate changes | `analyze_projections` | `plot_climate_projections` |

Replace `<source>` with a configured source such as `era5`. Replace `<forcing-set>` with a simulated
forcing set such as `era5` when `climate.forcings` declares two or more sets. With one set, drop the suffix,
as in `plot_model_evaluation`; a [registered model](glossary.md#registered-model) with one set uses
`_default`. Some plotting tasks also recalculate summaries or indicators, so keep the underlying climate,
spatial and model-response files. To add titles or captions, set `plotting.annotation` in the project file to
`none`, `caption` or `title`; see
[plot annotations](../technical-manual/shared-configuration.md#plot-annotations).

## Rebuild outputs for testing

A rebuild is an intentional fresh start, not routine failure recovery. **It permanently deletes
generated spatial and climate data, models, climate scenarios and all experiments in the project,
including outputs of disabled workflows. No backup is made.**

Preview the deletion plan first and **check** what it lists:

```powershell
pixi run python scripts/run_workflows.py --config $config --rebuild -- --dry-run
```

To proceed, remove `-- --dry-run` and answer the confirmation prompt. Source configurations, external source
datasets, logs and attempt history are kept, but custom files inside generated output folders are treated as
outputs and deleted. Models the toolbox built and cross-model comparisons are deleted; a registered model
(`scripts/register_model.py register`) is kept.

Only enabled workflows run afterwards. To rebuild hydrological simulations, also enable model building and
scenario generation and set `steps.simulations: true`, because their results were deleted. To keep previous
experiments, use `--new-experiment` instead. See the
[reset boundaries](../technical-manual/run-records.md#launcher-arguments-and-safety-boundaries).

## Transfer climate-projection results

To reuse completed climate-projection results in another case, export them to a ZIP and import it there.
`$project_dir` is the source; replace the ZIP path and the destination output directory below:

```powershell
pixi run python scripts/transfer_results.py export --project-dir $project_dir --output "C:/exports/cmip6-results.zip"
pixi run python scripts/transfer_results.py import "C:/exports/cmip6-results.zip" --project-dir "C:/cst-cases/receiving-case/default/outputs"
```

**Check** the import command's result, then inspect the imported report and figures using
[Reading outputs](outputs.md#reading-projection-diagnostics). The transferred results are for reading and
interpretation. Import refuses a destination with a different basin or different existing projection results,
and refuses different projection settings unless you accept them; see the
[destination requirements](../technical-manual/results-transfer.md#destination-checks-and-import).

## Prune old log folders

Each launch keeps its log folder under `logs/`. To list old log folders, run
`pixi run python dev/scripts/prune_logs.py --project-dir <project_dir> --older-than 30`; add `--delete` to
remove them. Folders that saved projection results refer to are never listed.
