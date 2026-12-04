# Documentation review, 2026-12-04

Scope: `README.md`, `docs/README.md`, the User Guide (`docs/guide/`), the Technical Manual (`docs/technical-manual/`) and the site pages (`docs/site/`), 81 Markdown and Quarto files, read against the code, configuration and changelog on `main`. The documentation was rewritten for v0.5.0 (2026-11-19); this review looks at what has drifted since, and at what that rewrite left open.

Method: scripted cross-checks of links, repository paths, command flags, Pixi tasks, rule names, configuration keys and output paths, followed by a read of the entry pages (README, quick start, running, advanced tasks, notebooks). Method and explanation pages were not read line by line; step S6 of the task covers them.

## Confirmed defects

| ID | Page | Finding | Evidence |
|---|---|---|---|
| F1 | `docs/guide/quick-start.md` | The result path is `experiments/experiment_rapid/results/...`. Experiments are numbered, so the folder is `experiment_rapid_01`. | `blueearth_cst/experiment/reservation.py`; `tests/data/layout5-project-tree.txt`; `docs/guide/running.md` describes the numbering correctly. |
| F2 | `docs/technical-manual/workflow-rule-reference.md` | Four executable rules are missing: `prepare_display_rivers` (0.01a and 1.01a), `export_climate_index_table` (0.04c), `compare_historical_forcings` (1.13b) and `convert_wflow_responses` (4.05b). | Rule registrations in `analyze_climate.smk`, `build_model.smk` and `blueearth_cst/experiment/rules/simulate_and_indicators.smk`. |
| F3 | `docs/technical-manual/historical-meteorological-data.md`, `docs/technical-manual/catalog-deltares.md` | The dataset pages name only ERA5 and CHIRPS. E-OBS v31.0e is in both standard catalogs and usable in forcing sets, and project-catalog datasets can enter historical comparisons; both are described only in `configuration.md`. | `config/catalogs/deltares_data.yml`; `CHANGELOG.md`, Unreleased. |
| F4 | `docs/README.md` | States 40 Technical Manual chapters; the publication manifest lists 41. | `docs/publication/manifest.json`. |
| F5 | Several | Workflow shorthand (`WF0`–`WF4`) appears in published prose and headings, which the documentation conventions exclude: the results-viewer description in `docs/guide/outputs.md` (four sentences), the five section headings of `configuration-templates.md`, the five page titles under `docs/site/toolbox-reference/workflow-*.qmd`, and single sentences in `configuration.md` (two), `data-catalogs-and-access.md`, `delta-change-scenarios.md` and `workflow-analyze-projections.md`. | `dev/reference/dev-documentation.md`, Audience and terminology. Keep the shorthand where a page quotes a label the viewer or console prints. |
| F6 | Several | Terms the conventions replace still occur in prose outside the glossary: "scenario collection" on five Technical Manual pages (`climate-projection-data.md`, `saved-results.md`, `workflow-analyze-projections.md`, `workflow-rule-reference.md`, `workflow-simulate-system.md`), "reservation" in three sentences of `configuration-and-execution.md` and `run-records.md`, and "recipe" in two sentences of `configuration.md`. | Same reference, Preferred terms. "Launcher" and "provenance" occur only in kept heading anchors, file names and flags, which stay verbatim. |

## Checks that need a run

These cannot be settled by reading. One run of the rapid example (`test_case/project_config_rapid.yml`, which defines two forcing sets) covers all four.

| ID | Page | Question |
|---|---|---|
| V1 | `docs/guide/advanced-tasks.md`, `workflow-rule-reference.md` | With named forcing sets, model-building rules are named per set (`plot_model_evaluation_<forcing>`, `run_historical_simulation_<forcing>`). The regenerate-figures table and the rule reference give unsuffixed names for model building, while the historical-climate rows already show `_<source>`. Confirm with a dry run which targets `--target` accepts, then correct both pages. The table also omits `plot_thematic_maps` and `plot_location_comparisons`. |
| V2 | `docs/guide/outputs.md`, `workflow-build-model.md`, `forcing-comparison.md`, `calibrated-model.md`, `new-case.md` | 84 output paths named in the pages were compared with the tracked project tree of a rapid run dated 2026-11-13; 70 match, and six more are toolbox files or example names. The remaining eight postdate that tree or are optional outputs and need a current run: `historical/<forcing-set>/tables/indicator_sets/<set-id>`, `historical/forcing_comparison`, `models/hydrology/comparisons/<name>`, `models/hydrology/wflow/forcing`, `historical/default/run/output_grid.nc`, `experiments/<name>/simulations/<run_id>/output_grid.nc`, `data/output_locations.csv` and `data/climate/historical/eobs*/tables`. |
| V3 | `docs/guide/quick-start.md` | Grid size, realizations and periods match the rapid configuration. The catchment area (about 220 km²), the opening and closing console messages and the indicator table file names need the run to confirm. |
| V4 | `docs/guide/outputs.md` | The description of the results viewer (`scripts/view_results.py --project`) against the pages it produces now. |

## Decisions for the owner

| ID | Question | Context |
|---|---|---|
| D1 | Should the advanced settings be documented? | 16 of the 26 keys in `config/advanced_settings.yml` appear on no page: the whole `batching` block, `defaults.spell_factor`, `defaults.max_subbasins`, `defaults.change_factor_stats`, `defaults.batch_disk_headroom_fraction`, `constraints.max_flagged_months`, `runtime.historical_julia_threads` and `runtime.julia_version`. `scripts/calibrate_batching.py`, which prints batching settings for a basin and machine, is not mentioned either. The manual says to leave the file as supplied. The weather-generator and water-body defaults are likewise undocumented here, which looks intended because their packages own them. |
| D2 | What happens to the notebooks? | `docs/guide/notebooks.md` says the three notebooks use older interfaces and are not verified. The page is in the User Guide manifest but not in the site navigation. Options: update the notebooks, keep them with the warning, or stop publishing the page. |
| D3 | Should the pages state platform support? | The installation guide covers Windows only. Linux configuration seeds are tracked and one catalog page mentions Linux paths, but no page says whether Linux is supported. |
| D4 | How should the README describe the repository? | It says "This is a personal fork of the Deltares project" and links to `Deltares/blueearth_cst`, the repository the README itself is in. |

| D5 | Should the results viewer and the workflow map keep their workflow tags? | The viewer prints `WF0` to `WF4` beside each workflow title (`blueearth_cst/plotting/catalogue/workflows.json`), and `docs/technical-manual/assets/workflow-map.html` uses the shorthand in its labels. `docs/guide/outputs.md` now quotes the viewer tag once. Removing the tags is a code and asset change, outside the page edits. |

## Status after the first fixes, 2026-12-04

F1 to F6 are fixed on `main` (`2cd5e5ca`, `2030e165`, `7731ca30`). Three points differ from the findings as first written. `catalog-deltares.md` named no meteorological dataset at all, so it gained one sentence listing the historical entries, E-OBS among them. `export_climate_index_table` carries a `_<source>` suffix and runs only with `diagnostics.climate_indices.enabled: true`. `configuration.md` also said precipitation must be ERA5 or CHIRPS, against its own key table; that sentence now agrees with the table. The same pass replaced bare "collection" with "scenario set" in seven further sentences.

## Checked and consistent

- Every relative link and heading anchor in the 81 files resolves. The seven links in `docs/site/index.qmd` and `404.qmd` point at guide copies the site build stages.
- Every repository path written in inline code exists.
- All twelve scripts named in the pages exist, and every flag written beside a script is defined by that script. Flags after `--` are passed to Snakemake.
- Every `pixi run` task named in the pages is defined in `pixi.toml`.
- Every key in the project and workflow starter files (`config/templates/example-basin/project_config*.yml`) appears in the documentation.
- The unreleased changelog entries are covered except for F3: the results viewer and response explorer, the projection-analysis additions (warming levels, seasonal cloud, model-agreement map, spread partition, robustness columns), the dry-reference policy, `collections.csv`, baseline response indicators, the local orography overlay and project-catalog comparisons.
- The site navigation and the publication manifest list the same chapters, apart from the notebooks page (D2).

## Publishing

The published site was last deployed on 2026-12-02. Documentation changes made on `main` after that date appear only after the next push and deployment, so the closing check of this task is against the deployed pages, not only the sources.
