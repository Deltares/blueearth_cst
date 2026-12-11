---
title: "Workflow rule reference"
format: html
---

This reference lists the processing rules for each workflow. Names match the executable rules;
scenario generation also includes preparation steps performed by the launch command.

Each workflow is defined in its own Snakemake entry point:

| Workflow | Entry point | Principal product |
|---|---|---|
| [historical climate analysis](workflow-analyze-climate.md) | `analyze_climate.smk` | Historical source diagnostics and comparisons |
| [model building](workflow-build-model.md) | `build_model.smk` | Completed model and historical simulation/evaluation |
| [projection analysis](workflow-analyze-projections.md) | `analyze_projections.smk` | Basin change factors and projection diagnostics |
| [scenario generation](workflow-generate-scenarios.md) | `generate_scenarios.smk` | Ready scenario set |
| [hydrological simulation](workflow-simulate-system.md) | `simulate_system.smk` | Saved responses and named indicator sets |

## Historical climate analysis {#analyze-climate}

See [historical climate analysis](workflow-analyze-climate.md) for inputs, settings and outputs.

| Rule | Operation |
|---|---|
| `delineate_region` | Define the shared basin region. |
| `prepare_display_rivers` | With `plotting.river_hydrography` set, trace the river lines drawn on maps. |
| `delineate_subbasins_and_rivers` | Define basin, subbasin, river and location vectors. |
| `plot_basin_map` | Render elevation and subbasin overview maps from shared hydrography. |
| `write_spatial_figure_index` | Publish titles and captions for available spatial map figures. |
| `extract_climate_datasets_<source>` | Extract each historical dataset for the basin. |
| `produce_historical_map_reference` | Prepare the shared map extent and color classes. |
| `prepare_historical_map_fields_<source>` | Prepare native-grid map fields for each source. |
| `compute_climate_diagnostics_<source>` | Calculate and save temporal diagnostics. |
| `prepare_annual_spatial_anomalies_<source>` | Save optional native annual P/T anomalies. |
| `plot_climate_diagnostics_<source>` | Produce source figures and captions. |
| `export_climate_index_table_<source>` | With `diagnostics.climate_indices.enabled: true`, export indices for basin, subbasins and locations. |
| `plot_climate_comparison` | Calculate and plot the common-period comparison. |
| `prepare_location_comparisons` | Sample cells at locations and gauge sites; save matched summaries. |
| `plot_location_comparisons` | Render coverage, annual overlays, climatology and monthly agreement. |

## Hydrological model building {#build-model}

See [hydrological model building](workflow-build-model.md) for inputs, settings and outputs.

Rules shown with `_<forcing-set>` run once per simulated forcing set. When `climate.forcings` declares two or
more sets, each name ends with the set's name, such as `plot_model_evaluation_era5`; with one set the suffix
is omitted, and a [registered model](../guide/glossary.md#registered-model) with one set uses `_default`.

| Rule | Operation |
|---|---|
| `delineate_region` | Define the shared basin region. |
| `prepare_display_rivers` | With `plotting.river_hydrography` set and input maps on, trace map river lines. |
| `delineate_subbasins_and_rivers` | Build shared vectors and location registry. |
| `extract_climate_datasets` | Extract the selected historical climate source. |
| `extract_map_candidates_<source>` | Extract candidates for shared historical display scales. |
| `produce_historical_map_reference` | Prepare shared frame/classes without requiring historical climate analysis. |
| `prepare_historical_map_fields_<source>` | Prepare native-grid map fields for each source. |
| `prepare_land_and_soil_maps` | Prepare thematic rasters for model building. |
| `build_wflow_model` | Build the Wflow-SBM model. |
| `add_reservoirs_lakes_glaciers` | Add waterbodies and glaciers. |
| `declare_gauges_and_outputs` | Configure gauges and Wflow output variables. |
| `finalize_model_root` | With named forcing sets, mark the built model ready for them. |
| `publish_registered_model` | Registered model: check it is unchanged, mark it ready (no build rules). |
| `identify_historical_forcing` | Check the completed climate store for changes that affect historical forcing. |
| `add_climate_forcing_<forcing-set>` | Add model forcing and complete the model. |
| `write_model_record` | Record a built model's origin and static-input record in `_engine/model.json`. |
| `write_gauge_index` | Map Wflow IDs to named stations. |
| `plot_basin_map` | Render the shared elevation and subbasin overview maps. |
| `plot_thematic_maps` | Render land-cover, leaf-area and soil maps. |
| `write_spatial_figure_index` | Publish titles and captions for available spatial map figures. |
| `plot_model_forcing_<forcing-set>` | Optionally plot the model forcing grid (`plotting.forcing_figures: true`). |
| `evaluate_budyko_<forcing-set>` | Optional observed upstream water balance against prepared forcing, without simulated Q. |
| `run_historical_simulation_<forcing-set>` | Run Wflow on the historical window. |
| `compare_historical_forcings` | With two or more named forcing sets, compare their historical runs. |
| `export_simulation_tables_<forcing-set>` | Export per-variable response tables. |
| `calculate_historical_indicators_<forcing-set>` | Calculate baseline response indicators from the saved tables for each forcing set. |
| `plot_model_evaluation_<forcing-set>` | Compute scores and basin figures; optionally render station/subbasin figures. |
| `write_run_metadata` | Record the run's inputs and staleness metadata. |

## Climate-projection analysis {#analyze-projections}

See [climate-projection analysis](workflow-analyze-projections.md) for inputs, settings and outputs.

| Rule | Operation |
|---|---|
| `delineate_region` | Define the shared basin region. |
| `delineate_subbasins_and_rivers` | Build shared vectors. |
| `fetch_cmip6_projections` | Fetch raw slices by model, experiment and member. |
| `reduce_to_basin_averages` | Reduce each local slice to a monthly basin series. |
| `derive_change_factors` | Compare future and reference windows and write tables and report. |
| `prepare_projection_analysis` | Compute analysis-window diagnostic tables and availability. |
| `plot_climate_projections` | Render projection figures. |

## Climate-scenario generation {#generate-scenarios}

See [climate-scenario generation](workflow-generate-scenarios.md) for inputs, settings and outputs.

| Rule or launch-command preparation step | Operation |
|---|---|
| `delineate_region` | Define the shared basin region. |
| `extract_climate_datasets` | Extract the selected historical climate store. |
| `prepare_perturbation_grid` | Tabulate monthly temperature and precipitation changes. |
| `snapshot_generation_inputs` (launch-command preparation step) | Save source data and weather-generation settings. |
| `claim_scenario_collection` (launch-command preparation step) | Prepare storage for the scenario experiment. |
| `prepare_weather_generator_settings` (launch-command preparation step) | Write weather-generator input settings. |
| `generate_weather_realizations` | Generate unperturbed series. |
| `perturb_climate_realizations` | Transform every delivered scenario, including unperturbed references. |
| `plot_climate_perturbations` | Compare perturbed and unperturbed weather in figures. |
| `publish_scenario_collection` | Check that all requested weather scenarios are complete. |

## Hydrological simulation and indicators {#simulate-system}

See [hydrological simulation and indicators](workflow-simulate-system.md) for inputs, settings and outputs.

| Rule | Operation |
|---|---|
| `simulations_only` (target) | Check completion of saved simulated time series |
| `simulations_and_indicators` (target) | Check completion of requested indicators |
| `write_model_fingerprint` | Record which basin model is used |
| `check_model_unchanged` | Check that the basin model has not changed |
| `snapshot_simulation_inputs` | Checkpoint: save selected scenarios and model settings |
| `downscale_scenario_series` | Prepare forcing per run |
| `run_wflow_simulations_batch_<batch>` | Run Wflow for groups of weather scenarios |
| `convert_wflow_responses` | Save rounded response tables for each run |
| `publish_wflow_outputs` | Save and check the simulated variables |
| `prepare_indicator_plan` | Checkpoint: check inputs for indicator calculations |
| `derive_system_indicators` | Calculate indicators and record data availability |
