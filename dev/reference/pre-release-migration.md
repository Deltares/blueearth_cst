# Pre-release migration notes

Last updated: 2026-12-14

Owner notes for cases, settings and output directories written by pre-release toolbox versions. Public
documentation describes current behaviour only; renamed-setting, deprecation and migration notes live here.
See [documentation content rules](dev-documentation.md#content-and-sources).

## Copy and verify an existing case

Existing schema-2 and schema-3 split layouts remain runnable. Case creation refuses a new case name
already present under `applications/` or `runs/` to avoid creating an ambiguous second case.
Migration is a separate, non-destructive operation:

1. Copy authored configurations and accompanying files into a new case directory with a `default/` trial.
   Preserve the original configurations and results until verification is complete.
2. For schema 2, resolve each file path using its original base before explicitly changing the copy
   to schema 3. Review the [path reference](../../docs/technical-manual/configuration.md#how-paths-are-read).
3. Set the copied trial's output root to `outputs`, and update copied YAML-relative input references.
   Keep shared inputs in case `data/`, with distinct inputs under the trial. Keep `toolbox:` paths.
4. Combine every workflow's settings, inspect resolved input paths, and preview with the all-workflow run
   command from a different working directory. Run a bounded workflow to check downstream execution paths.
5. Add the minimal README trial row and output ignore rule. Review and archive evidence separately;
   do not move or rewrite immutable product records as part of configuration migration.

An evidence archive preserves results, checks, configuration snapshots and run records. A rerunnable
archive additionally requires the referenced datasets, catalogs and software environment. Record missing
external dependencies. Git ignore rules are not backups, and moving YAML alone does not relocate runtime
paths embedded in historical outputs.

## Renamed configuration settings

The current configuration uses simpler names and moves some settings into the project file. A settings
file that still uses an earlier key is refused with a message naming its replacement. Settings that were
only renamed keep their meaning, so completed results are reused.

| File | Earlier setting | Current setting |
|---|---|---|
| Project | `workflows.<name>: {enabled, config_path}` | `workflows.<name>: true` or `false`, and `workflow_configs.<name>: <path>` |
| Project | `climate.sources`, `climate.forcing`, `climate.selected` | Named sets under `climate.forcings`, and `climate.default_forcing` |
| Project | Model building `observations`; historical climate analysis `rain_gauges` | `observations.river_discharge` (`path`, `time_label`) and `observations.met_stations` |
| Project | Historical climate analysis `diagnostics.climate_indices.seasons` | `climate.seasons` (default DJF, MAM, JJA, SON; `{}` for annual only) |
| Historical climate analysis | `diagnostics.max_missing_days_*`; `pt_temperature_source` | Project `climate.map_reference`; removed, ERA5 temperature is always used |
| Historical climate analysis | `plotting.comparison`, `.source`, `.location`; `diagnostics.annual_spatial_anomalies` | `plotting.view` (`comparison`, `individual` or `both`) and `plotting.scales`; `plotting.annual_anomaly_maps` |
| Projection analysis | `catalog`, `reference_window`, `future_windows` (list) | Optional `projections_catalog`, optional `reference_period`, `future_periods` (named mapping) |
| Projection analysis | `variables` as a mapping of settings | `variables` as a list, with `variable_options` |
| Model building | `simulation_window`; `engine.build_config`, `engine.waterbodies_config` | `run_period`; `hydromt.build_config_path`, `hydromt.waterbodies_config_path` |
| Model building | `plotting.spatial`, `.forcing`, `.location`; `evaluation.budyko` settings | `plotting.input_maps`, `.forcing_figures`, `.scales`, `.view`; `evaluation.budyko: true` |
| Scenario generation | `simulation_window`, `weathergen_config` | `future_period`, `generator_config_path` |
| Scenario generation (delta change) | `projections: {ensemble, future_windows}`, `pet: {mode: projection_ratio}` | `future_periods`, `scale_pet: true`; `schema_version` is optional |
| Hydrological simulation | `operations`, `indicator_sets`, `indicator_set_definitions`, `indicator_selection`, `indicator_evaluation` | `steps: {simulations, indicators}` and `indicators: {sets, custom_sets, options, subset, evaluation}` |
| Advanced settings | `runtime.julia_threads` | `runtime.historical_julia_threads` |

The earlier `workflows.<name>: {enabled, config_path}` form is still accepted, but one project file cannot
mix it with the current form. Archives and the saved forcing-set settings of earlier runs keep their original
bytes and meaning.

Some changes cause one-time reruns or changed outputs:

- A project that compared several datasets but used only one as forcing now declares one forcing set per
  dataset. Model building reruns once in the
  [per-set layout](../../docs/technical-manual/forcing-comparison.md#named-recipes); start a new simulation
  experiment afterwards.
- Every compared dataset can now drive the model, so each must cover at least 16 years.
- Climate indices gain seasonal rows; set `climate.seasons: {}` to keep annual values only. Historical
  climate analysis always calculates the subbasin tables.
- Model building recalculates the forcing comparison once. With several forcing sets, the default
  `view: comparison` omits the per-run reporting-location figures.
- The bundled weather-generator settings file is now `config/defaults/weathergenr_config.yml`. Rerun
  scenario generation before running hydrological simulation on its own.

## Deprecated settings

These settings are still accepted; replace or remove them.

- **Historical climate analysis.** Old top-level `source_figures`, `location_figures` and `subbasin_figures`
  are still accepted with deprecation warnings (`view: both` and `locations`); conflicting declarations are
  errors.
- **Model building plots.** Legacy `forcing_plots`, `evaluation.station_plots` and `evaluation.subbasin_plots`
  are accepted with deprecation warnings; both evaluation switches map to the `locations` scale. Conflicting
  declarations are errors.
- **Model building `historical_run`.** The former `historical_run` setting, which saved named copies under
  `simulations/historical/`, is no longer used. It is accepted with a deprecation warning and ignored; remove
  it from the configuration.
- **Forcing sets.** `climate.forcings.<name>.temp_pet_source` is still read as `temp_source`; supplying both
  spellings is refused. With one forcing set, reading the configuration warns `temp_pet_source is deprecated;
  use climate.forcing.temp_source`; with several forcing sets it is accepted without a warning.
- **Scenario-set selection.** `scenario_collection.manifest_path` in the simulation file is deprecated.

## Schema 2 and earlier file forms

- `schema_version: 2` keeps file bases relative to the directory the command runs from. `workflow_configs`
  paths are always relative to the project file, including schema 2. Rain-gauge files under
  `observations.met_stations` also keep that base.
- Schema 2 uses these legacy path rules; changing the version alone does not convert paths.
- Legacy flat stochastic files remain supported under project schemas 2 and 3. Nested stochastic settings
  normalize to the same effective generation inputs. Existing stochastic collection selection and reservation
  behavior are preserved.
- Legacy source files remain supported with migration notices, and run-record archives keep their original
  bytes.

## Outputs from earlier versions

### Historical climate analysis

- Older saved figure metadata remains readable in place. Rerendering reads projects written before layout 3
  from their per-table files.
- Rerunning annual departure maps retires previously managed PNGs from the older
  `plots/annual_anomalies/page_001/` layout after writing the replacement figures directly under `plots/`.
- The rain-gauge location view replaces the former comparison `plots/subbasins/`. The `rain-gauges` rerender
  family continues reading legacy `source_comparison/stations/` (`comparison/stations/` before layout 3) or
  `historical/rain_gauges/` products. Older flat basin tables are readable by the comparison rerender command.
  Rerunning historical analysis writes the new layout; obsolete generated directories from earlier runs should
  be retired separately after verifying the replacement products.
- Legacy climate-index bundles remain readable and are preserved; the current calculation does not delete
  existing case evidence. Spatial index maps are no longer generated; previously inventoried index maps are
  retired after successful rendering, and unrelated files are preserved.
- Gauge-only comparison sites written before 2026-11-30 used `station_id_<sha256>` for any gauge ID other than lowercase letters and digits (such as `RG01`). They now use the readable token (`station_rg01`) in `locations.csv`, the location tables and the `plots/locations/` folders. Rerunning historical analysis writes the new names; delete the old `station_id_*` folders after verifying the replacement. Gauge IDs that differ only in case or punctuation are now refused and must be renamed in the station file.
- Prepared-store slices written before 2026-11-30 sit in `<dataset>_<window>_prepared_<12 hex>/`. They now go to `<dataset>_<window>_external/`; the next run that declares the forcing set re-admits the prepared store there. Delete the old `_prepared_*` folder after verifying the replacement. Two forcing sets that supply the same dataset through `prepared_store_dir` are now refused; keep one.
- WF4 orography copies written before 2026-12-01 sit in `data/climate/ancillary/<source>/<12 hex>/`. New copies go to `data/climate/ancillary/_engine/<source>/<12 hex>/`; an existing copy with the same content is used where it is, because retained experiments name it. Keep the old folder while any experiment references it.
- Historical stores of forcing sets that change their dataset's extraction were written before 2026-12-01 to `<dataset>_<window>_<12 hex>[_external]/`. They now live in `<dataset>_<window>_<set>[_external]/`. The next run that declares the set cuts the new store from the old one through its record (a prepared store is cut again from `prepared_store_dir`), then removes the old folder. Its map reference and source comparison are recomputed once, because they record the store's path. A delta-change experiment bound to such a set as its default forcing records the store's path in its reservation, so continuing it is refused; start it again with `--new-experiment`. Stochastic collections are matched by content and stay reusable.
- Historical climate stores written before 2026-11-29 carry a `climate-store-record/2` extraction record (or none), which names extraction code bytes rather than a method revision. Native ERA5 stores written by main `d2bf5835` (code `a545f352…`) are adopted as revision 2 and get a `/3` record; all other such stores are extracted again once on the next run that declares them. Stores of the default CHIRPS and mixed E-OBS-rain forcing sets, and of direct PET, can then differ in their edge cells, whose companion, PET and elevation inputs are now read over whole cells.

### Map preparation after an upgrade

Map preparation records normalize Python source line endings to LF, so equivalent toolbox folders on Windows
share code hashes. Input data, catalogs and environment locks keep byte-exact hashes. After upgrading from
byte-exact Python hashes, regenerate the prepared fields once. If historical climate analysis reports
`stale preparation identity`:

1. Run the single-workflow run command with your usual config and output directory, targeting
   `--target produce_historical_map_reference` and forwarding
   `-- --forcerun prepare_historical_map_fields_era5 prepare_historical_map_fields_chirps` (include only
   sources declared in your project).
2. Preview with `--dry-run`, then execute without it.
3. Resume the normal workflow command.

This rebuilds map fields and their reference without forcing climate extraction.

### Projection analysis

- Individual `cmip6_delta_monthly_*.png` curve sheets are no longer produced. Previously managed copies are
  removed when their figure directory is regenerated.
- For older runs without saved gridded changes, figure rerendering reconstructs spatial changes from their
  local raw slices and scalar run records in the review destination; those inputs must still be available.
- The catalog adapter mappings added for projected PET can invalidate
  earlier raw-slice records, including P/T-only caches, under the existing catalog-integrity policy; unchanged
  output values do not imply unchanged cache keys across toolbox revisions.
- Delta-change generation needs gridded changes of inventory schema 2 or later. Run projection analysis alone
  with `-- --forcerun prepare_projection_analysis` to rewrite older gridded changes (inventory schema 1).

### Scenario sets

- Sets from earlier versions stay where they are (`scenarios/_engine/data/<id>/`) and are listed in the index
  as `retained-<id>`.
- Projects generated before the current scenario-set layout may still hold top-level copies and
  `scenarios/_engine/current.json`; these are no longer refreshed and can be deleted.
- New sets write the generator settings as `weathergenr/weathergenr_input.yml`; earlier sets keep
  `weathergenr/weather_generation_input.yml`. Both stay readable, because each set's record names its
  own file; new sets also list it in `config/SOURCES.md`. Scripts that open the file by name should
  read the path from `config/run_record.yml` (`generated_inputs`) instead.

### weathergenr 3.0.0

Run `pixi run install` (or `pixi run install-rdeps`) after updating the toolbox: scenario generation needs the pinned version. The package's [release notes](https://github.com/Deltares-research/weathergenr/blob/v3.0.0/NEWS.md) describe every change.

- **Scenario sets re-key.** The annual model and the daily resampling both changed, so the same seed gives different weather. Regenerating creates a new set; saved sets stay readable and selectable. Start a new WF4 experiment for a regenerated set. Compare sets by their evaluation, not by seed.
- **Retired setting.** A project file named by `generator_config_path` must drop `generate_weather.annual_knn_n`, which weathergenr now ignores. A new request that still sets it is refused by name.
- **New required settings.** The same file must state seven settings under `generate_weather`. A new request without one is refused, and the message gives the line to add. These values keep the package defaults:

  ```yaml
  generate_weather:
    n_components: 3       # 0 = simulate the area average alone, as before
    obs_period: null      # null = the longest run of complete years
    wet_threshold: 1      # mm/day; null = the previous definition of a wet day
    heat_var: null
    cold_var: null
    hot_q: 0.95
    cold_q: 0.05
  ```

  `n_components` and `obs_period` change the generated weather. The other five change only the evaluation tables and figures.
- **New files.** `weathergenr/output/` gets `ensemble_check.csv` and `fit_summary.csv`, and `weathergenr/plots/` gets `warm_annual_components.png`.
- **Diagnostic figures change.** Wet days are now days above 1 mm in every cell and month, and a spell counts once at its full length, so spell and wet-day figures cannot be compared with those of earlier sets. The annual precipitation figure has one panel per series, and the monthly cycle shows the realizations as a range.

### weathergenr 2.2.2

Run `pixi run install` (or `pixi run install-rdeps`) after updating the toolbox.

- **Scenario sets re-key.** The WARM filter now compares candidates with the whole observed record instead of its last years, so the same seed selects different realizations. Regenerating creates a new set; saved sets stay readable and selectable. Start a new WF4 experiment for a regenerated set.
- **Diagnostic figures change.** The conditional precipitation correlation figure takes one square panel per regime and variable pair, the wavelet figures share their period and power axes, and year axes scale their ticks with the span.

### weathergenr 2.2.1

Run `pixi run install` (or `pixi run install-rdeps`) after updating the toolbox: scenario generation needs the pinned version.

- **Scenario sets re-key.** The generator version and the `stochastic-collection` method revision both enter the collection identity, so regenerating creates a new set with different values. Saved sets stay readable and selectable; start a new WF4 experiment for a regenerated set.
- **Retired setting.** A project file named by `generator_config_path` must drop `apply_climate_perturbations.enforce_target_mean`. weathergenr always matches wet-day means now, once per calendar month and cell over the full period instead of separately in every year. A new request that still sets the key is refused by name.
- **Precipitation variance bounds now act.** With `scale_var_with_mean: true` (the default), `climate_perturbations.precip.variance` was ignored; it now multiplies the squared mean factor. Bounds of 1.0 keep the mean-only scaling. Review any project with other bounds before regenerating.
- **Transient runs** now square each year's mean factor for the variance, instead of ramping towards twice the squared selected factor minus 1.
- **Evaluation figures** compare the full observed conditioning period with the full simulated period, not a randomly placed window of equal length.

### Historical model evaluation and comparison

- Per-run discharge figures now generate under `plots/locations/`, with inventories under `_engine/plots/locations/`. Rerun model evaluation with location figures enabled to regenerate them. Earlier `plots/stations/` figures and `_engine/plots/stations/` inventories remain on disk and can be archived after verifying the replacements.
- New historical forcing and model comparisons write `tables/locations.csv`. The `historical-hydrology` rerender command still reads saved comparisons that record `tables/stations.csv` in their checksums. Keep the saved table paths and manifest together.

### Hydrological simulation

- Old native-only results are not upgraded or rewritten: create new historical runs/experiments.
- Existing native-grid inventories keep their original checksum and reader semantics.
- Older run records without measured elapsed seconds remain unavailable.

### Line-ending-neutral digests (t058)

Code, catalog and style digests now fold line endings to LF, so checkouts of one commit agree. This changes some identities and rule parameters once:

- **WF4 experiments re-key.** The forcing unit evidence no longer carries the extraction code's bytes or raw catalog bytes; it records the newline-normalized catalog content and the `historical-extraction` method revision, and the response-reader revision is newline-normalized. Every `simulation_id` therefore changes once: continuing an existing experiment's simulation is refused, so simulate with `--new-experiment`. Saved responses stay readable, and new indicator sets can still be computed from them: the reader also accepts the same reader code's pre-t058 revision from a CRLF or an LF checkout.
- **WF3 collections do not change.** A stochastic `collection_id` keys on the basin cells and the historical store's content only; catalog and template snapshots are recorded, not keyed. Delta collections carry a fixed unit-evidence text.
- **Rules rerun once per project on a CRLF (Windows) checkout,** because their parameters now carry normalized digests: WF0 climate-index export, annual anomalies, diagnostic and location figures, rain-gauge comparison, basin overview, map preparation and map reference; WF1 forcing conversion and the rules keyed on `method_revisions.json`; and every rule recording `CONFIGURATION_INPUTS_DIGEST` or the source configuration. A rerun follows the hashed file's own line endings: toolbox code and style follow the checkout, while a project configuration, gauge file or referenced catalog holding CRLF reruns its rules once on any checkout. Rules whose code changed in t058 rerun everywhere.
- **Climate-index results** written since t057 on Windows stay readable; earlier ones, and ones written on Linux before t058, recompute.

## Delta-change/1 and /2

Versions 1 and 2 (explicit historical and projection files, `reader`, `simulation_window`) are read-only:
their saved collections under `scenarios/_engine/collections/` stay readable and selectable by
`scenario_collection: {name: retained-<id>}`, `{id: ...}` or `manifest_path`, but new generation refuses
them, and `scripts/generate_delta_scenarios.py` is retired. To regenerate:

1. Run `analyze_projections` for the ensemble and horizons you used as projection files.
2. Replace the settings with the `delta-change/3` block in
   [delta-change scenarios](../../docs/technical-manual/delta-change-scenarios.md#configure).
   `historical_path`, `source_like`, `reader`, `reference_period`, `future_period`, `members` and
   `factor_layout` are removed; `simulation_window` becomes the projection-analysis reference period (or
   `historical_override.period`).
3. Generate through the run command. Periods and members now follow projection analysis, so the new set
   differs from the old one.

Unreleased `delta-change/3` sets written with `projections.window_id` before this layout must be
regenerated.

## Output-directory layout versions

A new output directory records the [layout](../../docs/guide/glossary.md#layout) it was written with in
`config/_engine/layout.json` (layout 5 for this toolbox version); a directory without it uses layout 1. The
[run commands](../../docs/guide/glossary.md#run-command) refuse a directory written with a different layout:
set `project.project_dir` to a new folder and rerun. Existing directories are not converted.

## Notes removed from public pages

- **Copying a trial.** Schema-2 sources are refused by `--from-trial` with guidance. Migrate a schema-2 copy
  explicitly before using it as a source.
- **Case creation errors.** `Legacy split-layout case exists` or `Legacy flat case detected` means a case with
  this name already exists in an older layout: under `applications/` or `runs/` in the cases folder, or with
  `project_config.yml` directly in the case folder. Choose a new case name, or first copy the old case into a
  named trial, following [Copy and verify an existing case](#copy-and-verify-an-existing-case).
- **Earlier configuration keys.** Earlier keys in the workflow files, the earlier locations of the observation
  settings, the earlier `climate.sources`, `climate.selected` and `climate.forcing` keys and earlier
  delta-change keys are refused; [renamed configuration settings](#renamed-configuration-settings) explains
  the conversion and its one-time reruns.
- **Map preparation.** If historical climate analysis reports `stale preparation identity`, follow
  [map preparation after an upgrade](#map-preparation-after-an-upgrade).
- **Model building `historical_run`.** The setting is ignored; see
  [deprecated settings](#deprecated-settings).
- **Weather-generator figures.** New scenario sets save them in `weathergenr/plots/`. Sets generated before
  2026-12-11 keep `weathergenr/evaluation/plots/`; do not move those files, because the set record lists them by
  path. Perturbation figures drawn later for such a set are not in its record, so the results catalogue does not
  show them.
- **Saved scenario sets.** Sets from earlier versions are kept in `scenarios/_engine/data/<id>/` and
  `scenarios/_engine/collections/<id>/`.
- **Reuse of older stores and slices** (moved from the configuration reference's data-reuse list):
  "Stores extracted before records existed, or by other extraction code, are never reused." "A CMIP6 raw
  slice is reused when its recorded hash matches, including slices fetched before this feature."
