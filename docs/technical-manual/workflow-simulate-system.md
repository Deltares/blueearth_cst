---
title: "Hydrological simulation and indicators"
format: html
---

Hydrological simulation combines the prepared basin model with generated weather to assess responses
across climate conditions. It saves daily time series and calculates indicators at reporting locations.
Compatible indicator calculations can also use saved simulations without rerunning the model.

## Inputs {#inputs}

- **Prepared basin model.** Completed Wflow-SBM model and the information needed to prepare its forcing.
- **Historical end state.** Model building's `historical/<forcing-set>/run/outstate/outstates.nc`, the default
  initial state for every run unless the model TOML configures its own warm state. `<forcing-set>` is the set
  selected by `simulate_system.historical_forcing`, such as `era5`, when `climate.forcings` declares two or
  more sets, and `default` when it declares one.
- **Generated weather.** Climate NetCDFs for selected runs, including pressure and radiation alongside
  perturbed rainfall and temperature.
- **Saved responses for indicators-only calculations.** Rounded per-variable CSVs and records of available
  variables and locations, used when recalculating indicators without new simulations.

HydroMT-Wflow prepares model-grid forcing and recalculates potential evapotranspiration; pressure and
radiation receive no separate climate-change perturbation. See
[weather-to-forcing preparation](model-preparation.md#weather-to-forcing) for details.
Changing the model or weather experiment requires a new experiment; missing variables require new
simulations. Climate projections are not simulation inputs.

## Configuration {#configuration}

**Project settings** define saved variables through `model.outvars` and reporting locations through
`basin.output_locations`. The simulation period comes from the selected weather-generation experiment.

**Workflow settings** select simulations, indicators and computing resources. The annotated template is
`config/templates/example-basin/project_config_simulate_system.yml`.

| Setting | Purpose |
|---|---|
| `steps` | `simulations` and `indicators` switches; each defaults to true. |
| `indicators` | `sets`, `custom_sets`, per-set `options`, an optional `subset`, and `evaluation`: `partial` (default) writes gaps as unavailable with a warning; `strict` refuses. |
| `include_unperturbed` | Include reference simulations required by reference-based indicators. |
| `initialization` | Initial state (`auto`, `historical`, `cold`) and discarded `warmup_years` (default 1). |
| `experiment_name` | Name of the saved experiment. |
| `scenario_collection` | Advanced selection of a saved weather experiment. |
| `compute` | Julia threads, concurrent batches, batch size and reserved disk space. |
| `output.netcdf_grid` | Optional native grids for every selected run; independent of historical output. |
| `output.csv.decimal_places` | Saved daily scalar precision, default 5; see [precision](configuration.md#csv-precision). |
| `historical_forcing` | `default` (or omitted) or a named forcing set; see below. |

**Historical forcing selection.** With
[several forcing sets](configuration.md#named-historical-forcing-recipes), `historical_forcing` chooses the
forcing set whose `wflow_sbm_<id>.toml`, model record, forcing preparation, end state and historical
Qcrit discharge the experiment uses. Projects with one forcing set accept only `default`. Hydrological
simulation refuses a forcing set that model building has not simulated, a scenario set whose forcing
extraction differs from the forcing set, and any non-default forcing set for delta-change scenario sets, which
record no forcing set. An existing experiment keeps the forcing set it was created with: changing the
selection requires `--new-experiment`, and indicators-only recalculation refuses a different selection.

Scenario selection normally follows the project's scenario-generation settings. Omitting unperturbed
simulations does not remove the reference weather saved by scenario generation. See
[indicator requests](indicator-requests.md) for selection syntax and
[configuration](configuration.md#workflow-settings) for advanced settings.

## Processing sequence {#rule-flow}

![Hydrological simulation and indicators: scenario and calculation selection, Wflow runs in batches, saved daily time series and indicator calculations, with saved simulations reused for new indicator calculations.](assets/workflow-wf4.svg){width=100% fig-alt="Two-column flow diagram. Main column, top to bottom: select weather scenarios and calculations; check model and save simulation settings (model, selected scenarios and run period); prepare forcing and run Wflow batches (new simulations only); save simulated daily time series (Wflow CSV outputs and variable information); calculate assessment indicators (indicator tables and contributing realizations). Side boxes: saved simulation time series, reused for new indicator calculations; prepare named indicator results (tables, units and data availability). A note says dashed boxes mark preparation by the run command and that indicators can use saved simulations."}

The workflow checks the model and selected scenarios, prepares forcing and runs Wflow. Each run starts
from the selected [initial state](hydrological-simulation.md#initial-conditions-and-warm-up) and first
simulates its discarded warm-up years. Indicators are then calculated from saved daily responses.
Simulations can run alone, or compatible saved responses can supply indicators-only calculations when
the required variables, locations and periods are available.

Execution uses `scripts/simulate_system.py` or `scripts/run_workflows.py`, as described in the
[running guide](../guide/running.md). Each completed indicator set is saved independently, so the final
command outcome and each set's availability determine whether all requested calculations succeeded.

## Outputs {#outputs}

Results are saved under `experiments/<experiment-name>/`, relative to `project_dir`.
The main outputs are:

- **Daily responses (`simulations/<run_id>/output_<code>.csv`).** Rounded per-variable time series;
  their record is `_engine/simulations/<run_id>/response_tables.json`. Warm-up days are discarded before
  saving. Native scalar CSVs (`_engine/wflow_runs/`) and forcing NetCDFs (`_engine/forcing/`) are
  temporary; indicators read the saved tables.
- **Model settings (`_engine/run_settings/<run_id>.toml`).** Settings associated with each run; Wflow's
  own logs are in `_engine/wflow_logs/`.
- **Optional native grids (`simulations/<run_id>/output_grid.nc`).** One saved file per run,
  containing all requested variables and native layers over the full native clock, warm-up included.
  See [grid settings](configuration.md#netcdf-grid).
- **Simulation records (`_engine/simulation.json` and `_engine/response_inventory.json`).** The model
  and scenario experiment used, completed simulations and available response data.
- **Indicator results (`results/indicator_sets/<set-id>/`).** Run and group indicator tables,
  `group_members.csv`, `group_metadata.csv` and the `indicators.csv` dictionary of units and methods.
- **Calculation records (`_engine/indicator_sets/<id>/`).** Saved indicator definitions, table
  hashes, included simulations and evidence of how calculations were completed. The tables themselves
  are stored once, in `results/indicator_sets/<set-id>/`; a set whose tables are missing or edited
  there, or that is selected again after another definition replaced it, is recomputed.

Indicator tables use `<token>_run_indicators.csv` and/or `<token>_group_indicators.csv`. Each value
identifies its indicator, location and run or group, with a status and reason where needed.
See [saved results](saved-results.md) for detailed schemas and reuse requirements.

## Diagnostics and interpretation {#interpretation}

- **Climate responses.** Scenario lookups link simulated responses and indicators to climate
  perturbations and realizations. Reference-based indicators require the corresponding unperturbed
  simulations and suitable comparison periods.
- **Unavailable values.** Missing or undefined indicator values are not zero. Status and reason
  fields explain which calculations could not be completed.
- **Completed sets.** One indicator set can finish even when another fails, and named result folders
  may therefore contain results from different runs. The final command outcome and availability
  records establish which results are ready to compare.
- **Recalculation.** Compatible indicator requests can use saved responses without rerunning Wflow.
  Indicators-only execution adds results to the existing experiment without creating simulations or
  merged simulation logs and benchmarks.

[]{#local-calculation-sets}

The [indicator references](indicator-extension.md) describe the five calculation sets and custom
extensions. The full `flood_risk` example includes unsupported probabilities; eligible 2- or 10-year
declarations must be selected explicitly as shown in [indicator requests](indicator-requests.md).

[]{#integrity-and-numerical-rechecking}

[Inspection commands](indicator-requests.md#integrity-and-numerical-rechecking) describe integrity
checks and numerical rechecking. Integrity checks do not make stale results reusable, and numerical
rechecking has additional prerequisites.

See the [processing rule reference](workflow-rule-reference.md#simulate-system) for individual steps.

## Browse annual response surfaces

From the toolbox folder, generate a self-contained HTML viewer for a saved stochastic experiment, then open the path printed by the command in a browser.

```powershell
pixi run python scripts/view_results.py --experiment "path/to/outputs/experiments/experiment_01"
```

The default file is `results/interactive_viewer.html` in the experiment. Use `--output` to choose another HTML file. Regenerate it after updating an indicator set. It opens offline and can be shared as one file.

Choose a reporting location, named indicator set and indicator. The surface uses the saved group values in the declared indicator units. The axes show the imposed changes in annual mean precipitation (%) and temperature (°C). The viewer accepts designs with the same settings in all twelve months and unchanged precipitation variance. The square plot draws contours through complete neighbouring grid cells. Each contour crosses a cell edge by linear interpolation and follows a straight line inside the cell. For saddle cells, the mean of the four corners determines which regions connect. The viewer uses the same contours for hover values and projection classification. Isolated simulated values remain visible as points. The threshold starts at that reference when available. Select the vulnerable side according to the decision. Equality meets the threshold. Choose Binary to show acceptable and vulnerable regions, Bands for graduated colours, or None to keep only the threshold contour. The colour bar marks the unperturbed reference and the selected threshold.

The viewer discovers annual change-factor tables under the same output directory. With several eligible ensembles, the surface opens before you choose an overlay. Select an ensemble to inspect its projections, or use `--projections` with `--experiment` to supply a specific annual table. Check that the projection reference climate is comparable to the climate used to generate the scenarios. Select a future period and SSPs to inspect model-member projections and their effective reference and future windows. Counts show vulnerable members among classified members. The viewer reports out-of-grid projections and missing responses separately. The surface can also be explored without projections.
