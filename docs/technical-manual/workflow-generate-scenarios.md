---
title: "Climate-scenario generation"
format: html
---

Scenario generation produces daily weather for testing basin sensitivity to temperature and
precipitation changes. It generates stochastic realizations from the selected historical record and
applies analyst-defined monthly perturbations. Generation is independent of climate projections and
the hydrological model, allowing the resulting weather scenarios to be reused.

## Inputs {#inputs}

- **Historical climate data.** Selected NetCDF record used to train the weather generator.
- **Basin cells.** CSV identifying the climate-grid cells included in the basin.
- **Climate perturbations.** Monthly temperature and precipitation settings defining the tested conditions.
- **Weather-generator settings.** weathergenr settings, defaulting to
  `config/defaults/weathergenr_config.yml`; replace them with `stochastic.generator_config_path`.

Saved inputs and settings allow later checks that reused scenarios represent the same weather experiment.

## Configuration {#configuration}

**Project settings** define the basin, historical source and training record through `basin`,
`climate.default_forcing` and `climate.window`.

**Workflow settings** define the generated period and perturbation grid. The annotated template is
`config/templates/example-basin/project_config_generate_scenarios.yml`.

For schema-3 projects, set `method: stochastic` and place the settings below under `stochastic:`. The
alternative `method: delta_change` takes an inline `delta_change:` section
([`delta-change/3`](delta-change-scenarios.md), driven by the gridded changes from projection analysis).
Supply exactly the selected section; mixed methods, unknown methods and mixed flat/nested fields are refused.
Relative paths remain anchored beside their declaring workflow YAML.

| Setting | Purpose |
|---|---|
| `future_period` | Years covered by the generated scenarios. |
| `n_realizations` | Number of stochastic realizations per climate condition. |
| `seed` | Fixed integer or `auto` for a reproducibly derived choice. |
| `climate_perturbations.temp.mean.min/max` | Monthly temperature-change bounds in °C. |
| `climate_perturbations.precip.mean.min/max` | Monthly precipitation multipliers; 1 is unchanged. |
| `n_levels` within each axis | Number of sampled levels along that axis. |
| `trajectory` within each axis | `constant` or `transient` application of the change. |
| Precipitation `variance.min/max` | Wet-day variance multipliers; 1 adds no change beyond [scaling with the mean](weather-generation.md#variance-control). |
| `spell_factors.dry/wet` | Changes in spell length, without adding grid axes. |

[]{#field-constraints-and-refusals}

Monthly bounds contain twelve values, January–December; precipitation multipliers must be positive.
Realization and level counts must be positive integers, and the scenario start year cannot precede the
historical record's end year. The [weather-generation chapter](weather-generation.md) explains the
perturbation methods and generator settings.

## Processing sequence {#rule-flow}

![Scenario generation: stochastic weather under reference conditions, monthly climate perturbations and checked daily series, with completed scenarios reused when they already exist.](assets/workflow-wf3.svg){width=100% fig-alt="Two-column flow diagram. Main column, top to bottom: prepare historical climate (region, historical climate and perturbation grid); save weather-generation settings; generate stochastic weather (variability under reference conditions); apply monthly climate perturbations (perturbed and unperturbed reference members); check completed weather scenarios (daily weather series in NetCDF). Side boxes: reuse completed weather scenarios, skipping generation and transformation; prepare scenario files for use (series, lookups and configuration). A note says dashed boxes mark preparation by the run command and that completed scenarios can be reused."}

The workflow prepares historical data and the perturbation grid, then saves the generation inputs
and settings. It generates unperturbed weather and transforms every delivered series, including the
unperturbed references. Compatible completed scenarios can be reused without generating new weather.

The launch command performs input snapshots and experiment preparation before the generation rules.
Running through `scripts/run_workflows.py` completes both phases, as described in the
[running guide](../guide/running.md); a dry run does not create completed scenarios.

## Outputs {#outputs}

Paths below are relative to `project_dir`. Each scenario set has one folder, `scenarios/<name>/`. The name
defaults to `stochastic-<start>-<end>`; set `name` in the generation settings to choose another. A set with
new content under a used name gets `-2`, `-3`; an unchanged rerun reuses its set whatever the configured name,
which is then listed as an alias. Names are not part of a set's record of inputs and settings.

- **Daily weather (`series/<run_id>.nc`).** One NetCDF series per unperturbed or perturbed run.
- **Scenario lookup (`scenario_run_lookup.csv`).** Links run identifiers to realizations and
  points on the perturbation grid.
- **Perturbation lookup (`perturbation_lookup.csv`).** Twelve monthly temperature and
  precipitation changes for each grid point.
- **Generation settings (`config/` and `weathergenr/`).** Configuration, weather-generator settings and
  generation products.
- **Generator evaluation (`weathergenr/output/`).** `ensemble_check.csv` compares the realizations with the historical record, and `fit_summary.csv` lists each realization's difference; see [weather generation](weather-generation.md#generation-methods-and-spatial-dependence). Sets made before weathergenr 3.0.0 do not have them.
- **Generator figures (`weathergenr/plots/`).** Checks of the generated weather, and the
  [perturbation figures](#perturbation-figures) that compare it with the perturbed weather.
- **Set record (`_engine/collection.json`).** Completion, the record of inputs and settings, and the checked
  file inventory used by hydrological simulation.
- **Index (`scenarios/collections.csv`).** Every set in the project: `name, aliases, method, id,
  description, created, status`. It is rebuilt from the set records after each generation.

See [saved results](saved-results.md#scenario-exports-and-lookups) for lookup columns and
reuse requirements.

## Diagnostics and interpretation {#interpretation}

- **Unperturbed reference.** Each realization includes generated weather without imposed climate
  changes. It samples variability under the generator's reference settings rather than replaying
  the historical record.
- **Perturbation grid.** Temperature and precipitation levels combine to form the tested conditions.
  Temperature changes are in °C; precipitation changes in the lookup are percentages, although the
  configuration uses multipliers.
- **Trajectories.** A constant trajectory applies the full change from the start; a transient trajectory
  ramps from unchanged conditions to twice the selected change, subject to the generator's factor floor.
  These choices define different climate experiments and affect interpretation of the response.
- **Variability and spells.** The default generator settings scale precipitation variance with the
  square of the mean factor, multiplied by the variance bounds. Dry- and wet-spell factors
  adjust spell lengths without expanding the temperature–precipitation grid.
- **Reuse.** Saved inputs identify the weather experiment represented by each set of scenarios.
  Changed generation settings or incompatible source coverage cannot be silently substituted into it.

### Perturbation figures {#perturbation-figures}

The `perturbation_*.png` figures compare the unperturbed weather (Baseline) with the perturbed levels: panel a)
shows precipitation under the precipitation levels and panel b) temperature under the temperature levels. In
each panel the other axis stays at its level nearest to no change; when that level is not zero, the legend
names it. There are three figures: the seasonal cycle, the annual series and, with at least ten complete
years, return levels of the wettest and hottest day of the year. An axis without levels leaves its panel out.

- All values are averages over the basin's climate-grid cells, so single cells can be more extreme.
- Bands span the lowest to highest realization. They widen with the number of realizations and do not
  represent total climate uncertainty. Lines follow one realization, or the median in the return-level figure.
- A legend label gives the average change over the simulated years, or its mean over the twelve months when the
  change varies by month. With a transient trajectory the annual series ramps to twice that change.
- Return levels come from distributions fitted to resampled historical days, so long return periods rest on
  few independent events.
- At most eight levels are drawn per panel. The run log lists any level left out.

The figures follow the generator setting `generate_weather.save_plots`. Reusing a saved set does not redraw
them. Draw them for an existing set with:

```powershell
python scripts/plot_stochastic_scenarios.py --manifest <set>/_engine/collection.json
```

See the [processing rule reference](workflow-rule-reference.md#generate-scenarios) for individual steps.
