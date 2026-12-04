---
title: "Climate-projection analysis"
format: html
---

Projection analysis places the chosen stress-test range in the context of projected climate changes.
It compares basin-average temperature and precipitation between historical and future periods across
selected models and emissions scenarios. The results provide context for interpretation without
determining the weather scenarios used in the stress test.

The run-settings block lists analysis variables by short name, selected calculation methods and
area-weighted aggregation. It shows up to three climate model names with the total model count.
Ensemble counts use resolved model–member pairs without counting members again for each scenario;
larger ensembles show the member-count range per model. Scenario-dependent membership is flagged.

## Inputs {#inputs}

- **Basin definition.** Geographical extent used to calculate basin-average climate changes.
- **Climate projections.** Historical and future climate data for selected models, scenarios and members;
  see the [dataset reference](climate-projection-data.md) for current support.
- **Projection catalog.** Data-access information for the selected ensemble, currently provided through
  the [CMIP6 catalog](catalog-climate-projections.md).

A hydrological model and historical-forcing extraction are not required.

Missing period coverage is reported for each combination, and usable combinations can continue.
If none are usable, change-factor tables contain headers only; corrupt data and incompatible
calendars remain errors.

### Excluded model

Climate-projection analysis excludes CMIP6 `THU/CIESM` completely, across all variables, experiments and
members, because its published precipitation has an invalid scale. Excluding the whole model keeps the
ensemble consistent across variables; it does not establish a defect in temperature. See
[Monerie (2026), section 4](https://doi.org/10.1088/2515-7620/ae661c) for independent evidence of the
precipitation problem.

- Requested CIESM combinations remain in coverage and composition records as `source_quality_excluded`, with
  the reason and counts, but create no acquisition jobs and contribute to no analysis or change-factor
  products.
- Member overrides cannot restore the model. No speculative rescaling is applied.
- Existing source caches are preserved; rerunning projection analysis rebuilds affected derived products using
  the reduced ensemble.
- A request containing only excluded models fails with no resolved combinations.

## Configuration {#configuration}

**Project settings** define the basin through `basin.region` and `basin.resolution`.

**Workflow settings** define the projection ensemble and comparison periods. The annotated template is
`config/templates/example-basin/project_config_analyze_projections.yml`.

| Setting | Purpose |
|---|---|
| `ensemble` | Projection ensemble name, currently `cmip6`. |
| `projections_catalog` | Optional projection catalog; default the generated `toolbox:config/catalogs/cmip6_data.yml`. |
| `models`, `scenarios` | Climate models and emissions scenarios. |
| `members.preference` | Preferred ensemble members. |
| `members.selection`, `members.overrides` | Optional member-selection refinements. |
| `reference_period` | Historical reference calendar years; default `climate.window`, cut back to 2014. |
| `future_periods` | Future periods keyed by output label, e.g. `{mid: {start: 2046, end: 2054}}`. |
| `variables` | List of variables to analyse, e.g. `[precip, temp]`. |
| `variable_options` | Per-variable settings: derived-variable methods or a custom variable's full declaration. |
| `stats` | Summary statistics. |

Each projection is compared with its own modeled historical reference, independently of the observed
record used for model building. Temperature changes are additive in °C; precipitation changes are
relative. Seasonal results use DJF, MAM, JJA and SON; `climate.seasons` does not apply here yet.
See [execution and run management](configuration-and-execution.md) for running the workflow.

A custom variable is listed in `variables` and declared under `variable_options` with `source` (the
catalog's renamed variable), `canonical` (`rate` or `state`), `units` and `change` (`relative` or
`absolute`):

```yaml
variables: [precip, temp, tmax]
variable_options:
  tmax: {source: tmax, canonical: state, units: degC, change: absolute}
```

### Optional projected PET

[]{#selecting-pet}[]{#required-inputs}[]{#calculation}[]{#spatial-averaging}[]{#change-reporting}
[]{#saved-products}[]{#reruns}

List `pet` in `variables` and set `variable_options.pet: {method: makkink}` to estimate PET. See
[projected PET](projected-derived-variables.md#pet).

### Optional projected dew point and wind

[]{#selecting-the-variables}[]{#dew-point}[]{#wind-speed}[]{#spatial-averaging-and-support}
[]{#saved-products-and-records}[]{#reruns-and-qualification}

List `tdew` and/or `wind` in `variables` and set their `method` under `variable_options`. See
[projected dew point and wind](projected-derived-variables.md#dew-point-and-wind).

## Processing sequence {#rule-flow}

![Projection analysis: shared basin products, CMIP6 data for each resolved model, scenario and member, monthly basin averages, future climate changes, window diagnostics and figures.](assets/workflow-wf2.svg){width=100% fig-alt="Two-column flow diagram. Left column, top to bottom: define basin boundary; fetch CMIP6 slices for each resolved model, scenario and member; calculate monthly basin averages (basin climate series in NetCDF); calculate future climate changes (annual and monthly CSVs and a coverage report). Right column: map basin, rivers and locations; plot projected climate changes (available PNGs and captions); prepare projection analysis (window diagnostics and availability). A note says change factors provide plausibility context."}

The workflow acquires available climate projections, calculates monthly basin averages and compares
historical and future periods. It then prepares diagnostic tables and figures; historical series can
serve several future scenarios. Data availability determines which comparisons can be produced.

## Outputs {#outputs}

Results are saved under `data/climate/projections/<ensemble>/` in the output directory.

### Main outputs

- **Climate data (`raw/` and `scalar/`).** Downloaded NetCDF grids and monthly basin-average series.
- **Change factors (`summary/`).** Annual and monthly changes in
  `<ensemble>_change_factors_annual.csv` and `<ensemble>_change_factors_monthly.csv`.
- **Coverage report (`report.md` and `summary/composition.csv`).** Available, partial and unavailable
  model–scenario–member comparisons; `_engine/provenance.json` records their sources.
- **Diagnostic tables (`analysis/`).** Coverage, changes, seasonal cycles, model agreement and
  variability, with effective periods and availability in `_engine/analysis_record.json`.
- **Native-grid diagnostics (`analysis/gridded_changes/`).** Annual and monthly changes for each
  paired model–scenario–member and analysis window. NetCDFs preserve source-grid coordinates;
  `members.csv` lists each grid file with its model, scenario, member and window; the full record of
  members, sources, windows, methods and unavailable comparisons is `_engine/gridded_changes_inventory.json`.
  Relative variables also carry `<name>_monthly_ratio` and the monthly reference and future means
  (`<name>_monthly_reference`, `<name>_monthly_future`). The ratio is missing where the reference mean
  is below the variable's `min_denominator`; the means remain, so dry cells can be reported.
- **Figures (`plots/full_period/` and `plots/period_<start>_<end>/`).** Available figures for the full
  record and analysis windows. `plots/figure_captions.md` and `_engine/plots/figure_captions.json` explain
  produced and unavailable figures; title inventories accompany them. Filenames follow the
  [projection-analysis naming profile](../../blueearth_cst/plotting/docs/figure-naming.md#cmip6-projections-wf2).

### Figures and maps

- Figures use the diagnostic tables, whose effective periods may differ from the change-factor tables.
- By default, each window also includes annual spatial matrices with model rows and scenario columns, and
  twelve-month spatial sheets per model/scenario/variable.
- Basin-average monthly changes are summarized by box plots.
- Spatial sheets summarize members by cell-wise median and keep their counts in captions. Every available
  combination is shown, including ensembles smaller than ten models.
- Native-grid maps use native GCM cells, clipped to the basin outline for display without interpolation. When
  the median model has fewer than four cells overlapping the basin, they are not drawn; `figure_captions.md`
  lists them under Not produced with the median cell count.
- Every basin also gets a model-agreement map per window and variable, one panel per scenario in two
  columns. Each model's annual change (median of its members) is remapped by spherical overlap area onto a
  common 1° latitude–longitude grid, AR6's grid for CMIP6 ensemble maps; a model contributes to a cell its
  finite native cells cover by at least half. Colour is the multi-model median where at least three models
  contribute, on the IPCC AR6 WGI `prec_div` and `temp_div` colour maps; when every value has one sign, the
  scale covers only that half from zero. Diagonal lines mark low model agreement, cells where fewer than 80%
  of models share the median's sign (IPCC AR6 WGI Atlas simple approach). Each 1° cell covers a different
  area from the basin as a whole, so its sign agreement can differ from the basin-mean classes of the
  robustness matrix. The map is computed when figures are drawn and adds nothing to the saved native-grid
  changes. Native-grid maps keep their own colour ramps.
- Temperature–precipitation change clouds number each model, with a key beside the plot, and show the range
  expected from interannual variability alone as a grey box. Each window has an annual and a four-season
  cloud; the full-period cloud has one panel per scenario.
- Annual temperature changes use day-weighted means; annual precipitation changes compare duration integrals,
  rather than averaging monthly percentages. Monthly precipitation factors are kept as future/reference
  ratios; display changes are `100 × (factor − 1)`.
- Each cell must have all monthly inputs in both complete analysis windows; dry or incomplete cells remain
  unavailable.
- Temperature and precipitation map ramps use IPCC AR6 `temp_div` and `prec_div`, with explicit signed scales
  and zero ticks. Maps share a scale across models/scenarios for each variable, window and temporal scope.
  Project `plotting.annotation` selects a title, caption or neither.

### Rerendering and records

These are projection diagnostics, independent of stochastic or delta scenario generation and requiring no
scenario set or Wflow model. Native-grid changes reuse local raw slices and the workflow's existing
calculations.

Figure rerendering uses saved gridded changes when available, checking recorded member hashes. See
[run records](run-records.md#wf2-product-attribution) for production records and
[results transfer](results-transfer.md) for export and import.

### Analysis failures and retries

Analysis checks its declared scalar/raw input sets before calculating tables. It checks record metadata for
JSON serialization before spatial diagnostics, then serializes the complete record before writing CSVs.
The record is written last. Metadata or spatial-preparation failures therefore stop before new CSVs or the
record are written by the analysis script.

This ordering does not provide an atomic bundle or preserve previous results across workflow failure.
Snakemake can remove declared products before execution and during failed-job cleanup; spatial diagnostics
can also be partially written before a failure. Correct the reported problem and rerun the workflow, reusing
compatible saved raw slices and scalar series. Individual remaining analysis files do not establish that
analysis finished successfully.

## Diagnostics and interpretation {#interpretation}

```{=html}
<span id="diagnostic-calculations-and-plot-reading"></span>
```

- **Reference and aggregation.** Temperature change is the future mean minus the reference mean;
  precipitation change is 100 × (future mean / reference mean − 1). Monthly averages account for
  month length in the model calendar; seasonal change diagnostics use precipitation rates, while
  seasonal totals are shown in mm.
- **Coverage.** Analysis keeps complete water years within the calendar bounds, labeled by their
  starting year. Seasonal diagnostics require at least 90% of the window's water years, rounded up,
  and at least three complete seasons; each season requires three finite months.
- **Ensemble spread.** Change summaries average members within each model and then weight models
  equally; paired temperature–precipitation plots use one point per model and scenario. Median,
  interquartile and full-range summaries describe differences among models, while annual absolute-value
  plots show member medians and ranges. These ranges are not probabilities of future basin outcomes.
- **Interannual variability.** Standard deviation is calculated after removing a linear trend;
  precipitation CV divides detrended standard deviation by the original mean total. A future/reference
  ratio of one means unchanged variability, and annual member ratios are combined geometrically
  within models. Invalid ratios are excluded and recorded, rather than treated as no change.
- **Historical variability bands.** Grey bands show a 90% range of differences between window means
  expected from historical variability, assuming independent years. Positive serial correlation
  would widen the bands; they do not measure uncertainty in the projected change.
- **Robustness of change.** `sign_agreement.csv` reports the fraction of models sharing the sign of
  the multi-model median after averaging members within models (`fraction`), the fraction whose change
  exceeds their own variability range (`exceed_fraction`, over the `n_variability` models with one) and
  a class (`robustness`). A change is robust when at least 66% of models exceed their variability and
  at least 80% share the sign; `agreed_sign` keeps the sign agreement without the exceedance,
  `conflicting` the exceedance without the agreement, and `no_robust_change` neither. The figure
  labels them robust signal, no robust signal with models agreeing on sign, conflicting signals and no
  change or no robust signal: the IPCC AR6 WGI Cross-Chapter Box Atlas.1 approach C classes, with its
  no change or no robust signal class split by the 80% sign criterion of the AR6 simple approach
  (approach B). Each model's variability is the 90% range of its mean change from the detrended
  reference-period standard deviation, not a pre-industrial control. They describe consistency, not
  significance or independent evidence, because related models are counted separately. A cell is
  classed only when more than half of its models with a change also have a variability range
  (`n_variability` > `n` / 2); otherwise `robustness` is empty, `exceed_fraction` is still reported,
  and the figure hatches the cell as excluded.
- **Dry periods and sparse ensembles.** Percentage changes exclude reference precipitation below
  the dry threshold (default 0.1 mm/day); CV also excludes dry future means. Hatching flags periods
  where at least half the models are excluded by this criterion, and affected summary plots omit
  scenario groups with fewer than ten models. Captions report eligible counts and omissions.

See the [processing rule reference](workflow-rule-reference.md#analyze-projections) for individual steps.

### Warming levels and historical observations

The full-period warming-level figure matches each model, realization and SSP to the bundled CMIP6 Atlas crossing table. Thresholds are global warming above 1850–1900. Local annual anomalies use the configured reference years on a January–December calendar. The 20 years from nine before through ten after the crossing year must all have finite temperature and precipitation estimates. Members are averaged within each model before the scenario median and range. The caption reports contributing models at each level, and `analysis/warming_levels.csv` records unmatched runs, levels never reached, missing Atlas scenarios and incomplete local windows. The crossing table is reproduced from the IPCC WGI AR6 Atlas under CC BY 4.0. [Source and method](https://github.com/IPCC-WG1/Atlas/tree/main/warming-levels) · [Atlas chapter](https://doi.org/10.1017/9781009157896.021) · [Iturbide et al. (2022)](https://doi.org/10.1038/s41597-022-01739-y) · [Licence](https://creativecommons.org/licenses/by/4.0/)

The historical seasonal-cycle figure uses retained E-OBS monthly basin tables from historical climate analysis under the same project’s `data/climate/historical/eobs*/tables/`. If multiple extracts exist, projection analysis selects the longest complete overlap with historical CMIP6, preferring the larger member sample and then the extract path when overlap lengths tie. Only members covering all selected years contribute. Monthly temperature is in °C and precipitation in mm/day. The historical model cycle represents the buffered grid box and E-OBS represents the basin. Use the record length and spatial supports when interpreting differences. The contributing model cycles, E-OBS values, extract name and years are retained in `analysis/historical_cycle.csv`. Projection analysis runs independently when E-OBS is absent and records the figure as unavailable.

### Sources of ensemble spread

`spread_partition.csv` reports a balanced two-way decomposition for each variable and horizon. Each included model must have estimates in every selected scenario. Model and scenario components are the variances of the corresponding marginal means. The interaction component is the mean squared residual after subtracting both main effects. Percentages use the total variance of the model–scenario means. The analysis requires at least two models, two scenarios and positive total variance. For the separate `within_sd` estimate, CMIP6 realization indices may differ within a group while the model, scenario, initialization method, physics and forcing indices must match. Replicate-group variances are pooled by their degrees of freedom. This SD is in °C or percentage points.
