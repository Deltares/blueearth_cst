# Figure naming conventions

Last updated: 2026-11-05

Use this reference when adding a figure family or changing figure filenames. It collects shared naming
rules and workflow profiles in one place. A profile defines the exact filename structure and vocabulary
for its figures; the owning producer implements it.

## Shared rules

- Use lowercase `snake_case` for toolbox-defined filename tokens and the file extension. Preserve
  identifiers according to their owning contract rather than normalizing them independently.
- Name the scientific variable, diagnostic and spatial support consistently. Reuse an existing token
  when its meaning matches; distinguish an area average from a map extent or a station observation.
- Use the comparison directory for multi-source context. List participating sources in legends,
  captions and provenance rather than making the filename depend on the number of sources.
- Keep project names, workflow IDs, units and analysis periods in directories or metadata unless a
  profile needs one to distinguish products in the same output directory.
- Keep presentation variants, such as captioned copies, identifiable without changing the scientific
  figure's identity. Each profile specifies supported formats and how variants are stored.
- Treat existing filenames as interfaces: workflow outputs, reports and downstream readers may depend
  on them. Upstream-controlled names can remain explicit exceptions to toolbox naming rules.

## Workflow profiles

The observed water-balance profile uses `budyko_observed_runoff_coefficient_stations.png` directly in
the recipe's `plots/` (formerly `plots/budyko/observed_runoff_coefficient_budyko_stations.png`).
`model/plot_budyko.py` renders this retained-table station comparison inside the evaluation rule,
joining that folder's title/caption inventories; source recipe, period and station identities live in
its tables and methods record. Annotation modes use the same PNG path.

The WF1 historical forcing comparison (`model/plot_historical_comparison.py`) follows the WF0 field
order: `comparison_discharge_<diagnostic>_station<wflow_id>.png`, with diagnostics `daily`,
`monthly_cycle` and `flow_duration`. Each station has one set; whether it is observation-paired or
simulations-only is stated in the caption, not the filename.

The [historical climate profile](#historical-climate-diagnostics-wf0) below documents WF0. Other workflows
retain their current producer-defined filenames until their profiles are documented and checked here.
For example, WF1 forcing figures retain `forcing_<variable>_<kind>.png` under the
[CST plot-style rules](cst-style.md#figure-specific-decisions).
Moving this reference does not rename generated files or extend the WF0 builder to other workflows.

Add further profiles as sections in this document, using the shared rules and the
[extension procedure](#adding-or-changing-a-profile). Reuse the WF0 field order where it fits; document
only the additional distinctions or exceptions a figure family needs. Do not create a separate naming
rulebook for each workflow.

## Historical climate diagnostics (WF0)

The closed vocabulary and filename builder live in
[`climate_analysis/figure_naming.py`](../../climate_analysis/figure_naming.py). This profile applies to
WF0 source and comparison diagnostics; it is not a universal schema for every toolbox figure.

### Filename structure

WF0 figure filenames must use lowercase `snake_case` and follow:

```text
<dataset>_<subject>_<diagnostic>_<location>.<extension>
```

The fields mean:

- `dataset`: the dataset ID for a single-source figure, such as `era5`
  or `chirps`; use `comparison` for a figure containing multiple datasets.
- `subject`: the canonical variable (`precip`, `temp`, `pet`, `precip_temp`) or thematic index
  scope (`heavy_rainfall`, `heatwaves`, etc.). Avoid the redundant `climate_indices` prefix.
- `diagnostic`: concise meaning, such as `annual`, `annual_trend`, `monthly_cycle`, `timing`,
  `wet_spell_exceedance`, or `annual_mean_map`. Retain `map`/`box` when they distinguish products.
- `location`: `basin`, `source`, `sub<ID>`, `loc<ID>`, `station<ID>`, or a meaningful location name.
  Named locations use lowercase ASCII snake_case; missing, automatic or duplicate names fall back
  to their established IDs. Folder paths, captions and inventories retain the original IDs/support.

For comparison figures, the individual dataset names must appear in the figure
legend and run provenance, not in the filename. This keeps filenames stable as
the number of compared datasets changes.

### Controlled vocabulary

Logical API keys keep their established spellings; the filename builder shortens their exports:

| Logical key | Exported spelling |
| --- | --- |
| `annual_ts` | `annual` |
| `annual_trend_ts` | `annual_trend` |
| `monthly_clim_band`, `monthly_clim_line` | `monthly_cycle` |
| `annual_timing` | `timing` |
| `annual_clim_map` | `annual_mean_map` |
| `annual_rx1day_ts`, `annual_rx5day_ts` | `rx1day_annual`, `rx5day_annual` |
| `annual_sdii_ts`, `annual_wet_days_ts` | `sdii_annual`, `wet_days_annual` |
| `annual_intensity_ts` | `intensity_annual` |
| `monthly_spi`, `monthly_spi_fit` | `spi`, `spi_fit` |
| `monthly_anomaly_acf` | `anomaly_acf` |
| `annual_trend_interval`, `annual_trend_sensitivity` | `trend_intervals`, `trend_sensitivity` |

Stable logical plot-context keys used by producers (not literal exported filename tokens):

```text
annual_clim_map
annual_anomaly_map
monthly_clim_band
annual_timing
monthly_anomaly
monthly_spi
spi_events
annual_rx1day_ts
annual_rx5day_ts
annual_sdii_ts
annual_intensity_ts
annual_wet_days_ts
dry_spell_exceedance
monthly_anomaly_acf
annual_trend_interval
annual_trend_ts
seasonal_anomaly
monthly_spi_fit
annual_trend_sensitivity
daily_agreement
monthly_agreement
```

WF0 now groups Rx1day, Rx5day and SDII in `annual_intensity_ts`. The separate contexts and
`monthly_spi_fit` remain recognized for older exports; current WF0 does not emit those figures.

The machine vocabulary and descriptions live in `figure_naming.py`. `annual_ts` and `monthly_clim_line`
support annual overlays and monthly climatologies in location comparisons as well as the WF1 source
producer. `monthly_box` remains registered for the WF1 producer. `monthly_agreement` denotes complete
monthly observation/grid scatter panels. WF0 emits PNGs only. Optional captioned copies use the
same filename under `plots/captioned/`; captions never add a fifth field.

Optional annual spatial anomalies use `annual_anomaly_map` directly under the source's `plots/`.
If more than six year panels are requested, append `_page_01`, `_page_02`, etc. before `.png`;
a single figure has no suffix. `annual_anomaly_filename` owns this pagination exception. Exact dates
and panel membership remain in titles, captions and the source's retained anomaly record.

Climate-index sheets export `<dataset>_<scope>_<period>_<location>.png`, with scopes `spells`,
`heavy_rainfall`, `rainfall_characteristics`, `temperature_extremes`, and `heatwaves`. They replace
the combined `annual_indices_ts`/`seasonal_indices_ts` exports. Only available sheets are
emitted in the owned `plots/indices/` directory; `_engine/plots/indices/` holds their JSON inventories.
Comparison names omit the dataset field and its separator: the comparison directory supplies context.

Logical support keys remain explicit in the API:

```text
basin_avg
basin_ext
source_ext
subbasin_<id>_avg
subbasin_<id>_ext
station_<id>_avg
location_<id>_point
```

Do not abbreviate the canonical variables `precip`, `temp`, and `pet`. Avoid
`st` for station because `st` already identifies a stress-test member elsewhere
in the project.

### Which `<id>` each scope takes

`subbasin_<id>` and `station_<id>` use distinct identifier namespaces. The formulas are implemented
in [`identity.py`](../../spatial/identity.py):

| Scope | Column | Formula | Basin 1 example |
| --- | --- | --- | --- |
| `subbasin_<id>` | `subbasin_id` | `basin_id*100 + local_subbasin_number` | `101`–`104` |
| `station_<id>` | `wflow_id` | `basin_id*1000 + local_subbasin_number*10 + m` | `1010`, `1020`, … |

`m` is `0` for a subbasin's primary location and `1`–`9` for additional gauges. A subbasin figure
uses `101`; a station figure at its primary location uses `1010`. Their different digits keep a
subbasin area distinct from a model observation point.

Add new contexts or abbreviations to `figure_naming.py` and this reference, rather than spelling
them independently in plotting modules. The
[`figure-naming tests`](../../../tests/test_figure_naming.py) check admitted tokens and examples.
Location comparisons emit `annual_ts`, `monthly_clim_line` and optional
`monthly_agreement` with `location_<id>_point`. Declared locations use the established Wflow ID as
`<id>`; gauge-only sites use `station_<safe-token>`. The comparison's `locations.csv` maps these tokens
to spatial location codes and literal gauge IDs. The logical `_point` support distinguishes native-cell
point samples from area averages; the exported location token carries the name or `loc<ID>`.
Earlier gauge outputs used `station_<token>_avg` and `daily_agreement`;
legacy retained products remain readable through the `rain-gauges` rerender family.

Comparison figures omit the `comparison_` prefix; their directory supplies the context.

### Examples

```text
era5_precip_annual_trend_basin.png
era5_temp_annual_mean_map_basin.png
chirps_precip_monthly_cycle_basin.png
era5_precip_annual_trend_sub101.png
precip_rx1day_annual_basin.png
precip_temp_seasonal_anomaly_basin.png
precip_annual_loc1010.png
precip_annual_mainstem_mid.png
chirps_precip_wet_spell_exceedance_basin.png
chirps_heavy_rainfall_annual_basin.png
```

### Migration to shorter names (2026-11-08)

New WF0 renders use the shorter names. Scientific calculations, folder ownership, logical context/support
keys and retained-table filenames are unchanged. Captions/title inventories use the new PNG paths.
Original run PNGs remain historical evidence; render into a separate destination or preserve them before
regenerating. Do not infer spatial reduction from a dropped `_avg`, `_ext` or `_point` suffix: use the
diagnostic, location token and the retained support metadata. WF1 forcing and WF3 naming stay unchanged;
WF2 follows its own profile below.

## CMIP6 projections (WF2)

WF2 reuses the WF0 field order, `<dataset>_<subject>_<diagnostic>_<location>.png`, with `cmip6` as the
dataset and `basin` as the location of every basin-average product. The logical product keys and their
filenames live in `FIGURE_FILENAMES` in [`projection_figures.py`](../../projections/projection_figures.py);
native-grid maps are named in [`gcm_diagnostic_figures.py`](../../projections/gcm_diagnostic_figures.py).
The analysis window lives in the `period_<start>_<end>/` folder, never in the filename; full-record
products live in `full_period/`. Shape words (`ts`, `box`) and the unit word (`pct`) are omitted unless
they distinguish products. The annual water-balance product uses the subject `pet_water_balance`.

- `subject`: `temp`, `precip` or `precip_temp`; ensemble composition uses `ensemble_coverage` with no
  location field because it is not a spatial quantity.
- `diagnostic`: `annual`, `annual_anomaly`, `monthly_cycle`, `monthly_change`, `seasonal_change`,
  `seasonal_total`, `seasonal_mean`, `seasonal_sd`, `seasonal_cv`, `variability_ratio`, `change_cloud`,
  `change_cloud_seasonal`, `change_cloud_periods` (all windows, in `full_period/`), `sign_agreement`,
  `annual_change_map`, `monthly_change_map_<source_id>_<scenario>` and `annual_agreement_map` (the 1°
  model-agreement map, drawn for every basin; it avoids `change_map` so the native-grid maps' omission
  pattern `cmip6_*_change_map_*.png` never names it). Filenames map back to one product key, so the combined
  cloud keeps `_periods` although its folder already differs.
- Maps keep the CMIP6 `source_id` without the institution prefix. Products spanning several pages append
  `_page_01`, `_page_02`, …; a single page has no suffix, as in WF0.

### Migration to shorter names (2026-11-16)

Earlier WF2 renders used `_basin_avg` names. A rerender retires PNGs the previous caption manifest owned and
the new one does not, so a regenerated folder holds only current names. Retained analysis tables are
unchanged; `projection_rerender.py` rebuilds a stale availability table. PET, dew-point and wind figures
were discontinued at the same time.

| Previous name | Current name |
| --- | --- |
| `cmip6_ensemble_coverage_basin_avg.png` | `cmip6_ensemble_coverage.png` |
| `cmip6_<var>_annual_anomaly_ts_basin_avg.png` | `cmip6_<var>_annual_anomaly_basin.png` |
| `cmip6_<var>_annual_overview_basin_avg.png` | `cmip6_<var>_annual_basin.png` |
| `cmip6_temp_annual_seasonal_change_box_basin_avg.png` | `cmip6_temp_seasonal_change_basin.png` |
| `cmip6_precip_annual_seasonal_change_pct_box_basin_avg.png` | `cmip6_precip_seasonal_change_basin.png` |
| `cmip6_<var>_seasonal_<stat>_box_basin_avg.png` | `cmip6_<var>_seasonal_<stat>_basin.png` |
| `cmip6_<var>_monthly_clim_basin_avg.png` | `cmip6_<var>_monthly_cycle_basin.png` |
| `cmip6_temp_monthly_change_box_basin_avg.png` | `cmip6_temp_monthly_change_basin.png` |
| `cmip6_precip_monthly_change_pct_box_basin_avg.png` | `cmip6_precip_monthly_change_basin.png` |
| `cmip6_precip_temp_annual_member_ratio_box_basin_avg.png` | `cmip6_precip_temp_variability_ratio_basin.png` |
| `cmip6_precip_temp_annual_change_cloud_basin_avg.png` | `cmip6_precip_temp_change_cloud_basin.png` |
| `cmip6_precip_temp_annual_multi_period_change_cloud_basin_avg.png` | `cmip6_precip_temp_change_cloud_periods_basin.png` |
| `cmip6_precip_temp_annual_monthly_sign_agreement_basin_avg.png` | `cmip6_precip_temp_sign_agreement_basin.png` |
| `cmip6_<var>_annual_change_map_models_page01_basin.png` | `cmip6_<var>_annual_change_map_basin.png` |
| `cmip6_<var>_monthly_change_map_<inst>_<model>_<scen>_page01_basin.png` | `cmip6_<var>_monthly_change_map_<model>_<scen>_basin.png` |

## Adding or changing a profile

1. Identify the figure families and their filename producers, output declarations and consumers.
   Check existing names before proposing a new grammar. Document an existing convention as implemented;
   describe any desired renaming separately.
2. Add a profile with its scope, field order, token meanings, spatial and run identifiers, formats,
   presentation variants and representative examples. Link to the owning builder or producer and
   relevant checks. Include only qualifiers needed to distinguish products, such as a scenario,
   model, ensemble or analysis window, and define their placement and identity source.
3. Reuse shared tokens and builders when their meanings and behavior fit. Keep workflow-specific
   vocabulary with its producer; add shared code only when multiple consumers need the same behavior.
4. Check that output declarations and renderers produce matching names and that names remain unique
   across the supported combinations. Update affected inventories, captions, reports, tests and links
   together. A documentation move alone must not change the generated names.
5. For an actual filename change, document the old-to-new mapping and how existing outputs will be
   read or regenerated. Follow the project's
   [naming and migration rules](../../../dev/reference/dev-naming-conventions.md); do not rename retained
   results in place as part of an editorial revision.
