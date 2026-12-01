# t051 — germany-ruhr figure review (WF0, WF1, WF2 sample)

Reviewer role: cst-analyst (read-only). Case `<case>/`, run `outputs/logs/2026-11-30_11-25-55Z__all-workflows/` (WF0 0.02a–0.05c 12:24–12:40, WF1 1.11a–1.15 12:40–13:00). Toolbox code read at `chore/t051` (= main `f35221e1`). No code, config or output was changed.

Verdict scale: **OK** · **minor fix** (presentation or labelling) · **needs correction** (the figure misleads or shows corrupt/degenerate content). Each verdict covers the PNG together with its title and caption.

## Climate folders under `outputs/data/climate/`

| Folder | Content | Status in this review |
|---|---|---|
| `historical/era5_20060101_20221231/plots/` (incl. `indices/`, `subbasins/`) | ERA5 diagnostics for the case window 2006–2022, current run (12:33) | **Reviewed**: rows 12–42 |
| `historical/source_comparison/plots/locations/` | Station and model-location comparisons, ERA5 vs synthetic gauges, current run (12:30) | **Sampled**: rows 43–45 |
| `historical/source_comparison/plots/basin_average/` | 14 ERA5 vs E-OBS basin comparisons from 2026-11-29 | **Stale** (E-OBS is no longer configured), not reviewed |
| `historical/eobs_20060101_20221231/plots/` | 17 E-OBS diagnostics from 2026-11-29 | **Stale** (E-OBS is no longer configured), not reviewed |
| `historical/era5_19950101_20141231/` | Stale 2026-11-29 ERA5 1995–2014 extract with no figures; nothing references it | **Deleted** 2026-11-30 at the owner's request |
| `historical/eobs_19950101_20141231/` | Empty | **Deleted** 2026-11-30 at the owner's request |
| `projections/cmip6/plots/{full_period,period_2041_2060,period_2081_2100}/` | WF2 CMIP6 figures from the 15:01 relaunch (16:56–17:01) | **Sampled**: rows 71–81 |

Every climate row in the table below gives its path relative to `outputs/`, and every per-figure section is headed by the full absolute path. No reviewed climate figure comes from an E-OBS folder or from the 1995–2014 folders.

## Summary table

| # | Figure (relative to `outputs/`) | Verdict | One-line issue |
|---|---|---|---|
| 1 | data/spatial/plots/subbasins.png | minor fix | Subbasin IDs (101/102) appear nowhere, so the subbasin figures cannot be matched to the map |
| 2 | data/spatial/plots/elevation_basin.png | minor fix | X1: key stops at 600 m; 2 % of cells reach 600–750 m and show no extension |
| 3 | data/spatial/plots/land_cover_basin.png | OK | — |
| 4 | data/spatial/plots/lai_clim_basin.png | minor fix | Key title splits the unit "(m² / m⁻²)" across two lines |
| 5 | data/spatial/plots/soil_clay_basin.png | minor fix | X1 (max 25 %, key 22 %); X2: shared ramp, independent classes; X7 |
| 6 | data/spatial/plots/soil_silt_basin.png | minor fix | X1 (max 62 %, key 55 %); X2; X7 |
| 7 | data/spatial/plots/soil_sand_basin.png | minor fix | X1 (max 53 %, key 45 %); X2; X7 |
| 8 | data/spatial/plots/soil_organic_carbon_basin.png | minor fix | X7: 15–30 % OC is the 0 cm SoilGrids layer, but the caption calls it "topsoil" |
| 9 | data/spatial/plots/soil_ph_basin.png | minor fix | X1 (max 6.87, key 6.5); X7 |
| 10 | data/spatial/plots/soil_bulk_density_basin.png | OK | X7 caption wording only |
| 11 | data/spatial/plots/soil_depth_to_bedrock_basin.png | minor fix | X1 (max 27.6 m, key 20 m) |
| 12 | data/climate/historical/era5_20060101_20221231/plots/era5_precip_monthly_cycle_basin.png | OK | X3 title period only |
| 13 | data/climate/historical/era5_20060101_20221231/plots/era5_temp_monthly_cycle_basin.png | OK | X3 |
| 14 | data/climate/historical/era5_20060101_20221231/plots/era5_precip_timing_basin.png | OK | X3 |
| 15 | data/climate/historical/era5_20060101_20221231/plots/era5_precip_monthly_anomaly_basin.png | minor fix | Off-scale cells use a darkest teal that the colourbar lacks (no extensions) |
| 16 | data/climate/historical/era5_20060101_20221231/plots/era5_precip_spi_basin.png | OK | Caption says reference 2006–2022, but the fit uses 2007–2022 (D1) |
| 17 | data/climate/historical/era5_20060101_20221231/plots/era5_precip_spi_events_basin.png | minor fix | Panel b has no y title on a different scale; "Severity" and "deficit" both used for one quantity |
| 18 | data/climate/historical/era5_20060101_20221231/plots/era5_precip_intensity_annual_basin.png | minor fix | X4: slope labels cover data |
| 19 | data/climate/historical/era5_20060101_20221231/plots/era5_precip_wet_days_annual_basin.png | minor fix | X4 |
| 20 | data/climate/historical/era5_20060101_20221231/plots/era5_precip_dry_spell_exceedance_basin.png | minor fix | Integer spell lengths get 2.5-day ticks |
| 21 | data/climate/historical/era5_20060101_20221231/plots/era5_precip_anomaly_acf_basin.png | minor fix | X9: legend for the band on a single-series chart; swatch colour ≠ band colour |
| 22 | data/climate/historical/era5_20060101_20221231/plots/era5_precip_trend_intervals_basin.png | OK | — |
| 23 | data/climate/historical/era5_20060101_20221231/plots/era5_precip_annual_trend_basin.png | minor fix | X4: slope label box hides the 2019 point |
| 24 | data/climate/historical/era5_20060101_20221231/plots/era5_precip_temp_seasonal_anomaly_basin.png | OK | — |
| 25 | data/climate/historical/era5_20060101_20221231/plots/era5_precip_trend_sensitivity_basin.png | needs correction | Degenerate: only 2 eligible start years; caption lacks dataset/period |
| 26 | data/climate/historical/era5_20060101_20221231/plots/era5_precip_annual_mean_map_basin.png | OK | — |
| 27 | data/climate/historical/era5_20060101_20221231/plots/era5_temp_annual_mean_map_basin.png | OK | — |
| 28 | data/climate/historical/era5_20060101_20221231/plots/era5_pet_annual_mean_map_basin.png | needs correction | X8: one 600–700 class, so the whole map is a single brown |
| 29–34 | data/climate/historical/era5_20060101_20221231/plots/subbasins/* (6) | OK | sub101 ≈ sub102 (shared 0.25° cells); 3 of 6 opened |
| 35 | data/climate/historical/era5_20060101_20221231/plots/indices/era5_spells_annual_basin.png | minor fix | X5; median wet-spell panel is near-degenerate (2/2.5/3) |
| 36 | data/climate/historical/era5_20060101_20221231/plots/indices/era5_heavy_rainfall_annual_basin.png | minor fix | X5 |
| 37 | data/climate/historical/era5_20060101_20221231/plots/indices/era5_rainfall_characteristics_annual_basin.png | minor fix | X5; includes 2006, which the diagnostics drop (D1) |
| 38 | data/climate/historical/era5_20060101_20221231/plots/indices/era5_temperature_extremes_annual_basin.png | needs correction | D2: 2022 TNx 34.6 °C > TXx 18.5 °C; TN90p 82 % |
| 39 | data/climate/historical/era5_20060101_20221231/plots/indices/era5_heatwaves_annual_basin.png | needs correction | D2: 2022 heatwave indices collapse |
| 40 | data/climate/historical/era5_20060101_20221231/plots/indices/era5_temperature_extremes_seasonal_basin.png | needs correction | D2 in every season |
| 41 | data/climate/historical/era5_20060101_20221231/plots/indices/era5_heavy_rainfall_seasonal_basin.png | minor fix | X5; count axes with 2.5 ticks |
| 42 | data/climate/historical/era5_20060101_20221231/plots/indices/era5_precip_wet_spell_exceedance_basin.png | minor fix | x title "days" (the dry-spell figure says "Dry-spell length (days)"); title has no period |
| 43 | data/climate/historical/source_comparison/plots/locations/…/precip_monthly_agreement_essen_synthetic.png | minor fix | The r/n annotation box hides 2 points |
| 44 | data/climate/historical/source_comparison/plots/locations/…/precip_annual_essen_synthetic.png | OK (D1) | ERA5 has 2006 and lacks 2022; diagnostics have the opposite (D1) |
| 45 | data/climate/historical/source_comparison/plots/locations/location_1020/temp_monthly_cycle_villigst.png | minor fix | X9: one series, yet coloured blue with a legend |
| 46 | models/…/forcing/plots/forcing_precip_map.png | OK | — |
| 47 | models/…/forcing/plots/forcing_temp_map.png | OK | — |
| 48 | models/…/forcing/plots/forcing_pet_map.png | needs correction | X8 (shared reference scale) |
| 49 | models/…/forcing/plots/forcing_precip_annual.png | minor fix | X4 |
| 50 | models/…/forcing/plots/forcing_pet_annual.png | minor fix | X4 (the label is crossed by the 2018–2021 line) |
| 51 | models/…/forcing/plots/forcing_temp_monthly.png | OK | — |
| 52 | models/…/plots/budyko_observed_runoff_coefficient_stations.png | minor fix | Title says "the selected historical forcing", not ERA5 (X6); observations are synthetic (data note) |
| 53 | models/…/plots/wflow_gwr_monthly_clim_band_basin_avg.png | OK | X6 |
| 54 | models/…/plots/wflow_aet_annual_ts_basin_avg.png | minor fix | X4; X6; annual 2008–2022 vs monthly 2007–2022 (D1) |
| 55 | models/…/plots/wflow_pet_monthly_clim_band_basin_avg.png | OK | X6 |
| 56 | models/…/plots/locations/hydrograph_1010.png | minor fix | X10: synthetic observations labelled "Observed"; FDC lowest decade unlabelled |
| 57 | models/…/plots/locations/hydrograph_1020.png | minor fix | X10; FDC axis runs to 10⁻⁵ m³ s⁻¹ because simulated flows fall near zero (model) |
| 58 | models/…/plots/locations/performance_1010.png | OK | Scores against synthetic data (data note) |
| 59 | models/…/plots/locations/signatures_peaks_1010.png | minor fix | Panel c legend covers the 2021 peak; R² label sits on the 1:1 line; legend capitalisation differs (a vs c) |
| 60 | models/…/plots/locations/signatures_lows_1020.png | minor fix | R² label sits on the 1:1 line; X10 |
| 61 | models/…/forcing/plots/forcing_precip_monthly.png | OK | — |
| 62 | models/…/forcing/plots/forcing_temp_annual.png | minor fix | X4 (the label is crossed by the 2019–2020 segment) |
| 63 | models/…/forcing/plots/forcing_pet_monthly.png | OK | — |
| 64 | models/…/plots/wflow_gwr_annual_ts_basin_avg.png | minor fix | X4; X6 |
| 65 | models/…/plots/wflow_pet_annual_ts_basin_avg.png | minor fix | X4 (the label is crossed by the 2018–2019 line); X6 |
| 66 | models/…/plots/wflow_aet_monthly_clim_band_basin_avg.png | OK | X6 |
| 67 | models/…/plots/locations/performance_1020.png | OK | Scores against synthetic data |
| 68 | models/…/plots/locations/signatures_lows_1010.png | minor fix | Panel c legend covers the 2021 peak; R² label on the 1:1 line; X10 |
| 69 | models/…/plots/locations/signatures_peaks_1020.png | minor fix | Same as row 59 |
| 70 | models/…/plots/subbasins/wflow_* (12; 2 opened) | minor fix | Annual series: X4; X6 |
| 71 | data/climate/projections/cmip6/plots/full_period/cmip6_ensemble_coverage.png | minor fix | The "Family" column is inconsistent: MPI-ESM1-2-LR = "ECMWF" but EC-Earth3 = "–" |
| 72 | data/climate/projections/cmip6/plots/full_period/cmip6_temp_annual_basin.png | OK | — |
| 73 | data/climate/projections/cmip6/plots/full_period/cmip6_precip_annual_anomaly_basin.png | minor fix | Four overlaid SSP bands are unreadable; the temperature sibling uses per-SSP panels |
| 74 | data/climate/projections/cmip6/plots/full_period/cmip6_precip_temp_change_cloud_periods_basin.png | minor fix | Both period ends use the same marker, so the direction of travel is unreadable |
| 75 | data/climate/projections/cmip6/plots/period_2081_2100/cmip6_precip_temp_change_cloud_basin.png | OK | — |
| 76 | data/climate/projections/cmip6/plots/period_2081_2100/cmip6_precip_temp_sign_agreement_basin.png | OK | Legend ordering is cosmetic |
| 77 | data/climate/projections/cmip6/plots/period_2081_2100/cmip6_precip_monthly_change_basin.png | OK | — |
| 78 | data/climate/projections/cmip6/plots/period_2081_2100/cmip6_temp_annual_change_map_basin_page_01.png | minor fix | Column headers use raw ids ("ssp126") where every other figure uses "SSP1-2.6" |
| 79 | data/climate/projections/cmip6/plots/period_2081_2100/cmip6_precip_monthly_change_map_canesm5_ssp585_basin.png | OK | The palette is an approved exception |
| 80 | data/climate/projections/cmip6/plots/period_2081_2100/cmip6_precip_seasonal_total_basin.png | OK | — |
| 81 | data/climate/projections/cmip6/plots/period_2041_2060/cmip6_temp_monthly_cycle_basin.png | OK | — |

Counts (76 rows, 79 opened PNGs): **OK 29 · minor fix 41 · needs correction 6**. The six needing correction are trend_sensitivity, the two PET maps, and the three temperature-index sheets. Row "29–34" covers the six ERA5 subbasin files, of which 3 were opened; row 70 covers twelve WF1 subbasin files, of which 2 were opened. WF2 coverage: 11 of 240 files, across 11 of about 25 figure types.

Not opened. All are current output and share a renderer with an opened sibling, so I expect the same findings:
- ERA5 index sheets in `data/climate/historical/era5_20060101_20221231/plots/indices/`: `era5_spells_seasonal_basin.png`, `era5_rainfall_characteristics_seasonal_basin.png`, `era5_heatwaves_seasonal_basin.png` (D2 certainly applies).
- ERA5 subbasin figures in `data/climate/historical/era5_20060101_20221231/plots/subbasins/`: `era5_temp_monthly_cycle_sub101.png`, `era5_temp_monthly_cycle_sub102.png`, `era5_precip_annual_trend_sub102.png`.
- 10 of the 12 WF1 `plots/subbasins/wflow_*` files.
- 35 of the 38 current `data/climate/historical/source_comparison/plots/locations/**` PNGs.
- 229 of the 240 WF2 PNGs in `data/climate/projections/cmip6/plots/`. These are mostly per-model monthly change maps and annual change-map pages.

## Cross-cutting issues (one fix each)

- **X1 — thematic map keys are clipped at P98 with no extension.** `RasterStyle.clip_quantiles=(0.0, 0.98)` (`blueearth_cst/shared/raster_style.py:33`) is combined with `extend="neither"` (`blueearth_cst/shared/plot_spatial_maps.py:821`). Elevation also uses `BoundaryNorm(..., clip=True)` (`plot_spatial_maps.py:979`). Cells above the top tick are therefore folded silently into the top class: elevation 2.0 % of cells (600–750 m), depth to bedrock 1.8 % (20–27.6 m), clay 1.7 % (22–25 %), and similar for sand and silt. **Fix:** set `extend="max"` (pH: `"both"`) and give the scale a distinct `over_color`, so that `key_extend` draws the pointed extension that cst-style's spatial-map extension rule requires. Alternatively, use `clip_quantiles=(0, 1)` for thematic styles.
- **X2 — texture fractions share a ramp but not a scale.** The code comment at `plot_spatial_maps.py:366–372` justifies one OrRd ramp so that readers "compare the three maps directly". Yet each fraction has its own classes (clay 8–22, silt 35–55, sand 15–45), so the same red means 21 % clay or 53 % silt. **Fix:** give the three fractions one shared class set (e.g. 0–60 %), or use a separate ramp per fraction.
- **X3 — period labelling is inconsistent.** WF0 basin titles use the requested period, "2006–2022" (`blueearth_cst/climate_analysis/diagnostic_render.py:591`, `title(..., period, ...)`), while captions and data cover 2007–2022 (the subbasin titles already say 2007–2022). Index-sheet titles ("ERA5 annual climate indices — Heavy rainfall") omit the period that cst-style's WF0 title pattern requires (`climate_index_figures.py:261/278`). The trend-sensitivity caption has no dataset or period (`diagnostic_render.py:598`). **Fix:** pass `view.years` to `title()`; add `({start}–{end})` to index titles; append source and period to the sensitivity caption.
- **X4 — slope labels sit on the data.** `draw_annual_trends` (`blueearth_cst/plotting/prepared_charts.py:228–240`) anchors each label at the trend's end value near the last year, with an opaque box. That box covers points and lines (ERA5 annual 2019, intensity a/c, wet days, forcing precipitation/PET, WF1 AET). cst-style: "Keep slope labels off their lines". **Fix:** choose the label position by a free-space search against the plotted series (as map labels already do), or move it into the less crowded corner.
- **X5 — index-sheet year ticks.** `climate_index_figures.py:101–116` overrides `fundamentals.year_ticks` with a 5-year step and drops the annual minor ticks. For a 17-year span the canonical rule wants labels every 2nd year, with a tick for every year. **Fix:** delete the override and keep `year_ticks(ax, display_years)`.
- **X6 — WF1 hydrology summaries do not name the forcing.** Titles read "Simulated … — Basin average; 2008–2022" and captions "Wflow simulation". cst-style (WF1 hydrological output summaries) requires the forcing recipe ("forced by ERA5"). The Budyko title says "the selected historical forcing". **Root cause (one line):** `blueearth_cst/model/plot_results.py:261–263` derives `forcing_label` from the recipe folder name and returns `None` for `default`. Every WF1 builder then falls back: `plot_budyko.py:45` and `func_plot_signature.py:450/470`. **Fix:** resolve the label from the recipe's forcing source in the config (here ERA5) instead of the folder name.
- **X7 — soil captions say "topsoil".** The registered layer is SoilGrids 2017 `sl1`, the 0 cm prediction depth. That explains organic carbon at 15–30 % (sl2 median 6.9 %, sl4 2.5 %). **Fix:** caption "at the surface (SoilGrids sl1, 0 cm)" in `FIGURE_TITLES`/caption lead (`plot_spatial_maps.py:241–251`).
- **X8 — historical PET map scale has one class.** `scale_record` (`blueearth_cst/shared/map_reference.py:370`) hard-codes `step = 100` for every mm/year variable. ERA5 PET spans 645.6–677.4 mm/year, which gives the single class [600, 700] and paints both PET maps one uniform dark brown. **Fix:** a span-adaptive ladder for mm/year (5/10/20/50/100, targeting ≥ 4 classes), as temperature already has. This affects WF0 `era5_pet_annual_mean_map_basin.png` and WF1 `forcing_pet_map.png`. Precipitation (700–1300) is unaffected.
- **X9 — identity encodings on single series.** The ACF band has a legend (`diagnostic_figures.py:817`). The model-location temperature cycle (one source, ERA5) is drawn blue with a legend. cst-style's canonical rule says a single category is black, with no key, and bands are explained in the caption. **Fix:** drop these legends and use black when only one series is drawn.
- **X10 — synthetic discharge is labelled "Observed".** The rain-gauge comparisons carry "(synthetic)" in station names, but the WF1 hydrograph, signature, performance and Budyko figures call the synthetic series "Observed"/"observations" with no caveat. **Fix (data/config, not plotting):** carry a source label from the observation metadata into legends and captions, e.g. "Observed (synthetic placeholder)".

## Data-quality observations (not plotting defects)

- **D1 — ERA5 daily time-label convention is applied inconsistently.** The catalog notes ERA5 is "resampled to daily frequency using right label for time", so the value stamped 2006-01-02 is the 2006-01-01 day. `extract_historical.nc` starts 2006-01-02, and WF0 diagnostics take the stamp literally. 2006 therefore counts as a partial year (`annual.csv`: "partial year or completeness failure", missing_days 0) and is dropped from every WF0 monthly/annual diagnostic and SPI fit. WF1 then loses 2006 as warm-up and 2007 as one day short: annual products cover 2008–2022 and monthly ones 2007–2022. The station comparison (`source_comparison/tables/locations/annual.csv`) instead shifts the stamp: ERA5 2006 has 365 paired days and 2022 is "incomplete_reporting_year" with 364. The index sheets keep 2006. Result: three different effective periods across figures of the same run. **Owner decision needed:** pick one convention at extraction (shift right-labelled daily values to interval start once) and let every consumer inherit it. This is upstream of all figures; I did not trace the extraction code.
- **D2 — ERA5 `temp_min`/`temp_max` are swapped for the whole of 2022.** In `extract_historical.nc` (basin cell mean), 2022 has tmin mean 14.75 °C and max 35.5 °C, against tmax mean 6.81 °C, max 18.8 °C and min −9.2 °C. 2020 for comparison: tmin 6.87, tmax 14.51. Daily mean `temp` is plausible (10.9 °C), and de Bruin PET does not use tmin/tmax. Most likely the source file `meteo/era5_daily/nc_merged/era5_2022_daily.nc` on the P-drive catalog has the two variables swapped or mislabelled. **This does affect the running WF3.** The default generator config sets `vars: [precip, temp, temp_min, temp_max]` (`config/defaults/weathergenr_config.yml:26`), and the case does not override it. The resampling generator therefore carries swapped 2022 days into the realizations' `temp_min`/`temp_max`. The WF3 generator evaluation also scores `tx90p`/`tn90p` from those variables (`blueearth_cst/indicators/climate/evaluate.py:50–153`), as do the WF4 absolute climate indicators TXx/TNx (`indicators/climate/absolute.py:98`).

It does **not** reach the Wflow responses. The WF4 forcing holds only `precip`, `pet` and `temp`, which I checked in `experiments/stress_test_02/_engine/forcing/inmaps_run_02.nc`, and `compute_pet: false`.

Owner decision: hold, or accept, WF3/WF4 tmin/tmax-derived indicators until the source is fixed. Either fix the source, or add a tmin ≤ tmax admission check in extraction.
- **Synthetic observations.** Discharge (KGE −0.30, NSE −3.27 at the outlet) and rain-gauge agreement (Essen monthly r = −0.03) are against synthetic placeholders. They say nothing about ERA5 or model quality. The figures present them correctly apart from X10.
- **Model behaviour (uncalibrated Wflow; plausibility only).**
  - Simulated outlet mean ≈ 65 m³/s: the wet/dry-year thresholds of the annual means are 59.9/69.7, against the expected ≈ 70–80, about 10 % low, consistent with Pbias −9.5 %.
  - Villigst ≈ 28 m³/s (P25/P75 25.6/30.9).
  - The response is flashy: daily peaks reach 1600 m³/s at the outlet (July 2021), and baseflow is low. Simulated 7-day minima at Villigst approach 0–2.5 m³/s, and the FDC tail reaches 10⁻⁵ m³/s. The upper Ruhr is regulated by the Möhne, Sorpe and Henne reservoirs upstream of Villigst. Check whether rule 1.07 actually added them; near-zero low flows suggest no augmentation.
  - Mean recharge ≈ 60 mm/yr, with negative recharge in April–July.
  - AET ≈ 600 mm/yr, PET ≈ 650 mm/yr, forcing P ≈ 1100 mm/yr: the water balance closes roughly.
- **Climate plausibility.**
  - ERA5 basin P ≈ 1062 mm/yr (820–1330); T ≈ 9.6 °C; PET (de Bruin) 646–677 mm/yr; 2018 drought visible in SPI and wet days.
  - Wflow forcing P ≈ 1100 mm/yr (about 4 % above the ERA5 20-cell basin mean, from model-grid support).
  - The forcing temperature map shows lapse-rate detail (356 cells below 8 °C, extension drawn correctly).
- **Spatial inputs.**
  - SoilGrids BDTICM 7–28 m is a known overestimate for thin Sauerland soils; the model uses `soilthickness` (191–200 cm), not this layer.
  - MODIS LAI has no-data gray over urban cells.
  - LAI annual mean 0.6–3.5 (median 2.2) uses only the lower half of the fixed 0–6 scale, which is a documented code choice (`LEAF_AREA_INDEX_STYLE`).

## Per-figure sections

### WF0 spatial maps (rule 0.02a for elevation and subbasins, 12:30; rule 1.11a thematic maps, 12:40)

Producer `blueearth_cst/shared/plot_spatial_maps.py`: `plot_elevation_basin` L945, `plot_spatial_maps` L1019, `_key_for` L782–822. Classes come from `blueearth_cst/shared/map_classes.py` `_class_levels` L698. Data check on `data/spatial/spatial_maps.nc`, basin cells, n = 8263.

<case>/outputs/data/spatial/plots/subbasins.png

**Verdict: minor fix.**
- Correct two-unit delineation: the upstream Villigst unit is yellow and the intermediate unit, which includes the Lenne, is teal. The routing network, outlet and villigst labels are clean.
- No subbasin identifiers appear (the overview has no key by design, `show_key=not overview`, L1142). Readers cannot tie `*_sub101/102` figures to the map.
- **Fix:** label each unit with its ID at an interior representative point, or list "101 = intermediate, 102 = Villigst" in the caption.

<case>/outputs/data/spatial/plots/elevation_basin.png

**Verdict: minor fix.**
- Plausible relief (33–750 m, Sauerland in the south-east); locator, scale and labels are fine.
- X1: the key ends at 600 with no extension, while 2 % of cells lie at 600–750 m.
- **Fix:** see X1 (`plot_spatial_maps.py:979`/`821`).

<case>/outputs/data/spatial/plots/land_cover_basin.png

**Verdict: OK.** GlobCover legend and classes; artificial surfaces along the Ruhr valley are plausible. Rainfed and mosaic cropland yellows are close, but those are the source product's colours.

<case>/outputs/data/spatial/plots/lai_clim_basin.png

**Verdict: minor fix.**
- The key title wraps the unit across lines, "(m²" / "m⁻²)".
- The values (annual mean 0.6–3.5) use the lower half of the fixed 0–6 classes; that is a documented choice. No-data over urban cells is a source property.
- **Fix:** use a non-breaking space in `LEAF_AREA_INDEX_STYLE.label` (`plot_spatial_maps.py:356`), or wrap before "(".

<case>/outputs/data/spatial/plots/soil_clay_basin.png

**Verdict: minor fix.** X1 (max 25 %, key top 22); X2; X7. Values are plausible (9–25 %).

<case>/outputs/data/spatial/plots/soil_silt_basin.png

**Verdict: minor fix.** X1 (max 62 %, key top 55); X2; X7.

<case>/outputs/data/spatial/plots/soil_sand_basin.png

**Verdict: minor fix.** X1 (max 53 %, key top 45); X2; X7.

<case>/outputs/data/spatial/plots/soil_organic_carbon_basin.png

**Verdict: minor fix.**
- The unit is correct: the catalog's `unit_mult` 0.1 converts g/kg to %, which I verified against `deltares_data_pdrive.yml`.
- The 15–30 % (median 18.9 %) is the SoilGrids sl1 = 0 cm prediction, so "topsoil" in the caption overstates the layer (X7).

<case>/outputs/data/spatial/plots/soil_ph_basin.png

**Verdict: minor fix.** A one-sided acid basin (3.96–6.87) correctly keeps YlGnBu. X1 (key top 6.5); X7.

<case>/outputs/data/spatial/plots/soil_bulk_density_basin.png

**Verdict: OK.** 0.70–1.41 g cm⁻³ is plausible for 0 cm under forest. X7 caption wording only.

<case>/outputs/data/spatial/plots/soil_depth_to_bedrock_basin.png

**Verdict: minor fix.** X1 (max 27.6 m, key top 20). The cm→m scale is correct. Data note: BDTICM overestimates depth in this terrain.

### WF0 ERA5 diagnostics — `data/climate/historical/era5_20060101_20221231/plots/` (rule 0.04b plot_climate_diagnostics, 12:33)

Artists are in `blueearth_cst/climate_analysis/diagnostic_figures.py`; captions and titles in `diagnostic_captions.py` (`TITLES` L77, `title()` L99); export in `diagnostic_render.py:591–620`. Index sheets come from `climate_index_figures.py`; maps use `shared/map_reference.py`.

<case>/outputs/data/climate/historical/era5_20060101_20221231/plots/era5_precip_monthly_cycle_basin.png

**Verdict: OK.** Monthly means sum to ≈ 1062 mm/yr, with a July/December–January maximum and an April minimum. The 10–90 % band is captioned and the unit is mm month⁻¹. The title period is wrong (X3).

<case>/outputs/data/climate/historical/era5_20060101_20221231/plots/era5_temp_monthly_cycle_basin.png

**Verdict: OK.** Annual mean ≈ 9.6 °C, January 1.8 °C, July 17.9 °C. X3.

<case>/outputs/data/climate/historical/era5_20060101_20221231/plots/era5_precip_timing_basin.png

**Verdict: OK.** The 25/50/75 % days (92/191/271) agree with the cumulative monthly cycle (25.3 % by end of March, 47 % by end of June, 74.5 % by end of September). Layout is per cst-style. X3.

<case>/outputs/data/climate/historical/era5_20060101_20221231/plots/era5_precip_monthly_anomaly_basin.png

**Verdict: minor fix.**
- The classed ±75 mm scale and orientation follow cst-style.
- Cells beyond the limits take `base(1.0)`, a darkest teal (#003c30 range: 2010-08, 2011-12, 2014-07, 2020-02, 2021-07, 2022-02). The colourbar has no extension, so those cells match no key colour. cst-style: "Heatmap colourbars use rectangular extensions".
- **Fix:** `BoundaryNorm(boundaries, cmap.N, extend="both")` at `diagnostic_figures.py:403`, and pass `extend`/`extendrect=True` to `colourbar(...)` at L445.

<case>/outputs/data/climate/historical/era5_20060101_20221231/plots/era5_precip_spi_basin.png

**Verdict: OK.** The boundaries, colours and 80 % bar follow cst-style. The 2018 drought is clear. The caption's "Reference period: 2006–2022" overstates the fit sample: 2006 is unavailable (D1), and January has n = 16.

<case>/outputs/data/climate/historical/era5_20060101_20221231/plots/era5_precip_spi_events_basin.png

**Verdict: minor fix.**
- Panel b (SPI-12, 0–27) has no y title, while a (0–13) does; the panels do not share a scale.
- The axis says "Severity (dimensionless)" while the caption says "accumulated SPI deficit".
- **Fix:** label b's y-axis and use one term in both.

<case>/outputs/data/climate/historical/era5_20060101_20221231/plots/era5_precip_intensity_annual_basin.png

**Verdict: minor fix.** Values are plausible: Rx1day 19–59 mm, with July 2021 the maximum. X4: the labels in a and c overlap the series (c covers the 2019 point).

<case>/outputs/data/climate/historical/era5_20060101_20221231/plots/era5_precip_wet_days_annual_basin.png

**Verdict: minor fix.** 146–207 wet days (≥ 1 mm), plausible for an areal reanalysis. X4: the label overlaps the 2019–2021 line.

<case>/outputs/data/climate/historical/era5_20060101_20221231/plots/era5_precip_dry_spell_exceedance_basin.png

**Verdict: minor fix.**
- The square area, log axis and 0.002 cutoff follow cst-style; the maximum spell is 22 days.
- The x ticks (2.5, 7.5, …) are fractional for integer durations.
- **Fix:** set an integer `MaxNLocator(integer=True)` on the x-axis in the spell artist.

<case>/outputs/data/climate/historical/era5_20060101_20221231/plots/era5_precip_anomaly_acf_basin.png

**Verdict: minor fix.** X9: the in-plot legend for the 95 % band contradicts the canonical rule, and its swatch is lighter than the drawn band. **Fix:** drop the legend at `diagnostic_figures.py:817`; the caption already explains the band.

<case>/outputs/data/climate/historical/era5_20060101_20221231/plots/era5_precip_trend_intervals_basin.png

**Verdict: OK.** The approved outside legend and symmetric limits are used; all intervals span zero.

<case>/outputs/data/climate/historical/era5_20060101_20221231/plots/era5_precip_annual_trend_basin.png

**Verdict: minor fix.** 820–1330 mm/yr. X4: the "−74 mm decade⁻¹" box hides the 2019 point.

<case>/outputs/data/climate/historical/era5_20060101_20221231/plots/era5_precip_temp_seasonal_anomaly_basin.png

**Verdict: OK.** Square panels and a shared y title, per cst-style; the JJA warm–dry structure is plausible. The wide central gutter is cosmetic.

<case>/outputs/data/climate/historical/era5_20060101_20221231/plots/era5_precip_trend_sensitivity_basin.png

**Verdict: needs correction.**
- Only two eligible start years (2007, 2008) remain after D1 and the minimum-record rule, so the "sensitivity" figure has almost no content. Its caption also lacks dataset and period (X3).
- **Fix:** omit it at parse time below a minimum number of eligible start years (cst-style "No empty figures"; suggest ≥ 5), and add source and period to the caption (`diagnostic_render.py:598`).

<case>/outputs/data/climate/historical/era5_20060101_20221231/plots/era5_precip_annual_mean_map_basin.png

**Verdict: OK.** Native 0.25° cells, 700–1300 mm/yr in 100 mm classes, wettest in the south-western Sauerland.

<case>/outputs/data/climate/historical/era5_20060101_20221231/plots/era5_temp_annual_mean_map_basin.png

**Verdict: OK.** 8–11.5 °C in 0.5 °C classes.

<case>/outputs/data/climate/historical/era5_20060101_20221231/plots/era5_pet_annual_mean_map_basin.png

**Verdict: needs correction.** X8: the reference extrema are 645.6–677.4 mm/yr, but the scale is one class [600, 700], so the whole frame is one dark-brown colour with a two-tick key. **Fix:** `map_reference.py:370`.

<case>/outputs/data/climate/historical/era5_20060101_20221231/plots/subbasins/era5_precip_monthly_cycle_sub101.png

<case>/outputs/data/climate/historical/era5_20060101_20221231/plots/subbasins/era5_precip_monthly_cycle_sub102.png

<case>/outputs/data/climate/historical/era5_20060101_20221231/plots/subbasins/era5_precip_annual_trend_sub101.png

**Verdict: OK (all three).** Subbasins 101 and 102 are nearly identical because they share ERA5 cells, so for ERA5 the subbasin split adds little. Titles correctly say 2007–2022. The three unopened siblings are listed under "Not opened".

<case>/outputs/data/climate/historical/era5_20060101_20221231/plots/indices/era5_spells_annual_basin.png

**Verdict: minor fix.**
- X5.
- The median wet-spell panel takes only the values 2/2.5/3, with decimal ticks; consider integer ticks or dropping the panel.
- The 2006 value is included (D1).

<case>/outputs/data/climate/historical/era5_20060101_20221231/plots/indices/era5_heavy_rainfall_annual_basin.png

**Verdict: minor fix.** X5. R95p values are plausible.

<case>/outputs/data/climate/historical/era5_20060101_20221231/plots/indices/era5_rainfall_characteristics_annual_basin.png

**Verdict: minor fix.** X5. PRCPTOT 2006 ≈ 1000 mm is computed from 364 stamped days (D1), while the diagnostics drop 2006.

<case>/outputs/data/climate/historical/era5_20060101_20221231/plots/indices/era5_temperature_extremes_annual_basin.png

**Verdict: needs correction (data, D2).** In 2022, TXx falls to 18.5 °C while TNx rises to 34.6 °C, TX90p drops to 0.3 % and TN90p jumps to 82 %. The plot faithfully shows corrupt input. Fix the input; the plot itself is fine apart from X5.

<case>/outputs/data/climate/historical/era5_20060101_20221231/plots/indices/era5_heatwaves_annual_basin.png

**Verdict: needs correction (data, D2).** The 2022 heatwave days and count collapse in a known hot summer. The heatwave count also lacks 2006, which the other panels show.

<case>/outputs/data/climate/historical/era5_20060101_20221231/plots/indices/era5_temperature_extremes_seasonal_basin.png

**Verdict: needs correction (data, D2).** 2022 is inverted in every season. The seasonal legend and colours are fine.

<case>/outputs/data/climate/historical/era5_20060101_20221231/plots/indices/era5_heavy_rainfall_seasonal_basin.png

**Verdict: minor fix.** X5; the count axes (R10mm) have 2.5 ticks.

<case>/outputs/data/climate/historical/era5_20060101_20221231/plots/indices/era5_precip_wet_spell_exceedance_basin.png

**Verdict: minor fix.** The x title is "days", while its dry-spell companion says "Dry-spell length (days)"; the title has no period (X3). The linear probability scale is the approved form.

### WF0 station and location comparisons — `data/climate/historical/source_comparison/plots/locations/` (rule 0.05c plot_location_comparisons, 12:30; current)

<case>/outputs/data/climate/historical/source_comparison/plots/locations/station_id_ec7683c9fb3334c9d3ad38d55ee66ac32f61cb9c0fd7f4ca902e625be2df9b01/precip_monthly_agreement_essen_synthetic.png

**Verdict: minor fix.**
- The "r = −0.03, n = 203 months" box hides two points (top left).
- n = 203 includes 2006 months, which the WF0 diagnostics exclude (D1).
- **Fix:** move the annotation to the emptier corner, or drop its background.

<case>/outputs/data/climate/historical/source_comparison/plots/locations/station_id_ec7683c9fb3334c9d3ad38d55ee66ac32f61cb9c0fd7f4ca902e625be2df9b01/precip_annual_essen_synthetic.png

**Verdict: OK (presentation).**
- Gray observations and blue ERA5 follow the standard template; the station name carries "(synthetic)".
- ERA5 shows 2006 and lacks 2022, the opposite of the diagnostics (D1, confirmed in `tables/locations/annual.csv`).

<case>/outputs/data/climate/historical/source_comparison/plots/locations/location_1020/temp_monthly_cycle_villigst.png

**Verdict: minor fix.** X9: a single ERA5 series is drawn blue with a legend. The values are plausible (2.6–18.8 °C).

### WF1 forcing QA (rule 1.12 plot_model_forcing, 12:45)

<case>/outputs/models/hydrology/wflow/historical/default/forcing/plots/forcing_precip_map.png

**Verdict: OK.** Model-grid forcing shows the 0.25° block structure (no orographic downscaling) on the shared 700–1300 scale.

<case>/outputs/models/hydrology/wflow/historical/default/forcing/plots/forcing_temp_map.png

**Verdict: OK.** Lapse-rate detail is visible. The under-extension is correctly drawn, and 356 cells below 8 °C are disclosed in the caption.

<case>/outputs/models/hydrology/wflow/historical/default/forcing/plots/forcing_pet_map.png

**Verdict: needs correction.** X8 (shared `map_reference.json` PET scale): the map is one colour.

<case>/outputs/models/hydrology/wflow/historical/default/forcing/plots/forcing_precip_annual.png

**Verdict: minor fix.** ≈ 1100 mm/yr, in ERA5 blue (the approved WF1 forcing exception). X4: the label crosses the 2019–2020 segment.

<case>/outputs/models/hydrology/wflow/historical/default/forcing/plots/forcing_pet_annual.png

**Verdict: minor fix.** 625–713 mm/yr, with 2018 the maximum. X4: the label is crossed by the 2018–2021 line.

<case>/outputs/models/hydrology/wflow/historical/default/forcing/plots/forcing_temp_monthly.png

**Verdict: OK.**

### WF1 evaluation and hydrology summaries (rules 1.12b, 1.15, 13:00)

<case>/outputs/models/hydrology/wflow/historical/default/plots/budyko_observed_runoff_coefficient_stations.png

**Verdict: minor fix.**
- Layout, limits and headroom follow cst-style. Q/P is 0.50 at auto 01 and 0.41 at villigst, with an aridity index ≈ 0.6; these come from synthetic discharge.
- The title does not name ERA5 (X6).
- The two stations are distinguished by Terracotta and blue fills; the blue reads as "observed" elsewhere. Consider one neutral fill, since the labels already identify the stations.

<case>/outputs/models/hydrology/wflow/historical/default/plots/wflow_gwr_monthly_clim_band_basin_avg.png

**Verdict: OK.** Negative recharge in April–July is physical, per cst-style; the annual sum is ≈ 60 mm. A zero reference line would help readers but is not required. X6.

<case>/outputs/models/hydrology/wflow/historical/default/plots/wflow_aet_annual_ts_basin_avg.png

**Verdict: minor fix.** 560–625 mm/yr. X4 (the label sits on the trend line next to the 2020–2021 segment); X6. The period is 2008–2022, while the monthly cycle covers 2007–2022 (D1).

<case>/outputs/models/hydrology/wflow/historical/default/plots/wflow_pet_monthly_clim_band_basin_avg.png

**Verdict: OK.** The monthly sum is ≈ 649 mm, consistent with the forcing PET. X6.

<case>/outputs/models/hydrology/wflow/historical/default/plots/locations/hydrograph_1010.png

**Verdict: minor fix.**
- The five panels, colours and dashes follow the approved WF1 station exception. The empty 2005–2007 axis span follows the five-year-grid rule.
- X10: the series labelled "Observed" is synthetic.
- The lowest FDC decade (10⁰) is unlabelled.
- The caption calls the simulated colour "vermillion"; the house term is Terracotta.

<case>/outputs/models/hydrology/wflow/historical/default/plots/locations/hydrograph_1020.png

**Verdict: minor fix.**
- X10.
- The FDC log axis spans 10⁻⁵–10³ because the simulated flows fall near zero. Rendering every positive value is the approved rule, but it compresses the informative range. This is a model issue, not a plotting one.

<case>/outputs/models/hydrology/wflow/historical/default/plots/locations/performance_1010.png

**Verdict: OK.** The table layout follows cst-style. The values (KGE −0.30 daily) are against synthetic data, so they carry no evidential weight.

<case>/outputs/models/hydrology/wflow/historical/default/plots/locations/signatures_peaks_1010.png

**Verdict: minor fix.**
- The panel c legend sits over the 2021 peak (1600 m³/s).
- In b, the "R² = 0.00" label sits on the 1:1 line.
- Legend case differs between panels: "Observed" in a, "observed" in c.
- **Fix:** move the legend to a free corner, or place it outside the panel; offset the R² label away from the 1:1 line.

<case>/outputs/models/hydrology/wflow/historical/default/plots/locations/signatures_lows_1020.png

**Verdict: minor fix.** The R² label sits on the 1:1 line; X10. Simulated 7-day minima of 0–2.5 m³/s at Villigst are a model deficiency (see Data quality).

<case>/outputs/models/hydrology/wflow/historical/default/forcing/plots/forcing_precip_monthly.png

**Verdict: OK.** ERA5 blue with a 10–90 % band, the approved forcing exception. The monthly means sum to ≈ 1090 mm.

<case>/outputs/models/hydrology/wflow/historical/default/forcing/plots/forcing_temp_annual.png

**Verdict: minor fix.** 7.8–10.4 °C, +0.73 °C decade⁻¹. X4: the label is crossed by the 2019–2020 segment. The forcing annual series starts in 2007, while the Wflow annual summaries start in 2008 (D1, warm-up).

<case>/outputs/models/hydrology/wflow/historical/default/forcing/plots/forcing_pet_monthly.png

**Verdict: OK.** The monthly means sum to ≈ 650 mm, matching the Wflow PET cycle.

<case>/outputs/models/hydrology/wflow/historical/default/plots/wflow_gwr_annual_ts_basin_avg.png

**Verdict: minor fix.** 26–76 mm/yr, −18.4 mm decade⁻¹, with 2018 the minimum. X4: the label is crossed by the 2019–2021 line. X6.

<case>/outputs/models/hydrology/wflow/historical/default/plots/wflow_pet_annual_ts_basin_avg.png

**Verdict: minor fix.** 621–709 mm/yr, consistent with the forcing PET. X4: the label is crossed by the 2018–2019 line. X6.

<case>/outputs/models/hydrology/wflow/historical/default/plots/wflow_aet_monthly_clim_band_basin_avg.png

**Verdict: OK.** The monthly sum is ≈ 600 mm. AET ≈ PET from November to February, i.e. energy-limited, which is plausible. X6.

<case>/outputs/models/hydrology/wflow/historical/default/plots/locations/performance_1020.png

**Verdict: OK.** Daily KGE −0.62, NSE −4.82, Pbias +6 %, all against synthetic data.

<case>/outputs/models/hydrology/wflow/historical/default/plots/locations/signatures_lows_1010.png

**Verdict: minor fix.**
- The panel c legend sits over the 2021 peak (≈ 1200 m³/s).
- The b "R² = 0.00" label sits on the 1:1 line.
- Legend case differs between panels a and c.
- X10.
- Simulated 7-day minima are 1–8 m³/s against 10–29 m³/s observed (synthetic).

<case>/outputs/models/hydrology/wflow/historical/default/plots/locations/signatures_peaks_1020.png

**Verdict: minor fix.** Same findings as `signatures_peaks_1010`: the legend covers the 2021 peak (660 m³/s), and the R² label sits on the 1:1 line. Simulated annual maxima at Villigst are 150–660 m³/s against 85–175 m³/s observed, so the simulated response is flashy.

<case>/outputs/models/hydrology/wflow/historical/default/plots/subbasins/wflow_gwr_annual_ts_subbasin_102.png

<case>/outputs/models/hydrology/wflow/historical/default/plots/subbasins/wflow_aet_monthly_clim_band_subbasin_101.png

**Verdict: minor fix (annual series), OK (monthly band).** These use the same renderer as the basin-average figures: X4 applies to the annual series, X6 to both. The values track the basin averages.

### WF2 CMIP6 projections — `data/climate/projections/cmip6/plots/` (rules 2.0x, 16:56–17:01, relaunch 15:01; sampled)

Producer: `blueearth_cst/projections/gcm_diagnostic_figures.py`. Palettes come from `config/plotting/colors.yml` → `projection_changes`, which is the approved UNESCO Figure 13 ramp, so it is not a defect.

Data checks from `report.md`:
- 48 usable data points: 12 models × 4 SSPs, one member each. 48 of 192 requested combinations resolved; the rest are member_not_published (138), member_superseded (4) and reference_member_unpublished (2).
- Reference window 1995–2014, 20 complete years.

Plausibility:
- The raw GCM historical ensemble gives ≈ 930 mm/yr basin precipitation, against ERA5 ≈ 1060. This bias is expected, and only change factors are used downstream.
- Temperature change in 2081–2100 is 0.2–2.6 °C (SSP1-2.6) and 2.8–7.5 °C (SSP5-8.5). Precipitation change is −12 to +24 %.
- JJA drying and DJF wetting strengthen with forcing, as expected for western Germany.

<case>/outputs/data/climate/projections/cmip6/plots/full_period/cmip6_ensemble_coverage.png

**Verdict: minor fix.**
- The "Family" column is inconsistent. MPI-ESM1-2-LR is tagged "ECMWF", by ECHAM ancestry, while EC-Earth3 (IFS) and CNRM-CM6-1 (ARPEGE-IFS) are "–". UKESM1-0-LL (HadGEM) is also "–".
- Every cell is the same fill, so the table does not show that only one member per combination resolved.
- **Fix:** complete the family lookup consistently, or drop the column. Show member counts in the cells.

<case>/outputs/data/climate/projections/cmip6/plots/full_period/cmip6_temp_annual_basin.png

**Verdict: OK.** Per-SSP panels pair annual levels with anomalies. The 1995–2014 historical mean is ≈ 9.5 °C, consistent with ERA5.

<case>/outputs/data/climate/projections/cmip6/plots/full_period/cmip6_precip_annual_anomaly_basin.png

**Verdict: minor fix.** The four SSP medians and their bands overlap into one unreadable mass after 2015. **Fix:** use per-SSP panels, as the temperature sibling does.

<case>/outputs/data/climate/projections/cmip6/plots/full_period/cmip6_precip_temp_change_cloud_periods_basin.png

**Verdict: minor fix.** Connecting lines join each member's 2041–2060 and 2081–2100 points, but both ends use the same marker, so readers cannot tell which end is which. **Fix:** use hollow markers for the earlier period, or add an arrowhead.

<case>/outputs/data/climate/projections/cmip6/plots/period_2081_2100/cmip6_precip_temp_change_cloud_basin.png

**Verdict: OK.** Square area, inset legend and axis titles follow cst-style.

<case>/outputs/data/climate/projections/cmip6/plots/period_2081_2100/cmip6_precip_temp_sign_agreement_basin.png

**Verdict: OK.** The figure follows the approved form. The legend wraps column-major, which puts 60–80 % on a second row; this is cosmetic.

<case>/outputs/data/climate/projections/cmip6/plots/period_2081_2100/cmip6_precip_monthly_change_basin.png

**Verdict: OK.** Boxes per SSP against a reference-variability band. In summer under SSP5-8.5 the median reaches −33 % (August).

<case>/outputs/data/climate/projections/cmip6/plots/period_2081_2100/cmip6_temp_annual_change_map_basin_page_01.png

**Verdict: minor fix.**
- Column headers use raw ids ("ssp126"); use "SSP1-2.6" as every other WF2 figure does.
- Information note: the approved common symmetric scale (±10 °C, 2.5 °C classes) gives one colour per panel for a 4400 km² basin. The maps show GCM cell edges (CNRM) more than spatial structure. This is a design question for the owner, not a defect.

<case>/outputs/data/climate/projections/cmip6/plots/period_2081_2100/cmip6_precip_monthly_change_map_canesm5_ssp585_basin.png

**Verdict: OK.** It uses the approved palette and the shared ±100 % scale. The pattern is consistent with the box plot: dry from June to October, wet in winter.

<case>/outputs/data/climate/projections/cmip6/plots/period_2081_2100/cmip6_precip_seasonal_total_basin.png

**Verdict: OK.** Each season has its own axis with a Historical divider, and the panel titles give reference amounts, per cst-style.

<case>/outputs/data/climate/projections/cmip6/plots/period_2041_2060/cmip6_temp_monthly_cycle_basin.png

**Verdict: OK.** The legend sits above the plot.

## Stale figures (not reviewed as current output)

These figures exist but were deliberately not reviewed. No E-OBS figure was reviewed in this round.
- `data/climate/historical/eobs_20060101_20221231/plots/**`: 17 PNGs.
- `data/climate/historical/source_comparison/plots/basin_average/**`: 14 PNGs, ERA5-vs-E-OBS basin comparisons.

**Why they are stale:**
- All 31 are dated 2026-11-29 14:41–14:42.
- The current `project_config.yml` is ERA5-only: the `eobs_rain` and `eobs_full` forcing sets are commented out at L42–49.
- The reviewed run (11:25) ran no E-OBS rule.
- An earlier run today (`logs/2026-11-30_11-08-23Z__all-workflows/`, "climate data era5, eobs") did start an E-OBS extraction at 12:09, but it wrote no figures. The PNG dates are unchanged.
- The empty `eobs_19950101_20141231/` folder is likely left over from that run's extraction; I did not check this.

**Do not review them as-is.** They were rendered by older toolbox code, from a run whose config no longer exists. To assess the E-OBS figures, re-enable an E-OBS forcing set and rerun WF0. Otherwise, prune these folders or keep them out of any figure index, so readers do not mistake them for this run.

## Pending

- **WF2:** sampled only; see the coverage line above. The not-opened files are mostly per-model or per-page variants of opened types.
- **WF3 and WF4:** still running. At 17:11 WF4 was writing `stress_test_02` forcing, and no experiment PNGs exist yet.
- **Rewrite check:** none of the reviewed WF0/WF1 PNGs were rewritten by the 15:01 relaunch. Checked with `find -newermt "2026-11-30 15:01"`.

## Method, checks and limits

- Every listed figure was opened as a PNG at the delivered resolution. Producing rules were taken from the run log and benchmarks, plotting functions from the code at `chore/t051`.
- Numeric checks were read-only Python on `outputs/` NetCDF/CSV, with scripts in `.tmp/job/t051/`: `stats_spatial*.py`, `diag.py`, `tx.py`, `essen.py`. They covered basin statistics of the spatial layers, the ERA5 2022 tmin/tmax swap, the ERA5 time stamps, and the Essen annual table.
- Approved cst-style exceptions were not flagged: WF1 blue dashed observations, ERA5 blue in forcing QA, the trend-interval outside legend, the 5-year annual-mean grid in hydrographs, and the full positive FDC log range.
- Skills loaded: `python-plotting` with all four references (inspection, layout, plot patterns, maps), and `hydro-indicators` (SKILL body only; no indicator computation was needed). `climate-projections` checks were applied to the WF2 sample: member identity, reference window, units and period labels. `climate-stress-testing` was read but not applied, because no WF3/WF4 figures exist yet.
- Limits:
  - D1 was traced to the catalog convention and the tables, not to the extraction code.
  - Whether Wflow reservoirs were added (rule 1.07) was not checked.
  - The not-opened files are listed above.
