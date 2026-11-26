---
title: "Reading the outputs"
subtitle: "Find results, check their status and read indicator tables"
---

Start with the [run summary](glossary.md#run-summary), inspect the basin and climate plots, then read the
indicators relevant to your question. This guide helps you locate results, check their status and connect them
to climate conditions.

Figures illustrate output formats. They come from an arid test basin, not from the quick-start catchment in
Gabon, so your values and maps will differ. In the website chapter, select an image to inspect the full-size
version. The complete HTML manual embeds the images directly; use browser zoom to enlarge them.

All paths below are relative to the [output directory](glossary.md#output-directory) set by
`project.project_dir` in your [case](glossary.md#case)'s [project file](glossary.md#project-file). For the
external case example, this is `C:/cst-cases/my-basin/default/outputs/`.

## Browse saved results

From the toolbox folder, point the viewer at the case's output directory. For the example above, run

```powershell
pixi run python scripts/view_results.py --project "C:/cst-cases/my-basin/default/outputs"
```

Open the printed HTML file in a browser. To keep the catalogue in the toolbox folder, run the following from that folder, replacing the project path and report name for your case.

```powershell
pixi run python scripts/view_results.py --project "C:/cst-cases/my-basin/default/outputs" --output reports/my-basin.html
```

You can build the catalogue as soon as the output directory exists. For example, after historical climate analysis, you can open a precipitation map before building the hydrological model. A chapter without results says “No results available yet” and names the workflow to run.

The catalogue works offline. Enable JavaScript to open the chapters; without it, only the Overview is readable.

### Overview

The **Overview** is the unnumbered landing page. It introduces the project with key facts, the elevation map, a link to the introduction and a card for each chapter. The pages after it and their fixed sections are numbered. **1. Introduction** explains the stress-test approach and leads to three pages:

- **1.1 Data** shows the subbasin map, a table of reporting locations and the compared climate sources.
- **1.2 Workflows** shows how the workflows connect.
- **1.3 Models** describes the hydrological model and the scenario generation, with the facts collected for each.

The result chapters follow from **2. Historical climate**. **Previous** and **Next** at the foot of the Introduction pages and chapters step through them in order. Select a map to enlarge it. Select an entry in the contents list, a card or a name in the diagram to open a chapter. The contents list stays beside the page, or above it in a narrow window.

The table on the Data page gives each location's name, location ID, subbasin, type and position on the model's river network. **All basin outputs** leads to the full location registry. When the historical climate analysis compares two or more sources, a second table lists each dataset's time step, time window, grid size, reference and remarks; **All source comparison outputs** leads to the comparison's figures and tables.

The hydrological model and the scenario sets are independent and combine in the experiments. Stochastic scenario sets sample changes in temperature and precipitation independently of the climate projections. Projections supply the plausibility overlays and the factors used in the separate GCM delta-change method.

### Chapters

The chapters are **Historical climate**, **Hydrological model**, **Climate projections**, **Scenario sets** and **Experiments**. Each one shows key facts and a selection of its saved results.

1. Choose the climate source, forcing set, scenario set or other result group above the figure. In Hydrological model, **Show** offers **Land cover and soils** for the land cover, leaf area index and soil maps, each forcing set, and the forcing comparison. Each choice shows only its own figures; a figure that was not saved for it is left out.
2. Select a thumbnail to show that figure large with its caption. Where a figure repeats, choose the **Subbasin** or **Location**.
3. Select the large figure to enlarge it. Use the buttons or the left and right arrow keys to step through the figures, **Open image file** for the original, and **Close** or Escape to return.

Hydrological model, Scenario sets and Experiments also preview one key table when it was saved. Experiments has no figure selection. When the experiment uses a stochastic scenario set with a temperature × precipitation grid, it shows the response surface explorer, with its export buttons; **Open in its own window** shows the same explorer on a page of its own. Leaving the chapter resets the explorer. Below it, the chapter previews the discharge group indicators, from the `default` indicator set if available. A notice above the table says when the latest update of that set failed.

Climate projections with several future periods show figures for the first period. Find the other periods under All outputs. If a chapter says “No highlights to show”, use **All outputs for this chapter** to see what was saved.

### All outputs

**All outputs** holds every saved figure, table and report. Its index counts the results of each chapter and links to their topics. A topic link opens the topic together with the source, set or run that holds it, even when other sources do not have it. You can also choose a chapter, then a source, set or run, and select a topic heading. Opening a topic closes the previous one.

Within a topic, choose a **Figure** from the dropdown above the figure. When several tables are available, the **Table** dropdown sits directly above the table preview, below any figure. For example, **Water balance** in the hydrological model chapter pairs the Budyko figure with its supporting tables. Repeated contexts, such as each subbasin, share one topic with a selector. Select a figure image to open the full-size original with its embedded annotations.

Experiments have up to four views here. **Results** holds the experiment's own files, when it saved any. **Indicators** lists the indicator sets, with the indicators grouped by variable. **Response surfaces** links to the response surface explorer. **Simulation runs** offers a run selector for the individual simulation time series. A damaged indicator set is marked “unavailable” with the reason. Other verified sets remain accessible. If the latest attempt to update a set failed and its previous tables are still valid, the page says so and shows those tables.

### Workflow status

The Overview counts the completed workflows. Each workflow has a status symbol in the contents list and a label on its card and chapter page. An incomplete chapter states the reason; for other chapters, hover over the label.

- **✓ Complete** means the latest recorded execution finished its configured full target successfully.
- **◐ Incomplete** means execution failed, has no confirmed finish, covered a narrower target, or reported a partial indicator set. Saved results without execution history also appear as incomplete.
- **○ Not started** means the catalogue found neither an execution nor saved results for that workflow.

Dry runs do not change status. Earlier results stay accessible after a failed rerun. The Introduction and its Data, Workflows and Models pages have no status of their own.

### Tables

Table previews show up to five rows and ten columns. Numeric columns show up to three decimal places, with scientific notation for very small values. Hover over a rounded value to see the original precision. Select the table title marked **Download CSV** or **Download TSV** to save the full-precision file, then open that copy from the browser's downloads list.

To open the original tables in the application registered for CSV or TSV files, add `--open` to the project command. The toolbox opens a local catalogue window, where the table titles are marked **Open CSV** or **Open TSV**. Close the catalogue window to end the session.

```powershell
pixi run python scripts/view_results.py --project "C:/cst-cases/my-basin/default/outputs" --output reports/my-basin.html --open
```

### Title and introduction

By default, the Overview heading is the case and trial name, or the output directory's name if it is not called `outputs`, followed by a general introduction. To use your own words, save a YAML file beside the project file, for example `C:/cst-cases/my-basin/default/viewer_text.yml`. Give a title, a summary or both, as plain text; the file accepts no other entries. Line breaks become spaces.

```{.yaml filename="viewer_text.yml"}
title: My basin, seasonal flows
summary: >
  Tests how seasonal flows in the basin respond to
  changes in temperature and rainfall.
```

Pass the file with `--text`. A relative path starts from the folder where you run the command.

```powershell
pixi run python scripts/view_results.py --project "C:/cst-cases/my-basin/default/outputs" --text "C:/cst-cases/my-basin/default/viewer_text.yml"
```

The text changes only the Overview heading and introduction. The page header keeps the project name. The text is not saved with the results, so pass `--text` each time you build the catalogue again.

### Links and refreshing

The page address records the chapter and what you selected in it. You can bookmark a figure or topic, reload it and use the browser's Back and Forward buttons. A name that no longer exists opens the first choice.

Run the same command again, with the same options, after a workflow writes results. It builds the catalogue again and refreshes eligible experiment pages from saved files. The HTML links to the saved figures, full tables and experiment pages using relative paths. If you relocate the toolbox or the case independently, build the catalogue again. For a single experiment, see [Browse annual response surfaces](../technical-manual/workflow-simulate-system.md#browse-annual-response-surfaces).

## The layout

```text
<project_dir>/
├── data/
│   ├── spatial/                         basin geometry and reporting locations
│   └── climate/
│       ├── historical/                  extracted climate per dataset and their diagnostics
│       │   └── source_comparison/       comparison of the climate datasets
│       └── projections/
│           └── <ensemble>/              projection products
├── models/
│   └── hydrology/
│       └── wflow/                       one model: static maps, TOMLs, _engine/
│           └── historical/
│               ├── <forcing-set>/       forcing, run, plots and tables per forcing set
│               └── forcing_comparison/  comparison of two or more forcing sets
├── scenarios/
│   └── <name>/                          one scenario set: series, lookups, settings
├── experiments/
│   └── <name>/
│       ├── simulations/<run_id>/       saved simulation results, one folder per run
│       └── results/
│           └── indicator_sets/
│               └── <set-id>/            indicator tables and definitions
├── logs/
│   └── <timestamp>__<scope>/             summary, transcript and diagnostics
└── config/                              the settings each workflow ran with
```

Folders named `_engine/` hold the toolbox's own records; you do not need to open them. Everything you read
(tables, figures, settings copies, reports) sits outside them.

Each [forcing set](glossary.md#forcing-set)'s historical simulation is in
`models/hydrology/<model>/historical/<forcing-set>/` (`default` for a single forcing set); with two or more
forcing sets, `historical/forcing_comparison/` compares them. The default model is `wflow`. A further model,
such as a registered calibration, has its own folder beside it, and `models/hydrology/comparisons/<name>/`
compares models. See [one model per folder](../technical-manual/workflow-build-model.md#model-versions).

To archive an assessment, keep the whole output directory: indicator tables alone do not record the model,
climate conditions or settings behind them. Change settings in the case files; the copies under `config/`
record past runs.

## Native model grids {#native-grids}

Opt into [native grid output](../technical-manual/configuration.md#netcdf-grid) separately in the
model-building and simulation [workflow files](glossary.md#workflow-file). Historical grids are saved at
`models/hydrology/wflow/historical/<forcing-set>/run/output_grid.nc`; selected scenario runs each produce
`experiments/<name>/simulations/<run_id>/output_grid.nc`. `<forcing-set>` is the name of the simulated forcing
set, such as `era5`, when `climate.forcings` declares two or more sets, and `default` when it declares one.

## Check whether a run finished

1. **Read the summary:** open the `summary.md` named by the run command and check outcomes and warnings.
2. **Investigate problems:** follow the workflow-log links. A command may only preview tasks or find
   that existing results need no updates. Successful completion alone does not mean new results were calculated.
3. **Find the results:** confirm that the expected climate series, model responses or indicators exist for the
   selected experiment. If completion is uncertain, check its saved run information using the
   [output reference](../technical-manual/saved-results.md).
4. **Check interpretation:** read indicator definitions, units and limitations before comparing values.
   A completed computation does not establish that its results are suitable for your assessment.

Missing measurements remain unavailable, not zero. Use [benchmarking](../technical-manual/runtime-and-resources.md) for timings.

## Inspect the basin and historical conditions

### Basin maps

Begin with the spatial maps: check the catchment boundary, river network and
[reporting locations](glossary.md#reporting-location).
<figure class="guide-map-figure">
<div class="guide-map-grid">
<div>
<span class="guide-panel-label">a) Basin and river network</span>

[![](assets/illustrations/basin.png){fig-alt="Example basin boundary, river network and reporting locations." width=100%}](assets/illustrations/basin.png)

</div>
<div>
<span class="guide-panel-label">b) Elevation</span>

[![](assets/illustrations/elevation-map.png){fig-alt="Example elevation map in metres above sea level." width=100%}](assets/illustrations/elevation-map.png)

</div>
<div>
<span class="guide-panel-label">c) Land cover</span>

[![](assets/illustrations/land-cover-map.png){fig-alt="Example map of land-cover classes." width=100%}](assets/illustrations/land-cover-map.png)

</div>
<div>
<span class="guide-panel-label">d) Soil clay content</span>

[![](assets/illustrations/soil-clay-map.png){fig-alt="Example soil clay content map in mass percent." width=100%}](assets/illustrations/soil-clay-map.png)

</div>
</div>
<figcaption>Example spatial outputs for inspecting the basin and datasets prepared for your case.</figcaption>
</figure>

### Historical climate

Examine the historical climate diagnostics for coverage, seasonality, variability and differences
between sources. Check each source's available period before choosing historical forcing.

[]{#climate-extent-and-basin-cells}

The extracted climate rectangle includes a one-source-cell margin for forcing preparation; it does
not enlarge the modelled basin. See
[climate grids and basin cells](../technical-manual/data-formats-and-conventions.md#files-prepared-or-read-during-processing)
when comparing the map extents.

<figure class="guide-map-figure">
<div class="guide-map-grid">
<div>
<span class="guide-panel-label">a) Mean annual precipitation</span>

[![](assets/illustrations/precip-map.png){fig-alt="Example ERA5 mean annual precipitation map in millimetres per year." width=100%}](assets/illustrations/precip-map.png)

</div>
<div>
<span class="guide-panel-label">b) Mean annual temperature</span>

[![](assets/illustrations/temp-map.png){fig-alt="Example ERA5 mean annual temperature map in degrees Celsius." width=100%}](assets/illustrations/temp-map.png)

</div>
</div>
<figcaption>Example historical climate maps, keeping the native climate grid to show its
resolution relative to the basin.</figcaption>
</figure>

<div class="guide-map-grid guide-climate-comparison">
<figure>
<span class="guide-panel-label">a) Seasonal precipitation</span>

[![](assets/illustrations/climate.png){fig-alt="ERA5 mean monthly precipitation with a 10th–90th percentile band." width=100%}](assets/illustrations/climate.png)

<figcaption>ERA5 mean monthly precipitation, with the 10th–90th percentiles across available years.</figcaption>
</figure>

<figure>
<span class="guide-panel-label">b) Annual precipitation</span>

[![](assets/illustrations/annual-precip-trend.png){fig-alt="ERA5 annual precipitation totals and Theil–Sen trend." width=100%}](assets/illustrations/annual-precip-trend.png)

<figcaption>ERA5 annual precipitation totals and Theil–Sen trend.</figcaption>
</figure>
</div>

### Historical model

For the historical model, review forcing and evaluation figures under `models/hydrology/wflow/`.
Compare simulated flows with observations when available, and examine the seasonal water balance
and spatial patterns. Source agreement and plausible-looking figures do not replace model evaluation.

<figure class="guide-illustration" style="max-width:480px">

[![](assets/illustrations/hydrograph.png){fig-alt="Example discharge diagnostic sheet with daily flows, annual means, seasonal cycle and flow-duration curves." width=100%}](assets/illustrations/hydrograph.png)

<figcaption>Example simulated discharge diagnostics: daily flows, annual means, seasonal cycle and
flow-duration curves.</figcaption>
</figure>

This illustration contains simulated flows only. Comparison with observations requires records supplied
for your own case.

## Reading scenario exports

After scenario generation finishes, `scenarios/` contains weather series and tables describing their
[realizations](glossary.md#realization) and climate perturbations.

Each experiment uses a specific set of generated climate scenarios. Generating new scenarios can replace
the tables in `scenarios/`, so they may no longer describe an earlier experiment. Check which scenarios
the experiment used before linking its indicators to these tables.

## Reading projection diagnostics

### Tables and coverage

Look in `data/climate/projections/<ensemble>/summary/` for change-factor tables and their data sources. The
`analysis/` tables identify coverage and availability; check whether models, periods or variables were
excluded before comparing the ensemble. Figure captions explain the period and spatial coverage behind each
figure. Use projected changes to interpret the climate conditions in your stress test. Ensemble spread does
not assign probabilities to its hydrological outcomes.

### Derived variables

Figures cover precipitation and temperature only; calculated PET, dew point and wind add rows to the same
tables. See [dew point and wind](../technical-manual/projected-derived-variables.md#dew-point-and-wind)
for their methods, spatial averaging and records.

See [projected PET](../technical-manual/projected-derived-variables.md#pet)
for configuration, source requirements and qualification limits. PET does not add a stress-test axis.

### Paired changes

<figure class="guide-illustration" style="max-width:440px">

[![](assets/illustrations/cmip6-cloud.png){fig-alt="Numbered model points show paired Ruhr precipitation and temperature changes, coloured by SSP." width=100%}](assets/illustrations/cmip6-cloud.png)

<figcaption>Ruhr precipitation (%) and temperature (°C) changes for 2041–2060 relative to 1995–2014. Each point pairs the changes for one model and scenario after member averaging. Match the number to the model key and the colour to the SSP.</figcaption>
</figure>

Point density does not represent probability.

### Temperature trajectories

<figure class="guide-illustration" style="max-width:520px">

[![](assets/illustrations/cmip6-temperature.png){fig-alt="Example annual CMIP6 temperature trajectories with scenario medians and ensemble ranges." width=100%}](assets/illustrations/cmip6-temperature.png)

<figcaption>Example temperature trajectories relative to 1985–2004, with model medians and ranges.
Shading marks the future comparison period.</figcaption>
</figure>

Members are averaged within each model before summarizing across models. The ribbons show the model
range, not a confidence interval.

### Seasonal precipitation

<figure class="guide-illustration" style="max-width:560px">

[![](assets/illustrations/cmip6-seasonal-precip.png){fig-alt="Seasonal precipitation changes in percent for four supported emissions scenarios; hatching identifies the dry summer season." width=100%}](assets/illustrations/cmip6-seasonal-precip.png)

<figcaption>Seasonal precipitation changes (%) for 2040–2060 relative to 1985–2004, showing individual
models, medians and interquartile ranges.</figcaption>
</figure>

Points show models, bars mark medians, and boxes span interquartile ranges where at least ten models
contribute. The grey band estimates variation between period means from historical interannual
variability, assuming independent years. Hatching flags a dry season with too few eligible models for
a representative summary. SSP4-6.0 is omitted here because only four models contribute. DJF, MAM, JJA
and SON denote the four three-month seasons.

### Model agreement

<figure class="guide-illustration" style="max-width:560px">

[![](assets/illustrations/cmip6-agreement.png){fig-alt="Annual and seasonal robustness classes for Ruhr temperature and precipitation changes by SSP." width=100%}](assets/illustrations/cmip6-agreement.png)

<figcaption>Robustness of annual and seasonal Ruhr temperature and precipitation changes for 2041–2060 relative to 1995–2014. The sign gives the direction of the ensemble median.</figcaption>
</figure>

Saturated cells show a robust signal. Pale signed cells indicate agreement on direction without a robust signal. Grey cells indicate no change or no robust signal. Cross-hatching indicates conflicting signals. When cells are excluded, the key gives the reason. The accompanying tables give model counts.

### Transfer to another project

[]{#moving-projection-results-to-another-project}

To share these results with another project, follow
[Transfer climate-projection results](advanced-tasks.md#transfer-climate-projection-results).

## Stress-test results {#stress-test-results}

[]{#reading-an-indicator-set}
[]{#join-an-indicator-to-its-climate-settings}
[]{#opening-an-indicator-table-in-excel}

Indicator tables are in `experiments/<name>/results/indicator_sets/<set-id>/`.
[Stress-test results](results.md) explains what each table holds, how to check a value's status and how to
link it to its climate perturbation.

## Are these outputs current?

```{=html}
<span id="which-run-produced-these-files"></span>
```

A partial rerun can leave files from different runs side by side, and each indicator set is updated
separately, so a failed set may leave its previous tables in place. Check the run summary and the saved
records for each output to see which sets were updated; the newest log folder alone is not enough. Keep your
own analysis files outside the generated folders, which the toolbox may replace on rerun. The manual explains
[how to identify the source run](../technical-manual/results-and-interpretation.md#checking-which-results-are-current).
