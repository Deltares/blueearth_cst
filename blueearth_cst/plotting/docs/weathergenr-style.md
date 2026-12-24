# Styling weathergenr figures in CST

Last updated: 2026-12-24

Use this reference when styling or exporting ggplot2 figures returned by weathergenr in CST. It covers
appearance, panel layout and export settings for those figures, rather than a general style for all
weather diagnostics. The
[weather-generator interface](../../../dev/reference/toolbox-weather-generator-interface.md) describes
generation inputs, outputs and replacement requirements.

The [CST adapter](../../weathergen/plot_style.R) calls `weathergenr::style_weather_plot()`
on returned plots. It reads [style](../../../config/plotting/style.yml),
[colors](../../../config/plotting/colors.yml), and the weather-only
[overrides](../../../config/plotting/weathergenr.yml) at render time, after scientific identity is resolved.
These presentation settings do not enter generator or scenario identity.

From weathergenr 3.0.0 on, `style_weather_plot()` draws a diagnostic again from its data, so every change after it, such as the time-series template, belongs in the adapter's later steps. The package owns the marks, legends and statistics of its figures; CST sets the theme, the semantic colors, the panel sizes and the exceptions below.

## Figure conventions

- Time-series products use the [standard time-series template](cst-style.md#standard-time-series-template), including solid lines and the shared horizontal guides. The adapter applies these after native styling.
  Observations and agreement guides in other diagnostics are blue; stochastic ranges, points and summaries are gray. Significance thresholds and cone-of-influence guides are red. The wavelet significance contour stays black and its observed spectrum retains plain blue.
- Use 7 pt labels/headings and 6 pt tick labels from shared chart tokens, with DejaVu Sans where
  configured. Explicit partial-theme entries win. Fonts and marks retain physical sizes across grids.
- Facets use white, left-aligned lettered headings, horizontal major gridlines and darker borders.
  A single panel omits its heading and letter. Follow
  [the panel contract](panel-layout.md).
- Comparison panels show the median realization as a point and the full range as a bar, against the 1:1 guide. Each panel repeats its observed x-axis title. Medians are not renamed as means.
- Boxplots retain weathergenr's statistical definitions, with blue observations and gray simulations.
- `warm_annual_precip` overlays the traces of the annual model: each takes its own categorical color (`traces.palette` in `weathergenr.yml`, the default cycle without its blue) at `traces.opacity`, because the package's own opacity leaves a few traces barely visible. The historical record is drawn above them in dark slate at 1.3 pt.
- `annual_precip` has one panel per series on shared axes, the historical record first, each with the observed mean and range. Its page grows with the number of realizations. Annual axis labels are `Serial year` and `mm/day`.
- `monthly_cycle` shows the realizations as a gray range and the historical record in the dark slate of the annual traces. Its first panel holds the legend, and the panel headings hold the units. No ensemble mean is added.

## Panel layout in CST

The weather profile sets 45 × 45 mm plotting rectangles, preferred columns `[3, 2]` and a
180 mm maximum complete width in `weathergenr.yml`; three columns with their tick labels fit
that width, which 70 mm panels never did. A figure with exactly two panels uses
`two_panel_layout` (74 × 60 mm) instead, so it fills the page at about 175 × 80 mm like the wide
figures. Single-panel time series and spectra are 180 × 80 mm; `obs_power_spectra` is 140 × 80 mm. The CST adapter passes these settings and
the raster DPI from `style.yml` to `weathergenr::style_weather_plot()`. The generic
[panel contract](panel-layout.md) governs candidate measurement,
fit, dimensions and comparison across renderers.

The pinned weathergenr API uses `arrange_weather_panels()` to arrange ggplot2 panels and attach measured
layout dimensions to the patchwork; `export_weather_plot()` uses those dimensions when width and height
are omitted. The CST adapter passes explicit dimensions for non-faceted plots and uses the stored
dimensions for faceted plots. CST provides configuration translation, not a standalone ggplot2 adapter.
The R and Python implementations do not call each other's runtime.

Default R layout retains repeated y-axis titles. The compact weather profile keeps the y-axis title
only in the first column and retains tick values. Captions remain outside the exported PNGs; the
gallery carries their colour and summary explanations. Weather diagnostics use this measured layout;
Python adoption consists of isolated conformance renders; existing production figure families do not
automatically use this weather profile.

## Preserved figure exceptions

Observed wavelet power keeps its heatmap colors, red dashed guides, black significance contour and
aligned period coordinates across the two panes. The right pane has no y-axis labels/ticks; both
x-axis titles share a baseline, and the panel gap is 1.5 mm. Zero is not added to the period scale.

`warm_annual_stats` lists the statistics of the annual model in one panel, with a point per realization, the range behind them and a blue zero guide. `warm_annual_wavelet` uses a light-gray range, gray mean, blue observations and red dashed significance. `warm_annual_components` keeps weathergenr's own page, because its height follows from the shape of the domain; its purple-to-orange scale carries no meaning of wet or dry.

The perturbation comparisons (`perturbation_*.png`) take the shared theme and time-series guides through
`cst_perturbation_style()` but keep weathergenr's native marks: a heavy dark baseline with a white edge above up
to eight scenario lines, and minimum-to-maximum bands. Scenario colors come from the `ipcc_ar6_diverging`
change-map palettes: brown for drying and teal for wetting, blue for cooling and red for warming. The panel's
largest change takes the palette end and smaller changes step towards the pale centre, skipping its four palest
classes on each side. They use a 180 × 80 mm canvas, matching the other wide figures, but each
panel comes from its own weathergenr draw: precipitation levels in a), temperature levels in b), each with
its own inside legend. [`perturbation_figures.py`](../../experiment/perturbation_figures.py) chooses the members and
[`plot_perturbations.R`](../../weathergen/plot_perturbations.R) draws them.

## Delivery and integration

All figures go to `weathergenr/plots/` in the scenario set; exports overwrite the matching PNGs. CST owns export DPI
and non-facet canvas dimensions. Faceted diagnostics use measured stored dimensions. Captions in the
comparison HTML identify colors and summary meanings; they remain outside the exported plot objects.

The [installer](../../../dev/scripts/install_weathergenr.R) owns `required_version` and `required_sha`
and checks installed `Version` and `RemoteSha`. Run `pixi run install-rdeps` to install that pinned
source. The pin is outside `pixi.lock`; the upstream source itself is not part of this repository.
Shared Python map styling remains separate.
