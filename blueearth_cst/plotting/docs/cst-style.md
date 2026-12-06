# CST scientific plot style

Last updated: 2026-12-02

Use this reference for CST figure appearance and interpretation in WF0, WF1 and WF2. Shared rules apply
unless a figure-specific exception says otherwise. Plotting changes must preserve calculations and
statistical meaning. The [plotting README](../README.md) owns prepared drawing, presets and export;
the [panel contract](panel-layout.md) owns fixed Matplotlib and ggplot2 grid geometry;
[figure naming](figure-naming.md) owns filename grammar; and
[weathergenr styling](weathergenr-style.md) owns its ggplot2 figures in CST.

Descriptions without displayed titles or footers assume `plotting.annotation: none`. `caption` and
`title` add text outside the existing plotting canvas.

For interactive figure review, export with `plotting.annotation: none` and show captions as optional
external text in muted gray. Use concise journal-style prose: subject, source/period and essential
interpretation of colours, marks or uncertainty. Keep processing inventories and coverage bookkeeping
in metadata. A caption must remain available independently of the PNG. Align external captions with
the horizontal bounds of the plotting axes, excluding colourbars. For multiple panels, use their
combined horizontal extent; account for any tight-cropped export before mapping bounds to image pixels.

## Output paths

- Write graphics under `plots/`. WF0–WF2 retain readable `plots/figure_titles.md` and a
  `figure_titles.json` inventory beside the caption JSON. Title keys match ordinary caption keys.
  Every title names subject and relevant source, period or support. WF0 uses
  `[specific plot title] — [dataset] ([start year]–[end year])`; comparisons name contributing datasets.
  Chart and climate-index sheet years are those displayed (finite values), not the requested window;
  maps keep the analysed window of their climatology.
  Methods and spatial support remain in captions and metadata.
- `plotting.annotation` selects `none` (default), `caption` or `title` at ordinary PNG paths. Keep
  title and caption inventories in every mode. R/weathergenr figures are excluded. Spatial maps and
  legacy climate adapters without caption inventories still write title files.
- Keep readable captions in `plots/figure_captions.md`. Put machine manifests and internal analysis
  records in the output unit's single root `_engine/` under the
  [output naming rule](../../../dev/reference/dev-naming-conventions.md#generated-outputs-under-project_dir).
  Figure title and caption JSON lives in the unit's `_engine/plots/`, mirroring per-family subfolders.
  WF2's manifest paths resolve relative to its ensemble `plots/`. User-facing JSON stays with its data product.
- Generated names use lowercase snake_case, including `full_period/` and
  `period_<start>_<end>/`. WF2 source-specific names stay in
  `projections/projection_figures.FIGURE_FILENAMES`; the [figure naming reference](figure-naming.md)
  owns shared rules and the workflow profiles documented so far.

## Shared colour defaults

Observed water-balance diagrams retain every available station, with station names and matched-year
counts, adaptive axis limits and water/energy bounds. Unavailable stations are listed with reasons.
Axis labels name both ratios because their meaning is otherwise ambiguous. No reference curve is fitted.

- [`colors.yml`](../../../config/plotting/colors.yml) owns the categorical cycle, dataset and
  evaluation colours, SSP colours, climate-map colormaps and precipitation-anomaly colormap.
  `shared.plot_colors` resolves it relative to the toolbox, validates structure and hex colours, and
  reads it once per process. Restart an interactive Python session after editing. Matplotlib resolves
  colormap names at draw time.
- [`style.yml`](../../../config/plotting/style.yml) owns page/export defaults, typography, shared
  chart dimensions, lines, markers, bands, label backgrounds, `maps` geometry and evaluation-sheet
  appearance. Map feature and stream-order colours remain in `colors.yml`; both reach drawing code as
  `Preset.maps` tokens. `shared.plot_setup`, `shared.plot_preset` and `shared.plot_style` bridge these
  tokens to CST drawing. Figure-specific geometry stays with its renderer.
- The cycle starts blue, Terracotta, green, amber, violet, rose, cyan and slate; YAML owns exact values
  and order. ERA5 uses blue; CHIRPS and simulations use Terracotta. Time-series observations use gray
  under the template below; WF1 station evaluation retains blue dashed observations. Named dataset and
  evaluation entries reference cycle colours. Assign unknown datasets remaining colours in config order,
  skipping named colours already present; change marker shapes on repeat. The palette has no certified
  colour-vision-deficiency claim, so retain markers and labels; data time series use solid lines.
- Both shared Matplotlib contexts apply the cycle. Semantic presets take precedence: IPCC scenario
  colours, climate-map and anomaly colormaps keep their values. `historical_maps` holds the WF0/WF1
  reference ramps (blue precipitation, tan–brown PET, yellow–red temperature); `climate_maps` retains
  the legacy adapter's colormaps. Colours do not alter classification, normalization, data or
  scientific configuration identity.
- WF0–WF2 rules digest both YAML files in renderer params so edits schedule plots; WF1's combined
  evaluation/plotting job also refreshes its indicators. The historical map-reference producer tracks
  them as display dependencies without changing climate extraction or simulation identity. WF3's R
  adapter reads shared tokens and weather-only overrides at render time, outside scenario identity.
  Weather-specific appearance and filenames remain in the
  [weather guide](weathergenr-style.md).

## SSP scenario colors

- WF2 uses the IPCC AR6 palette for eight ScenarioMIP SSPs and LowNTCF. Key by CMIP6 experiment ID;
  SSP family and RCP palettes differ. [`colors.yml`](../../../config/plotting/colors.yml) holds the
  mapping, re-exported by `projections/projection_figures.py`. Unknown experiments keep literal labels
  and a muted fallback colour.

## Typography, axes and layout

- Design WF2 for 4–5 scenarios, 10–20+ models and possibly multiple members per model. Wrap panels,
  adjust member-trace opacity and retain clear summaries. Never silently omit models or scenarios.
- Use 7 pt axis/panel titles and 6 pt ticks/annotations in current scientific figures. Preserve
  physical font and mark sizes across canvases; scale captions and legends together in previews.
  Use modest white padding. Square plotting areas have equal physical axis lengths, not equal data scales.
- Give each labelled tick a visible mark. Annual series retain yearly ticks and, where appropriate,
  annual minor ticks; reduce labels on long records. Anchor major/minor ticks to the same calendar grid.
  Long WF2 records use 20-year major labels with five-year minor ticks. Comparable panels share limits and
  ticks.
- Content-sized tables and matrices (WF2 ensemble coverage and sign agreement) snap to the smallest
  standard width (88, 140 or 180 mm) that fits and stretch their cells to fill it, so text keeps the
  same proportion to the canvas for any number of models or scenarios.
- Axis titles show units alone, except WF2 reference-relative axes:
  `Relative to [reference-period] (symbol)`, using the actual period, e.g.
  `Relative to 1985–2014 (°C)` or `Relative to 1985–2014 (%)`. Absolute axes use units alone.
  Abbreviate variables as `Precip.`, `Temp.` and `PET`. Display `CHIRPS` in labels and legends; keep
  version details in source records. Other datasets take their display name from
  `shared/forcing_labels.dataset_name` (`E-OBS`, not `EOBS`), and unknown sources are upper-cased.
- Keep grids subtle. Label multiple panels `a)`, `b)`, etc. and explain them in captions. Default to
  no displayed figure title. In `title` mode add it above the figure without changing plotting area;
  preserve agreed panel labels in every annotation mode.

## Saved viewer interfaces

The project overview and annual explorer use Deltares blue (`#141E95`) for navigation, headings and controls, cyan (`#00C2EB`) for accent rules, and yellow (`#FFD434`) with a mint (`#00E399`) hover state for primary actions. These colours come from the [Deltares website](https://www.deltares.nl/en). Scientific figures, response surfaces and scenario symbols follow their figure-specific palettes.

## Interactive annual response surface

The results viewer follows the guided Egypt explorer. Use equal physical axis lengths for annual precipitation change (%) and temperature change (°C), a horizontal colour bar above the plot, and a labelled dashed threshold with a white halo. Binary is the initial view. Bands use threshold-centred red and blue intervals. Projection markers use the guided explorer’s scenario glyphs, colours and white outlines. The [simulation guide](../../../docs/technical-manual/workflow-simulate-system.md#browse-annual-response-surfaces) describes the contour and classification method.

## Legends, labels and points

- Default to a stacked legend in the less crowded upper corner inside the axes. Use white background,
  alpha 0.88 and no border. Annual comparison charts place it first and keep their slope labels out of
  its corner. In-plot labels use the same background with padding 1.2 and no edge.
- Trend-interval, SPI-fit and trend-sensitivity legends sit outside to the right,
  top-aligned with the panels. Narrow panels as needed without changing overall canvas width.
- Keep slope labels off their lines and point labels clear of map features. Annual-chart slope labels
  stack in the axes corner whose stack crosses the fewest drawn segments and markers (upper right
  preferred), with added headroom when every corner is occupied (`prepared_charts.draw_annual_trends`). Maps prefer `station_name`;
  missing/blank names fall back to `wflow_id`. Keep IDs in data and model output columns.
- Use contrasting point colours over maps. Scatter points have translucent fills and dark outlines;
  enlarged points use area 36 pt², alpha 0.7 and about 0.7 pt dark edges unless density requires
  adaptation. CHIRPS is Terracotta `#CC593D`; ERA5 is blue `#0D38E0`.

## Canonical figure rules

These rules apply to every figure family unless a figure-specific decision below states an exception.

- **No empty figures.** Never draw a figure, or a panel, with nothing to show. When availability follows
  from configuration (for example a period shorter than a method's minimum record), drop the figure
  from the declared outputs at parse time; otherwise omit the panel and record the omission in the
  caption or availability inventory. Do not write placeholder images or empty axes.
- **Identity encodings only when they distinguish.** Colour, marker and legend entries identify a
  category only when two or more are drawn. A single-dataset series is black (`#000000`), independent
  of dataset colour and source opacity. A single category (one season, one scenario, one source) has
  no legend; name it in the caption, e.g. `Season: JJA (Jun–Aug).` Bands and reference lines on a
  single-series chart (for example the 10–90th percentile band) are explained by the caption, not a key.
  On a comparison, the band key shows one swatch per series in that series' colour
  (`fundamentals.band_key`), never a neutral gray the bands do not use.
- **Borrowed temperature carriers.** A location series whose temperature is borrowed from another
  dataset (`ERA5 (on E-OBS grid)`) takes the carrier's colour only when the carrier is not also drawn
  natively; otherwise it keeps its grid dataset's colour so the two stay distinguishable.
  Every temperature or PET label (legend, title, caption; basin, subbasin, location, map and P–T
  figures) names the store's recorded `temp_pet_source` through `forcing_labels.variable_label`,
  never the precipitation dataset. A borrowed map is not "native": its title drops `Native-grid` and
  its caption reads "on the 0.1° E-OBS grid from ERA5". The P–T title and caption name the
  temperature dataset when it differs from the precipitation source.
- **Short names on panels, long names in captions.** Panel titles use the index's short name
  (`R10mm`, `Rx1day`, `R95p fraction`). The caption spells out each short name and defines any
  non-standard index, including thresholds and the reference period it depends on.
- **Panel grids.** Multi-panel sheets follow the [measured panel layout](panel-layout.md). At the
  standard 180 mm width this gives two columns for two or more panels: 3–4 panels as 2 × 2,
  5–6 as 2 × 3. Never fill a row of three above a single trailing panel. One panel uses one column.
- **Year labels follow the span.** Label every year for spans of up to 10 years, every second year up
  to 20, and five-year multiples beyond (`fundamentals.five_year_ticks`). A figure never shows a
  single labelled year.
- **Classed anomaly scales.** Historical annual anomaly maps and monthly precipitation calendars use equal-width classes on a linear scale, with white centred on zero. Round the half-class width upward to cover the pooled maximum absolute anomaly on maps or the 95th percentile of displayed absolute anomalies on calendars. For calendars, try five, seven, then nine classes and keep the first whose percentile reaches at least 75% of the rounded positive limit. Otherwise use the tightest range. Label the class boundaries regularly across the full key. Calendars show values beyond the limits in the darkest shades.
- **Sequential map keys.** Historical precipitation and PET reference keys take the smallest step of
  5, 10, 20, 50 or 100 mm/year that keeps the pooled span within eight classes, as temperature does with
  0.2, 0.5 and 1 °C. Thematic spatial keys break at a clip quantile or fixed levels, so they permit an
  upward extension with a distinct over colour (soil pH, centred on 7, permits both). The clay, silt
  and sand maps share one fixed class set, 10 % steps to 70 %, so a colour means the same fraction on
  all three; soil maps say "surface" and cite SoilGrids sl1 (0 cm) rather than "topsoil".
  Colour-bar maps use equal classes on a round step (`map_classes`),
  not equal-area quantile breaks; equal-area remains an explicit per-style option. Steps come from
  1, 1.5, 2, 2.5, 5 × 10ⁿ but carry no decimals unless the range needs them: a step is never finer
  than its own decade (whole numbers from 1 up, tenths from 0.1), so 1.5, 2.5 and 0.15 give way to
  the nearest admissible rung while 15, 25 and 150 remain. A quantity's own `step_ladder`
  (temperature's 0.25 °C) is taken as given.
- **Heatmap orientation.** Calendar heatmaps put months across (single-letter labels in reporting-year
  order) and years down, earliest at the top, so a row reads as one year's sequence.

## Color scales and colorbars

- Check keys against the drawn map frame after layout, including titles and ticks. Shorten overflow
  and shift keys inward. Reduce categorical text only if the full legend exceeds available space;
  warn if it still cannot fit. Comparable plots share limits; independent scales use the full
  light-to-dark range and visible intermediate values.
- Spatial maps and heatmaps use palettes tied to the plotted variable, independently of dataset identity.
  Use a diverging palette for signed anomalies with a meaningful zero: brown–teal (`BrBG`, brown dry)
  for precipitation, blue–red for temperature and red–blue for SPI; use sequential palettes for
  non-negative quantities. Climate-index maps use `colors.yml` → `climate_index_maps`: blue for rain
  amount, wet-day counts and wet spells; yellow–brown for dry spells; yellow–red for heat; blue for cold.
  Dataset colours remain for comparison lines and points. Colourbar titles use 10 pt padding. Heatmap
  colourbars use rectangular extensions; map keys follow the spatial-map extension rule below.
- Monthly precipitation departure calendars use the shared precipitation-anomaly colormap (`BrBG`,
  brown dry, teal wet) on the classed heatmap scale of the canonical rules above. Use a three-line
  colourbar title: `Precip.`, `anomaly`, `(mm)`. Comparison datasets sit side by side on a
  180 × 80 mm canvas, months across and years down, with year labels on the first panel only.
  Use the full layout width and zero extra inter-panel spacing, retaining preset padding and text sizes.
  Draw faint grid lines at month and year cell boundaries. The key shows a rectangular extension on
  each side that some cell exceeds. Omit the monthly-percentile companion. Missing cells stay gray. Remove unavailable
  legend rows and explain missing values in captions.
- SPI heatmaps use boundaries `-3, -2, -1, 1, 2, 3`, no zero tick, and a colourbar 80% of the
  plotting-area height. `diagnostic_figures.spi` sets canvas height to 0.8 times its standard stack
  height so the three-row strips are not flattened; this is a code setting, not a comparison to an
  earlier export.

## Spatial map template

- Geographic raster maps (WF0 source and WF1 forcing climatologies, WF1 spatial figures, basin map)
  use [`prepared_maps.py`](../prepared_maps.py) with `Preset.maps` tokens. Adapters prepare fields,
  classes, linework and basemap features; `shared/map_classes.py` prepares raster classes, relief
  and locator content.

| Element | Treatment |
|---|---|
| Coordinates | Aspect `1/cos(mid-latitude)`, signed round ticks, and `Longitude (°)` / `Latitude (°)` labels. |
| Frame | Same colour token as the key outline (`colors.axis`). |
| Rivers | Darker blue by stream order, width and shade stepped, thin reaches first, white halo. |
| Basin/divides | Black basin outline over dashed divides, thin white halo; shared divide edges drawn once. |
| Locations | Purple diamonds; bold names with thin white halo, placed clear of frame, marks and linework. |
| Points on spatial sheets | Name-only labels with short leaders. Magenta triangles identify rain gauges, green squares discharge gauges matched by `wflow_id`, charcoal crosses outlets, and diamonds other reporting points. A gauge at an outlet uses the discharge symbol. Only present types appear in the key. |
| Subbasin IDs | The subbasin overview labels each unit with its `subbasin_id` and uses the side panel for the location key. |
| Long names | Underscores shown as spaces; split near middle at `maps.location_label_wrap` characters. |
| Distance scale | Segmented bar in the clearest inside corner, with distance in kilometres or metres and length corrected for midpoint latitude. |
| Side panel | Reserve at least `SIDE_PANEL_MM` (34 mm) for sheets with a key or locator. Key titles wrap at `maps.key_title_wrap` (14 characters) and retain explicit line breaks. |
| Locator | Elevation sheet only. Square Positron locator with the main frame outlined in red and up to three city labels. A country-sized view is used where the basin and its surrounding country fit at a useful scale. |
| Keys | On spatial sheets, use the standard tick font for the untitled location key. Elevation places it beside the colour bar under the locator. Other sheets stack the thematic key above the location key. Subbasins use the location key alone. |
| Source credit | Thematic data source in the caption. Credit Positron and its providers inside the lower map margin when that background is drawn. |

Spatial sheets use a subdued Positron background outside the basin footprint. The frame adds 2.5% of its current span at each side and at the top, and 10% at the bottom for credit clearance. Elevation uses the existing basin-derived breaks and samples the brown ramp through 93% of its length. Rendered backgrounds are reused from the case-local cache described in the [basemap reference](../../../config/basemap/README.md).

- Elevation and thematic maps can draw a native-resolution river overlay via [the project configuration](../../../docs/technical-manual/configuration.md#shared-fields). For an alternate overlay, credit the river source in the caption and identify reporting locations as placed on the routing grid. The subbasin map draws the routing network.
- Elevation uses the parent-basin footprint. Cells can have valid elevation and lie inside the outline even when they drain outside the selected subbasin outlets.
- Fit the map frame within 150 × 95 mm with geographic aspect preserved. Equal geographic frames have
  equal physical plotting areas regardless of keys. Labels, keys and locators extend the canvas,
  without resizing map or typography. Measure after drawing and leave 3 mm outer canvas padding before
  adapter-specific cropping.
- Basin-focused views use padded bounds. Include nearby round endpoints when they add at most 5% of the padded span per edge, within valid geographic limits and any supplied raster extent. Thin coordinate ticks when their labels crowd at the final map size.
- Measure the distance scale at its rendered size and compare all four corners. Prefer clearance from insets, reporting-location markers and labels, linework, and basin or raster fill. Equal scores prefer bottom left, top left, bottom right, then top right. Use a light backing when the scale has to occupy mapped content.
- List only classes present in the drawn area and covering at least 0.1% of the basin. Draw smaller
  classes and name them in the caption. Reduce text if a legend exceeds frame height; warn if still
  too tall. Put colourbar units on a separate title line. Use `fundamentals.style_colourbar`, shared
  with heatmaps. Key tick labels carry no padded zeros (`0`, `0.4`, `−600`). Coordinate tick labels on
  one axis share the decimals its finest tick needs (`0.35`, `0.40`, `0.45`).
- Halo widths are `style.yml` `maps` tokens added to the line width (`river_halo_width`,
  `outline_halo_width`) or set as the text stroke (`location_label_halo_width`, `scale_bar_halo_width`).
  The river halo stays wide enough to keep rivers legible on the darkest precipitation classes and
  anomaly fills, where blue river cores carry little contrast.
- Location names sit on the shared in-plot label box (`charts.label_box`, halo-coloured fill)
  in addition to their text halo, so they stay legible over dark classes such as forest or high
  clay content.
- `MapScale.extend` names the sides permitted to show an extension. Draw a pointed extension only on a
  permitted side that a drawn finite cell (in frame, inside any mask) lies strictly beyond; the upper
  boundary belongs to the last class. Panel pages and matrices decide once over the whole panel set, so
  every page shows the same key. Off-scale cells keep the under/over colours either way.
- Place each point label at the lowest-penalty offset: leaving the frame dominates, then covering a
  marker, label or inset, then a river, then the basin outline or a divide. `prepared_maps.LABEL_*`
  constants hold the offsets and weights. Map labels show underscores as spaces; data, tables and
  captions keep the identifier.
- Label a single automatic outlet `outlet`. For multiple automatic outlets in the same map overlay, number them in location order as `outlet 01`, `outlet 02`, and so on. Supplied station names keep their usual map formatting. Chart labels and location titles apply the same rule to `auto_NN` names (`location_labels.station_display_label`); captions keep the identifier.
- Map captions use `map_frames.map_caption`: quantity and units, period, native grid spacing when the
  field records it, then the product credit, e.g. "Mean annual precipitation (mm/year) for 1991–2020
  on the native 0.25° grid from ERA5 (Hersbach et al., 2019)." Add only material map-specific notes
  (nonzero off-scale counts, PET method when recorded). When at most 12 native cells intersect the
  frame, add "Each colour block is one grid cell."

### Spatial map panels

Use `prepared_maps.draw_raster_panels` and `Preset.map_panels` for continuous spatial panel figures;
do not duplicate panel geometry in workflow adapters. `config/plotting/style.yml` → `maps.panels` owns
the shared CST defaults: four columns (three supported), 190 mm figure width, 1.5 mm horizontal gutters,
2 mm between heading/map row blocks, 3 mm outside padding and 4 mm heading space. Frames keep geographic
aspect; figure height follows their aspect and row count. Fill panels left-to-right, then down, without
dropping fields or creating empty map frames in an incomplete last row. `max_panels_per_figure` defaults
to 12. Larger sets split into ordered figures/pages; a partial final page retains identical map sizes,
geographic extent and colour classes. Export all pages with numbered filenames or to a multipage PDF;
captions identify page number and included fields. Never silently truncate excess panels.

For model-by-scenario or other labelled matrices, use `draw_raster_matrix`. It retains explicit row/column
labels, reserves `row_label_space_mm` (30 mm by default), and splits large matrices into rectangular page
blocks. A row never wraps into another model or category; map sizes and scales stay fixed across pages.
Unavailable combinations occupy explicit labelled tiles and count toward the page cap.
When per-tile headings are empty, omit their reserved height so column headings sit close to the maps.

Omit coordinate titles/ticks, repeated scale bars and location names. Retain basin outlines, dashed divides,
rivers and location markers. Scale markers, marker edges, lines, halos and frame borders by the square root
of panel width relative to 150 mm, bounded to 0.5–1 of full-map sizes. At the default twelve-panel layout,
6 pt diamonds become about 3.1 pt, basin lines 0.47 pt, divide lines 0.37 pt and marker edges 0.31 pt.
Month/panel headings use the readable 6 pt tick-font token, not the geometric scale factor. Colours and
stream-order distinctions are preserved. Full-size standalone maps retain their existing style.

Use one vertical colourbar at the right, aligned with the bottom map frame, with title and units above.
The shared preset reserves 16 mm for the key and labels; the bar is 2.3 mm wide and 64% of canvas height.
Use `style_colourbar` for its typography and outline. Keep identical classes across comparable panels and
figures. Show supplied major ticks only; disable automatic minor ticks so dense continuous ramps do not
acquire a gray fringe. If adjacent key labels would come closer than 0.6 mm, try a regular stride through the tick sequence that retains both ends. Prefer outward-rounded
whole-number limits/steps when the quantity supports them (as for t003 delta maps); retain scientifically
necessary fractional scales. Round fractional symmetric limits outward with
`fundamentals.round_up_to_ladder` and `SYMMETRIC_LIMIT_LADDER`, so half-limit ticks are also round. The
renderer consumes an explicit scale and never reclassifies supplied scientific values. Missing-data
meaning belongs in the caption.

## Figure-specific decisions

### Annual spatial anomalies

- Optional historical P/T anomaly maps show every comparison reporting year on a full page: five
  columns by six rows, 30 years per page, so a 30-year window fits one page. Panels are labelled
  by year alone (letters run out past 26). Retain trailing empty slots and labelled unavailable years. Shared
  `prepared_maps.draw_raster_panels` applies the compact spatial-panel style above, preserving
  native cells, geographic aspect, map overlays and unavailable-year notes. Annual pages set
  their five-column, 30-year grouping through the panel preset.
- Use absolute departures (mm, °C) over finite cells intersecting each displayed native frame across all sources and comparison years. With the default eight coloured classes and one white class, a pooled maximum of 557 mm/year gives nine 160 mm/year classes over ±720 mm/year. A maximum of 0.754 °C gives nine 0.2 °C classes over ±0.9 °C. Metadata keeps the raw maximum beside the displayed limits and class boundaries. Use a
  three-line key title naming the variable: `Precip.`/`Temp.`, `anomaly`, `(mm/year)`/`(°C)`.
  Precipitation uses the shared precipitation-anomaly palette (brown dry, teal wet); temperature uses
  `climate_maps.temp_crossing_freezing` as the shared cool-negative/warm-positive ramp. Class colours
  sample only `maps.anomaly_colormap_range` (0.08–0.92) of either colormap, so the darkest tones stay
  unused; calendars and SPI keep the full range. Missing cells use the shared map missing colour.
  With all finite departures zero, choose a display range covering at least ±1 in the relevant units and disclose the fallback;
  with none finite, omit the numerical key. Use concise journal-style captions naming the variable,
  units, dataset, displayed years, reference period and colour interpretation; mention missing estimates
  when present. Retain exact dates, per-cell reference support, completeness/infill, native support,
  counts and unavailable reasons in the figure metadata, including `methods_detail`.

### Standard time-series template

- The approved annual precipitation preview defines the standard for data time series and monthly cycles.
  `style.yml` → `charts.time_series` owns 0.65 pt solid lines, 0.9 pt markers, opacity 0.95
  (CHIRPS 0.8), and 1.5 pt fully opaque gray observations. `colors.yml` → `neutral` owns the
  time-series observation gray (`#777777`) and horizontal guide color (`#c7d1d8`).
  WF1 station evaluation is an approved exception: observed discharge retains blue dashed lines
  at the evaluation line width and blue markers.
- Horizontal major guides use 0.5 pt and opacity 0.55, behind the data. Retain all plot borders,
  axis labels and annual minor ticks. Label calendar-year axes `Year`; label density follows
  the canonical year-label rule; long projection records may use twenty-year labels. Annual precipitation units are `mm/year`.
- Use color, opacity and markers to distinguish sources. Dashed lines remain available for fitted
  trends, thresholds, 1:1 guides and other reference annotations, rather than source identity.
  Preserve ensemble trace opacity and uncertainty envelopes; synthetic serial years, month cycles,
  elapsed time and non-temporal diagnostics retain their scientifically appropriate axis labels.
- `Preset.time_series`, `fundamentals.time_series_style`, `time_series_grid`, `year_ticks` and
  `date_year_ticks` supply the Python template. The weather-generator adapter applies the same
  physical line weights and grid settings to its annual and monthly time-series products.
- Annual location overlays show every complete reporting year available independently for each source.
  Missing or incomplete years remain gaps, without partial-year totals or extrapolation.
  Pairwise agreement statistics continue to use matched periods; an overlay's extent is not its
  agreement sample size.
- Single-dataset temporal plots omit empty leading/trailing periods and retain internal gaps.
  Comparison plots retain their broader display range. Climate-index sheets share a y-axis unit title
  per compatible row and a `Year` title below each occupied column. Their year ticks follow the
  canonical year-label rule (`fundamentals.year_ticks`) with annual minor ticks on the bottom panel of
  each column; metrics whose values are all whole numbers (counts, whole-day durations) get integer ticks.
  A constant whole-number series spans its value ±1, so it never shows fractional ticks.
  Mixed-unit rows retain separate unit labels.

### Climate-index scopes and availability

WF0 no longer emits precipitation monthly-coverage figures, including location and legacy gauge plots.
Coverage and completeness tables remain available for analysis and figure preparation.

- Split annual and configured-season sheets into dry/wet spells, heavy rainfall, rainfall amount and
  frequency, temperature extremes, and heatwaves. Emit only scopes and indices with finite retained
  values; omit unavailable climate-index maps as well. Keep original definitions and numerical values.
- `INDEX_GROUPS` in `indicators/climate/definitions.py` owns membership. `figure_availability.json`
  records omitted metrics and emitted PNGs. `figure_captions.json` and the title inventories describe
  the available set, inside the workflow-owned `plots/indices/` directory.
- Climate-index spatial maps use the same padded basin frame as climatology and annual anomaly maps,
  clipped to the native raster's outer cell edges. The broader reference frame is a fallback when
  basin overlays are unavailable. Compute spatial indices on the full available native grid so the
  displayed padding has calculated values. Apply the basin-cell selection only to basin-average
  series and contributing-cell counts. Missing native-cell estimates remain gray.
- These thematic sheets replace the combined `annual_indices_ts` and `seasonal_indices_ts` exports.
  Earlier run outputs remain historical evidence; use the current render inventory when reviewing a
  new render rather than treating old unavailable sheets as current products.
- Export filenames retain dataset and location while shortening diagnostic tokens; thematic sheets use
  `<dataset>_<scope>_<period>_<location>.png`. The [naming profile](figure-naming.md) owns the mapping
  and migration; precise scientific support stays in captions and metadata.

### Complete wet-spell exceedance

The complete wet-spell exceedance product also uses the shared thin solid source line and soft
horizontal guides. Preserve its empirical step geometry, probability scale and complete-spell policy;
do not smooth or add interpolated values.
Dry-spell exceedance uses the same line/step/grid styling, retaining its logarithmic probability axis,
square plotting area and existing 0.002 display cutoff.
Both name their length axis, `Wet-spell length (days)` and `Dry-spell length (days)`, an exception to
unit-only axis titles because a bare `days` does not say what is counted; ticks are whole days and the
y axis reads `Exceedance Pr.`. The wet-spell title gives the analysed years.

### Rain-gauge comparisons

- Use the shared CST preset for coverage, annual totals, monthly climatology and daily agreement.
  Annual overlays use each source's complete reporting-year totals without fitted trends. Monthly climatology
  averages complete matched months; individual and joint daily coverage are shown separately.
- Monthly agreement panels state r and the paired-month count in the panel heading, never in a box
  inside the axes, where it hid points. Location titles read
  `[Monthly precipitation climatology] at [Place] — [datasets] ([start]–[end])`, without raw tokens.
- Retain zero amounts, common-day scatter masks, native-cell support and unavailable-period notes.
  Apply the standard time-series template. Captions carry station identity,
  contributing source names, common counts and interval attribution.

### WF1 forcing QA

- Use WF0 map, annual-series and monthly-climatology styles for precipitation, temperature and PET.
  Read actual model-grid forcing, mask to the model basin and use equal-weight cell means for temporal
  figures. Keep the `forcing_<variable>_<kind>.png` names. Identify the Wflow forcing and each variable's source from the plotted recipe in titles and captions, including the actual temperature and PET carriers. Use ERA5 blue for the QA series and the shared historical reference for map scales.
- Omit a forcing PNG when it has no eligible values. The workflow owns the plot directory and records omissions in the figure caption inventory. A map with finite cells and an unavailable historical scale still shows those cells with neutral hatching.
- Model-grid maps retain their footprint and basin mask, coordinate labels, palettes, overlays and
  gauge labels. WF0 source and WF1 forcing maps share
  `data/climate/historical/_engine/map_reference.json`. The selected source's outer cell edges define
  the reference frame; historical candidate cells intersecting it define pooled classes. Borrowed
  CHIRPS temperature/PET do not contribute.
- Native-grid climatology and model-grid forcing maps share the spatial-sheet frame, point key and adapted Positron background. Clip displayed native cells to the basin boundary and draw the background around them. Draw the background outside the model footprint on model-grid forcing maps. Show reporting points and discharge gauges on all three maps and rain gauges on precipitation only.
- Label both ends of the scale bar. Compute ticks and midpoint-latitude aspect from the map viewport. Use the reference frame when basin geometry is unavailable.
  Colours do not imply
  equal periods, eligibility or PET methods: state those differences in captions.
- Reference scales permit both extensions; keys show them per the spatial-map extension rule.
  Report strict under/over counts in captions only when nonzero, but always in map metadata. Include the upper boundary in the
  last class. Missing cells within the model are gray. With no finite
  historical scale, hatch finite cells neutrally and omit the numerical colourbar. Never infer a
  scale from model forcing or invent 0–1. Omit fine forcing-cell outlines. The offline fallback leaves the area outside the model white and
  unavailable within-basin summaries gray.
- Use WF0 start-year labels, completeness rules, Sen trends and monthly means with 10–90th percentile
  bands. Allow at most three missing days per month and fifteen per reporting year, even if WF0 was
  omitted. Temperature uses means; precipitation and PET use totals. Put model corrections and
  statistical caveats in separate captions, without plot footers.

### WF1 station hydrographs

- Keep five panels: daily discharge, annual means, seasonal cycle, daily observed–simulated scatter,
  and log flow duration. Mark scatter unavailable when observations are absent; omit linear flow duration.
  Use common type, frames, soft horizontal grids, short titles and an inside legend. Observations
  (named by `observations.river_discharge.label` when set, otherwise `Observed`) are
  blue/dashed at the evaluation line width; simulation thin Terracotta/solid. Vertical axes show discharge units alone; months use three
  letters; exceedance labels show percentages. Annual labels start at the preceding five-year grid
  mark, or ten-year mark for records over 35 years, with annual minor ticks.
- Put station identity, dates, support and methods in separate station captions, bounded by the
  plotting area's left/right edges in previews.
- Annual means require full calendar-year bounds, at most three missing days per month and fifteen
  total. Seasonal cycles average eligible monthly means equally across years; full months allow at
  most three missing days. Reindex daily dates so absent timestamps count as missing. Use finite,
  nonnegative discharge without infilling.
- With observations, summaries use paired valid dates; the daily panel retains available series for
  context. Scatter uses concurrent finite, nonnegative pairs, 1.3 pt points at alpha 0.4, and a dashed
  1:1 reference. Flow-duration positions are `rank / (n + 1)` over valid values. Omit zero from log
  without changing positions and report its frequency. The log range includes
  all positive values from both series, without percentile clipping. These rules do not replace
  performance-indicator methods.

### WF1 historical comparison

- One figure set per station, no duplicates: `_observation_paired` where the station has
  observations, otherwise `_simulated_common`.
- Forcing runs use the canonical dataset colours and markers (`dataset_styles`), labelled by
  upper-case source name (ERA5, CHIRPS); a lone run is black. Observations use the time-series
  observation gray, dashed at the evaluation line width: blue would collide with ERA5.
- Single standard chart canvas, inside legend only for two or more series, vertical axes in units
  alone (`m³/s`), no `Month` label, calendar-year hydrograph ticks. Flow-duration curves use a log
  discharge axis; zero flows keep their positions, are not drawn, and their share is captioned.
- Use the station display label and evaluation period in the title. Use the configured observation label in observation-paired captions. Record an omission in the caption inventory when there is no eligible support or when a log flow-duration curve has no positive flows.

### WF1 performance sheets

- Pair finite, nonnegative observed and simulated daily values after date alignment for scatter,
  counts and exported indicators. Monthly indicators compare means on those paired days;
  hydrograph completeness thresholds do not gate indicator rows. Undefined scores stay unavailable.
- Keep a separate table-only `performance_<loc>.png` at 180 × 76 mm. Metrics are rows;
  Daily, Monthly and Ideal are columns. Preserve supplied values from `performance_indicators.csv`.
  Keep squared Pearson correlation and sample counts in JSON metadata. Daily scatter belongs in
  hydrograph panel d. Use common type and a separate caption, without displayed title or footer.

### WF1 peaks and lows signatures

- Keep three panels, regular-weight inside letters with equal physical top-left offsets, a
  one-row daily-series legend above panel c, right-aligned (inside, it covered the record peaks),
  common type/frames/grids and borderless label backgrounds. The scatter's R² label sits under the
  panel letter, or in the lower-right corner when overestimated points occupy the upper left. Panel c shows the full simulation record, calendar-year ticks and pale gray bands
  over wet/dry calendar years. Wet years have mean simulated flow strictly above its 75th percentile;
  dry years strictly below its 25th. Use complete calendar years with the hydrograph completeness
  thresholds, independently of observed gaps. Preserve warm-up and observation-overlap selection.
- Frequency and daily axes use discharge units alone; scatter axes identify observed and simulated.
  Panel a uses blue observed and Terracotta simulated + symbols, 5 pt with 0.9 pt strokes and a local
  upper-right legend. Label the probability axis Return period (years), with ticks and vertical guides
  at 2, 5, 10 and 20 years. Preserve ranked empirical positions and annual-extreme calculations;
  no extreme-value distribution is fitted. Scatter retains translucent circles with dark edges.
  Put station, selected years, percentile threshold, methods and caveats in station captions.

### WF1 hydrological output summaries

- Default to two single-axis products per variable: basin-average annual series and seasonal cycle.
  Optional subbasin figures repeat both individually, never as panels. No displayed titles. Rebuild
  the basin native grid-cell mean from daily zonal means with fixed cell-count weights; a missing
  zone invalidates that day rather than changing spatial support.
- Apply first-year warm-up exclusion and calendar completeness to every variable. Eligible months
  allow three missing days; years need full bounds, all months eligible and at most fifteen missing
  days. Fluxes use monthly/annual totals, filling eligible missing days with that month's available-day
  mean. Rates and stores use means without infilling. Negative recharge remains physically valid.
- Seasonal cycles show equal-year monthly means and 10–90th percentile bands: interannual variation,
  not uncertainty of the mean. Annual series use Sen slopes per decade and WF0 trend treatment.
  Snow is native snowpack liquid-water depth in mm, a store rather than accumulated flux.
- Captions name quantity, support, period and encodings. Machine methods metadata retains support
  counts, completeness thresholds and exclusions.
- Both products use the standard templates (`prepared_charts.annual_series`, `monthly_cycle`): one
  simulated series is black without a key, annual axes read `mm/year` with trends in `mm decade⁻¹`,
  and captions and titles name the driving forcing recipe (e.g. `forced by ERA5`).
- The observed water-balance (Budyko) diagram sits in the same `plots/` as
  `budyko_observed_runoff_coefficient_stations.png`, drawn by the evaluation rule. Water and energy
  limits are muted reference lines (dashed, dotted) at the reference width; the y-range leaves
  headroom above Q/P = 1 for the key; station labels use display names on the shared label box.

### Cross-workflow and WF0 forms

| Figure type | Treatment |
|---|---|
| Historical/forcing maps | Basin-focused bounds with spatial-map padding. |
| Map coordinates | Degrees in axis titles; signed numeric ticks, no N/S/E/W. |
| Annual series | Trend line and slope on each applicable series; unit-only y-axis. |
| WF2 annual overview | No legend; caption explains member traces, medians and ranges. |
| WF2 trajectories | Model median/range, distinct historical trace, inside stacked scenario legend. |
| WF2 handover | Dashed at historical–scenario handover, 2014.5, not current year. |
| WF2 seasonal grids | 2 × 2 seasons; model points, median tick, IQR band; unit-only y-axis; no legend. |
| WF2 seasonal cycle | Median lines; shade historical range only; one-row legend above axes. |
| WF2 dry periods | Hatch precipitation %/ratio panels or months retaining at most half the models. |
| Monthly climatology | Inside stacked legend in less crowded upper corner. |
| Cumulative timing | Months above; reporting-day numbers below; `Cumulative precipitation (%)`; range/box opacity 0.8, opaque numeric annotations. |
| Timing boxes | Enlarged unfilled horizontal boxes, thin outlines, no mean dot. |
| Drought events | Dataset colours; legend distinguishes `Complete` and `Truncated`; each panel titles its y axis `Accumulated SPI deficit`; whole-month duration ticks. |
| Truncated events | Dense diagonal hatch with thin strokes, not dashed outlines. |
| Spell exceedance | Square plotting area; `Exceedance Pr. (log)` y-axis; compact padded canvas. |
| Autocorrelation | Dark point edges and approximately 95% limits, qualified in caption. Identical limits (equal pair counts) draw one neutral gray band with a gray key swatch, an exception to per-series band keys. |
| Trend intervals | Thick horizontal intervals/caps, close rows, no dataset row labels. |
| Seasonal P–T | Square panels; `Temperature anomaly (°C)` / `Precipitation anomaly (%)`; legend in a corner of panel a that covers no marker (judged by marker extent), lower corners included; when every corner would hide a point, one row above the panels instead (exception to the inside-legend default). |
| Trend sensitivity | Slope points and confidence bars for each eligible start year; declared only with at least five start years (`SENSITIVITY_MIN_STARTS`); caption names datasets and years. |

- Trend-sensitivity panels use sparse calendar-aligned integer labels, minor ticks at other eligible
  start years, a shared start-year extent and the fixed end year in the x-axis title. Retain every
  slope and interval regardless of label density.

### WF2 seasonal and monthly products

- Seasonal grids for temperature change, precipitation % change and precipitation totals are 2 × 2
  DJF/MAM/JJA/SON panels, without an annual panel. Change clouds and sign agreement retain Annual.
  Each model is a point, median a thick tick, and prepared IQR a pale band where at least ten models
  contribute. No whiskers. Use single-line scenario labels. If another scenario reaches ten models,
  omit scenarios below ten and name them in the caption.
- Grid y-axis titles show units alone. Put model counts and periods in captions. Use round 1-2-5
  ticks, at most eight labels, ending one step beyond data. Change grids share a y-axis across seasons.
  Seasonal totals (mm per season) use a separate axis per season, with each model's reference-period
  Historical total left of a divider. Precipitation panel titles give reference amounts: the ensemble
  median monthly climatology summed over the season, e.g. `b) MAM · ref. ≈16 mm`.
- Variability grids show detrended temperature SD, precipitation SD as seasonal totals and
  precipitation CV (%) per model, with Historical groups like seasonal-values grids. Keep per-model
  future/reference ratios in analysis tables. Sign agreement has Annual plus four seasons, not months.
- Change strips and monthly-change figures show a flat gray zero-centred band: the 90% range of mean
  change attributable to year-to-year variability in historical runs (`noise_halfwidth`), computed
  from each member's detrended reference SD and then median across models. Use one band per season
  panel or month. Omit it in mostly dry periods and seasonal-values/variability grids.
- Monthly changes remain box plots: tinted IQR, coloured edge, dark median and light uncapped whiskers
  over the inter-model range, on a stepped full-width-month variability band. Wrap scenarios in two
  columns with shared 1-2-5 limits, unit-only y-axis and horizontal month labels. Omit below-ten-model
  scenarios as above; caption their names and counts. Keep climatology and changes separate.

### WF2 annual and variability products

- The historical cycle, warming levels and spread partition label their panels `a) Temp.` and `b) Precip.`. The historical cycle uses three-letter months and unit-only vertical axes. Warming levels identify the local analysis reference on the vertical axes and the global warming baseline on the horizontal axes.
- The spread partition uses stacked bars with windows on the vertical axes, model and scenario counts, and the pooled member SD with units where available.

- WF2 figures cover precipitation and temperature only. Calculated PET, dew point and 10 m wind are
  reported in the analysis tables and record, not drawn; PET does not enter the
  temperature–precipitation cloud.
- Annual-overview median lines use 1.0 pt; trajectory medians 1.5 pt. Do not smooth annual values or
  bridge missing-year gaps.
- Show temperature SD, precipitation SD and precipitation CV variability in separate figures, with
  change-strip points/median/band and a ratio-1 reference line. This is descriptive model spread;
  retain numerical sampling benchmarks separately, without significance fills in these figures.
- The annual member-ratio comparison combines all three indicators. Boxes, medians and capped ranges
  summarize model ratios after geometric averaging within each model, with equal model weight. Faint
  member points show individuals without changing summary weights.

### WF2 change clouds, agreement and coverage

- Default GCM diagnostics also include annual model-row/scenario-column spatial matrices and
  monthly spatial sheets. Basin-average monthly changes use the existing box plots; individual
  `cmip6_delta_monthly_*.png` curve sheets are retired and no longer produced.
  Maps summarize available paired members by cell-wise median within each model/scenario. Preserve
  native source grids, including nonuniform Gaussian latitude spacing; clip display at the basin
  outline without resampling. Captions disclose complete-month masks, dry thresholds and member counts.
  Small ensembles remain visible in these diagnostics. Existing ensemble-summary eligibility stays unchanged.
  Omit every native-grid change map (annual pages and monthly sheets) when the median model has fewer
  than `MIN_MAP_CELLS` (4, `gcm_diagnostic_figures.py`) native cells whose drawn boxes overlap the
  basin: a few blocks read as structure they do not carry. `figure_captions.md` lists the omission
  under Not produced for each window, with the median count and the threshold.
- The model-agreement map (`cmip6_<var>_annual_agreement_map_basin.png`) is drawn for every basin,
  before and independently of that gate: one figure per window and variable, one panel per scenario
  wrapped in two columns as the combined-periods cloud (2 × 2 for four scenarios; 190 mm wide, the
  canvas narrowing only to keep each map at most 70 mm tall), with the native maps' frame, overlays,
  basin clipping and colourbar placement. It is the stated exception to native grids: each model's
  member-median annual field is remapped by spherical overlap area onto a 1° latitude–longitude grid
  with whole-degree edges covering the frame (AR6's CMIP6 ensemble-map grid; never finer). A model
  contributes to a cell its finite native cells cover by at least `MIN_CELL_COVER` (50%); a cell needs
  `MIN_AGREEMENT_MODELS` (3) contributors, otherwise it is the family's grey. Colour is the
  multi-model median on the IPCC AR6 WGI diverging maps, `prec_div` (brown drier, teal wetter) and
  `temp_div` (blue cooler, red warmer), from github.com/IPCC-WG1/colormaps (`colors.yml` →
  `ipcc_ar6_diverging`, the 21-class blocks as anchors, sampled at class centres on a range symmetric
  about zero). Classes are discrete with zero on a boundary; when every drawable value of a figure has
  one sign, the scale covers only that half from zero, otherwise it is symmetric. Thin dark diagonal
  lines over a wider white line (a plain dark line is lost on the darkest teal and blue) mark low model
  agreement: fewer than `ROBUST_SIGN_FRACTION` (80%) share the median's sign, using the sign-agreement
  table's convention (AR6 approach B). The key below the panels wraps to fit narrow canvases while preserving map size. It uses AR6 wording, "Colour: high
  model agreement (≥80% of models agree on the sign of change)" and "Diagonal lines: low model
  agreement (<80%)", plus the grey when shown. A scenario with no drawable cell over
  the basin is grey and titled unavailable; a figure with none is listed under Not produced.
- Native-grid temperature and precipitation change maps use IPCC AR6 `temp_div` and `prec_div` from `ipcc_ar6_diverging`.
  Adapt these ramps to signed change values with a common symmetric scale and a visible zero tick.
  Scenario-comparison figures retain IPCC scenario colors.

- Change clouds have square plotting areas and circular, slightly transparent, dark-edged points for
  every scenario. Colour distinguishes scenarios; stack the inset legend in the clearer upper corner.
  The annual cloud draws whole points at 0.8 opacity; the seasonal and combined clouds make only the
  faces translucent (`FACE_ALPHA` 0.75) and keep edges and numerals opaque, so dense clusters show
  through without losing outlines.
  Each filled point carries its model's number (5 pt; white or ink by blended fill luminance on the
  annual cloud, by the higher contrast ratio on the translucent faces), stable
  across windows and clouds: models are numbered in case-insensitive `source_id` order, as in the
  coverage figure. A `Models` key beside the plotting area lists every number; it wraps into further
  columns, widening the key column, rather than dropping models. The key column (its legend, then the
  model key) starts level with the top of the first panel. The layout is settled on the drawn panels
  and then frozen before the key and the combined cloud's arrows are placed, so what was measured is
  what is saved, with or without a caption or title band. The key takes the fewest 30 mm columns that
  hold the models, but never so many that a plotting area falls below `MIN_PANEL_MM` (45 mm, with
  `PANEL_LABELS_MM` 15 mm beside it for tick labels and the axis title): two key columns at mid width,
  two beside two panel columns and four beside one at full width. Where the model rows would then
  run past the key's bottom, the canvas grows taller by the shortfall; figures that fit keep their
  standard canvas. In all three clouds, square panels narrower than their slot sit at its top, level
  with the key, leaving any spare height below. The
  annual cloud uses the mid width
  (140 mm × 110 mm) with the key at the right, leaving a plotting area of about 92 mm square, and draws
  the gray zero-centred variability box from the annual `noise_halfwidth` of both variables (median
  across shown scenarios), omitted when either value is missing or precipitation is mostly dry.
- The seasonal cloud is one figure per window: 2 × 2 DJF/MAM/JJA/SON panels at full width (180 ×
  140 mm) with shared limits, each season's own variability box, numbered points and a right-hand
  column holding the scenario legend above the model key.
- The combined-periods cloud has one panel per scenario, wrapped in two columns at full width with
  shared limits, and the period key and model key in a right-hand column. An arrow takes each model
  through its windows: the earliest an open circle, any intermediate windows small dots and the latest
  a filled, numbered point (exception to filled points). A model without the latest window is
  numbered at its latest available one, drawn at the numbered size in that window's own style (an
  open circle with an ink numeral, or a filled edgeless dot), and the caption says so only then.
  Segments stop at the marker edges and carry
  the faces' opacity; one small head, on the last step only, points into the latest window, and the
  period key shows it. A step between overlapping markers is left out, and a step too short for the
  head is drawn without it.
  Spatial matrix column headers use the SSP display labels (`projection_figures.scenario_label`).
  Axes read `Mean precipitation change (%)` and `Mean temperature change (°C)`; captions state periods.
- Robustness matrices (`sign-agreement.png`) have temperature and precipitation percentage-change
  panels, cells about 7 × 3.6 mm, and horizontal two-line SSP labels (SSP1 over 2.6). Rows are Annual
  and seasons. Panel titles use 6 pt; ticks, signs and legend use 5 pt, an exception to 7/6 pt. Each
  cell shows the `robustness` class from `sign_agreement.csv` (thresholds
  `ROBUST_EXCEED_FRACTION` 0.66 and `ROBUST_SIGN_FRACTION` 0.80 in `projection_analysis.py`):
  robust signal saturated blue/red with a white median sign; no robust signal, models agree on sign
  in the paler 80–90% tint with a dark sign; conflicting signals white with gray cross-hatching; no
  change or no robust signal neutral gray without a sign. Legend labels use this IPCC AR6 WGI Atlas
  wording while the CSV keeps its tokens (`robust`, `agreed_sign`, `conflicting`,
  `no_robust_change`). The legend is a 2 × 2 grid read row-wise in that order, falling back to one
  column only where two would run past a narrow canvas; the conflicting swatch has a thin
  hatch-coloured edge. Hatch precipitation cells retaining at most half the scenario's models
  (`Excluded (too few models)`; this dry rule takes precedence) and cells with no class, omitting the
  sign. A cell without a class gives its reason from its row, in the same words in the legend and the
  caption: `Excluded (no model change)` when no model has a change (`n` 0), `Excluded (too few models
  with a variability estimate)` when models have one but at most half of them a variability half-width
  (`n_variability` ≤ `n` / 2, the analysis majority rule). Counts and shares
  stay in the table. Robustness is neither probability nor significance; the caption gives the class
  definitions, the AR6 approach C names and the split of its no change or no robust signal class by
  the approach B 80% sign criterion.
- Coverage is a compact one-line-per-model table with model, family, a combined `Institution, country` field and
  historical-reference column, on alternating pale rows. Filled tiles mark loaded members; print a
  count only above one. Empty cells mean none. Deduplicate loaded historical reference series. Omit
  models with no loaded member and count them in the caption. A dash denotes unknown family; cite the
  family mapping and its provisional/unknown marks.

## Scientific interpretation and methodological review

- Name what each point represents: member, model, scenario summary or observation. Keep paired
  variables from the same model, scenario and analysis window. Distinguish within-model member
  variation from between-model spread.
- Reduce members within models before equal-model summaries. Additional members must not raise a
  model's weight. Keep geometric member reduction for variability ratios. Individual member points
  can accompany model boxes when their meanings are explicit.
- Ranges and IQR boxes describe spread, not confidence intervals. Members of one model are dependent;
  shared ancestry can limit independence among models.
- Match reference/future aggregations for changes. Monthly changes use each month's reference, not
  an annual value. A historical change box is zero by construction: use a zero line and a separate
  absolute-climatology companion.
- Temperature variability uses SD; Celsius CV depends on an arbitrary zero. Precipitation SD is
  absolute and CV relative variability. Name aggregation and dry-mean exclusions. The current
  calculations use detrended period mean rates for precipitation SD and detrended period totals
  divided by their original mean for CV; do not imply an SD/CV/mean identity. Unifying these methods
  would change numerical meaning, not style.
- Drought-event legends use coloured dots for datasets, a line for complete events and a hatched
  sample for truncated events. The hatch is eight diagonal strokes with 0.5 pt linewidth. Timing
  boxes are 0.12 high in cumulative-fraction coordinates, with about 0.6 pt outlines/whiskers.
- Autocorrelation limits use the pointwise approximation ±1.96 / sqrt(pairs at lag). Label them
  95% confidence limits and explain the approximation and limits in captions. Bartlett or other
  serial-correlation-aware limits need a separate methodological decision.

## Captions

- Store captions with their figure products in the relevant `figure_captions.md`. Write for reports:
  name variables, encoding, statistical meaning, source support, missing values and material caveats.
  Keep internal rules and gates out. Move plot footers into captions, left-aligned with plotting area,
  slightly smaller than axis text and gray.
- Geographic map captions (`shared/map_frames.map_caption`) are one sentence naming quantity/units,
  grid/period where applicable, and the product credit from `map_frames.SOURCE_CREDITS`. Add a sentence
  only for material map-specific facts: off-scale values, missing scale/cells, source-grid PET method,
  auxiliary field or classes omitted from the key. Keys/overlays explain the rest; metadata retains
  support counts, thresholds and provenance.
- WF2 captions (`projections/projection_captions.py`) are concise journal legends: quantity/units,
  periods and encoding the key does not explain, in one to three short sentences. Report counts,
  omitted scenarios/models, shifted/joined windows, hatched dry periods and variability bands when
  relevant. `SUITE_NOTE` states suite-wide methods and caveats once at the head of `figure_captions.md`;
  derivation recipes stay in the analysis record.
- Span captions across all plotting columns. In captioned exports, add a band below the figure without
  resizing its plotting area. Keep font proportions stable. Set `savefig.dpi` before
  `plotting.fundamentals.add_caption(fig, text)`; it freezes drawn axes/decorations, adds the measured
  band and restores original DPI. Do not relayout or resize afterwards; wording and metadata remain
  workflow-owned.
  Caption measurement runs layout without painting the ordinary canvas; final export paints the completed
  figure.
- Wrap embedded text to measured axes width with the existing note font. Leave 3 mm below the
  caption and 3 mm to the original canvas bottom. Tight-cropped maps keep their geometry and 2 mm
  export border; do not resize maps to fit captions.

## Interactive review process

- Preserve baseline exports and data provenance. Compare at the same physical size and resolution,
  including captions and actual files at intended publication size. If a shared helper changes,
  inspect all affected figure families. The
  [validation ladder](../../../dev/reference/dev-validation.md) owns checks.
- Render retained inputs through the supported entry point:

```powershell
pixi run python scripts/render_figures.py <family> --project <run> --out <dir>
pixi run python scripts/render_figures.py --list
```

- Each family uses its workflow renderer. Add a missing family to this entry point. For WF2 runs whose
  source config later narrowed its scenarios, repeat `--scenario` for each retained SSP needed in a
  comparison. Use [task scratch](../../../dev/reference/dev-repository-layout.md#task-temporary-material)
  for temporary review files.

## Implementation entry points

- The [plotting README](../README.md) covers prepared drawing and explicit-figure export.
  Workflow adapters own calculations, captions, filenames and output records.
- [`shared/plot_preset.py`](../../shared/plot_preset.py) builds appearance tokens from
  [`style.yml`](../../../config/plotting/style.yml) and
  [`colors.yml`](../../../config/plotting/colors.yml). [`prepared_maps.py`](../prepared_maps.py)
  draws adapter-supplied maps. `shared/map_frames.py` prepares frames/overlays;
  `climate_analysis/diagnostic_maps.py` prepares climate fields; `shared/plot_spatial_maps.py`
  prepares spatial keys and locator basemaps.
- WF0 artists/captions live in `climate_analysis/diagnostic_figures.py` and
  `diagnostic_captions.py`; WF2 artists in `projections/projection_suite_figures.py`.
  `scripts/render_figures.py` renders finished runs; its retained-map reader verifies artifact
  integrity, not equivalence with current code.

### Presets

- Use the [plotting README](../README.md#prepared-drawing-presets-and-export) for `use_preset`,
  `NEUTRAL`, `CST_PRESET` and export scope. Enter `use_preset(CST_PRESET)` for every new CST render
  path and keep it active through final export. The core does not load CST YAML.

### Prepared annual and monthly charts

- Use the [prepared drawing guide](../README.md#prepared-drawing-presets-and-export) for `AnnualLine`,
  `TrendSegment`, `MonthlyBand` and drawing ownership. WF0 keeps compatible `View` wrappers; WF1
  forcing and basin/subbasin summaries prepare records directly. Adapters retain scientific
  preparation, captions and filenames.
