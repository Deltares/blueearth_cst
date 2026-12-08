"""Render retained CSV/NetCDF products and one recoverable caption inventory."""

import json
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from blueearth_cst.climate_analysis import diagnostic_figures as artists
from blueearth_cst.climate_analysis.diagnostic_captions import (
    caption,
    caption_details,
    pt_temperature_label,
    title,
)
from blueearth_cst.climate_analysis.diagnostic_outputs import (
    FORMS,
    sensitivity_omission,
)
from blueearth_cst.climate_analysis.diagnostic_settings import carries_temp
from blueearth_cst.climate_analysis.diagnostic_tables import table_renames, write_json
from blueearth_cst.climate_analysis.diagnostics import (
    monthly_reference_diagnostics,
    sen_trend,
)
from blueearth_cst.climate_analysis.figure_naming import figure_filename
from blueearth_cst.climate_analysis.table_files import FILE_OF, relative_path, split
from blueearth_cst.plotting.export import export_figure
from blueearth_cst.plotting.figure_titles import write_figure_titles
from blueearth_cst.plotting.fundamentals import new_fig
from blueearth_cst.plotting.positron import outside_raster
from blueearth_cst.plotting.prepared_maps import RasterMap, draw_raster_map
from blueearth_cst.plotting.preset import use_preset
from blueearth_cst.shared.forcing_labels import dataset_name, variable_label
from blueearth_cst.shared.layout_paths import MAP_REFERENCE_PATH
from blueearth_cst.shared.map_frames import (
    basin_frame,
    map_caption,
    overlay_features,
)
from blueearth_cst.shared.map_reference import (
    drawing_frame,
    drawing_scale,
    field_edges,
    frame_intersection,
    load_reference,
    reference_arguments,
    validate_fields,
)
from blueearth_cst.shared.plot_preset import CST_PRESET
from blueearth_cst.shared.snake_utils import listed, log_row, plural


def load_map_overlays(overlays):
    """Load existing offline GeoJSON features in the adapter, never the core."""
    return overlay_features(
        {
            key: json.loads(Path(path).read_text(encoding="utf-8"))["features"]
            for key, path in (overlays or {}).items()
            if Path(path).is_file()
        }
    )


#: Caption leads of the historical climate maps, with their display units.
MAP_QUANTITIES = {
    "precip": "Mean annual precipitation (mm/year)",
    "temp": "Mean annual temperature (°C)",
    "pet": "Mean annual potential evapotranspiration (PET, mm/year)",
}
#: Native cells in the drawn frame at or below which a climatology caption
#: says each colour block is one grid cell.
FEW_CELLS_NOTE_MAX = 12


def source_sheet_context(geoms_dir, observations=None):
    """Prepare the basin frame, gauge layers and cached background for source maps."""
    from blueearth_cst.shared.plot_spatial_maps import forcing_sheet_context

    with use_preset(CST_PRESET):
        return forcing_sheet_context(geoms_dir, observations)


def native_spacing(field) -> str | None:
    """The field's native grid spacing as caption text, or None when unstated."""
    steps = []
    for name in ("latitude_resolution", "longitude_resolution"):
        value = field.attrs.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
            return None
        if not np.isfinite(value) or value <= 0:
            return None
        steps.append(float(value))
    latitude, longitude = steps
    if np.isclose(latitude, longitude):
        return f"{latitude:g}°"
    return f"{longitude:g}° longitude × {latitude:g}° latitude"


def climatology_map_caption_parts(
    variable: str,
    period: tuple[int, int] | list[int],
    spacing: str | None,
    displayed_cells: int,
    notes: list[str],
    grid_dataset: str | None = None,
) -> tuple[str, list[str]]:
    """Lead and notes of a WF0 climatology map caption, for ``map_caption``.

    The lead names quantity, units, period and native grid spacing (omitted
    when unknown); a frame showing few native cells adds that each colour
    block is one cell. ``grid_dataset`` names the grid a borrowed field was
    regridded to ("the 0.1° E-OBS grid"), which is then not called native.
    """
    if grid_dataset:
        spaced = f"{spacing} " if spacing else ""
        grid = f"the {spaced}{grid_dataset} grid"
    else:
        grid = f"the native {spacing} grid" if spacing else "the native source grid"
    lead = f"{MAP_QUANTITIES[variable]} for {period[0]}–{period[1]} on {grid}"
    if 0 < displayed_cells <= FEW_CELLS_NOTE_MAX:
        notes = [*notes, "Each colour block is one grid cell"]
    return lead, notes


def prepared_map(
    field,
    counts,
    reference,
    variable,
    overlays,
    *,
    inside=None,
    cell_edges=True,
    sheet_frame=None,
    sheet_background=None,
    omit_empty=False,
    basin_geometry=None,
):
    """Draw basin-focused native fields with the declared historical color scale."""
    field = field.transpose("latitude", "longitude")
    counts = counts.transpose("latitude", "longitude")
    mask = None
    if inside is not None:
        field, inside = xr.align(field, inside, join="exact")
        mask = inside.transpose("latitude", "longitude").values
    x, y = field_edges(field)
    frame = drawing_frame(reference)
    if sheet_frame is not None:
        frame = sheet_frame
    elif overlays.get("basins"):
        import geopandas as gpd

        frame = basin_frame(
            gpd.GeoDataFrame.from_features(overlays["basins"], crs="EPSG:4326"),
            # Native source grids fill the view; masked model grids keep the
            # padding, which reads as outside the model.
            within=(x.min(), x.max(), y.min(), y.max()) if mask is None else None,
        )
    support = frame_intersection(field, frame.extent)
    clip_path = None
    if basin_geometry is not None:
        import shapely
        from matplotlib.path import Path as PlotPath
        from shapely.geometry.polygon import orient
        from shapely.plotting import patch_from_polygon

        # Count native cells with positive area inside the basin.
        rows, columns = np.nonzero(support)
        cells = shapely.box(
            x[columns],
            np.minimum(y[rows], y[rows + 1]),
            x[columns + 1],
            np.maximum(y[rows], y[rows + 1]),
        )
        support[rows, columns] = shapely.intersects(
            basin_geometry, cells
        ) & ~shapely.touches(basin_geometry, cells)
        clip_path = PlotPath.make_compound_path(
            *(
                patch_from_polygon(orient(part)).get_path()
                for part in shapely.get_parts(basin_geometry)
            )
        )
    if mask is not None:
        support &= mask
    if clip_path is not None:
        mask = support
    finite = support & np.isfinite(field.values)
    scale = reference["variables"][variable]
    boundaries = scale["boundaries"]
    below = int((finite & (field.values < boundaries[0])).sum()) if boundaries else 0
    above = int((finite & (field.values > boundaries[-1])).sum()) if boundaries else 0
    positive = counts.values[finite]
    eligible = [int(positive.min()), int(positive.max())] if positive.size else None
    label = {"precip": "Precip.", "temp": "Temp.", "pet": "PET"}[variable]
    drawn_scale = drawing_scale(reference, variable)
    # Climate display rules (plotting/docs/cst-style.md): reference units, a tick on
    # every class boundary and both extension sides permitted.
    if (
        drawn_scale.units not in {"degC", "mm/year"}
        or drawn_scale.extend != "both"
        or list(drawn_scale.ticks) != list(drawn_scale.boundaries)
    ):
        raise ValueError(f"{variable}: historical reference scale breaks climate rules")
    fig = None
    if not omit_empty or finite.any():
        raster = RasterMap(field.values, x, y, inside=mask, cell_edges=cell_edges)
        fig = draw_raster_map(
            raster,
            frame,
            drawn_scale,
            overlays,
            spatial_keys=sheet_frame is not None,
            scale_bar_end_labels=sheet_frame is not None,
            background=(
                sheet_background
                if clip_path is not None
                else outside_raster(sheet_background, frame.extent, raster)
            ),
            raster_clip=clip_path,
            colorbar_title=f"{label}\n{'(°C)' if variable == 'temp' else '(mm/year)'}",
        )
    info = {
        "reference_id": reference["reference_id"],
        "reference_path": MAP_REFERENCE_PATH,
        "frame": reference["frame"],
        "display_frame": {
            "extent": list(frame.extent),
            "longitude_ticks": list(frame.longitude_ticks),
            "latitude_ticks": list(frame.latitude_ticks),
            "aspect": frame.aspect,
            "crs": "EPSG:4326",
        },
        "historical_reference": scale,
        "reference_completeness": reference["identity"]["completeness"],
        "displayed_cells": int(support.sum()),
        "finite_cells": int(finite.sum()),
        "unavailable_cells": int((support & ~np.isfinite(field.values)).sum()),
        "eligible_year_counts": eligible,
        "strict_under_cells": below,
        "strict_over_cells": above,
        "scale_status": scale["status"],
    }
    # Caption notes (map_frames.map_caption), only when they apply; support
    # counts, periods and thresholds stay in ``info``.
    notes = []
    if not boundaries:
        notes.append(
            f"No historical colour scale is available ({scale['reason']}); "
            "cells with values are hatched"
        )
    elif below or above:
        notes.append(f"{below} cells fall below and {above} above the colour scale")
    if not info["displayed_cells"]:
        notes.append("No source cells intersect the map")
    return fig, info, notes


def _monthly_anomalies(root):
    """A store's monthly anomalies, from either table layout."""
    current = root / relative_path("monthly")
    if current.is_file():
        return split("monthly_values", pd.read_csv(current)).anomaly.to_numpy()
    return pd.read_csv(root / "tables" / "monthly_values.csv").anomaly.to_numpy()


def load_result(root, source, *, table_dir=None, table_paths=None):
    """Restore artist inputs from explicit plot-ready tables, never raw climate."""
    folder = Path(table_dir) if table_dir is not None else Path(root) / "tables"
    metadata = json.loads(
        (Path(root) / "_engine" / "diagnostics.json").read_text(encoding="utf-8")
    )
    renames = table_renames(metadata["schema_version"])
    files = {}

    def legacy(name):
        # Schema 1-2 wrote one file per table: a store's tables/, or a
        # comparison's tables/basin-average/ and _engine/basin-average/.
        for candidate in (
            folder / f"{name}.csv",
            Path(root) / "tables/basin-average" / f"{name}.csv",
            Path(root) / "_engine/basin-average" / f"{name}.csv",
        ):
            if candidate.is_file():
                return pd.read_csv(candidate)
        raise FileNotFoundError(f"retained WF0 table {name} is missing under {root}")

    def read(name):
        if metadata["schema_version"] < 3:
            frame = legacy(name)
        else:
            key = FILE_OF[name]
            path = (
                table_paths[key]
                if table_paths is not None
                else Path(root) / relative_path(key)
            )
            if path not in files:
                files[path] = pd.read_csv(path)
            frame = split(name, files[path])
        frame = frame.rename(columns=renames)
        return frame[frame.source == source].drop(
            columns=["source", "period_start", "period_end"]
        )

    coverage = read("coverage").pivot(
        index="calendar_month", columns="reporting_year", values="class"
    )
    monthly = read("monthly_values")
    anomaly = monthly.pivot(
        index="calendar_month", columns="reporting_year", values="anomaly"
    )
    indices = read("annual_indices").set_index("reporting_year")
    spi = read("spi")
    spi.date = pd.to_datetime(spi.date)
    checks = read("spi_fit_checks")
    events = read("drought_events")
    events.start = pd.to_datetime(events.start)
    events.end = pd.to_datetime(events.end)
    trends = read("trends").set_index("indicator")
    sensitivity = read("trend_sensitivity")
    temp = read("temp_climatology").set_index("calendar_month")
    pt = read("pt_anomalies")
    spells = read("dry_spell_exceedance")
    valid = read("valid_years")
    reference = tuple(
        metadata["settings"]["reference_period"][k] for k in ("start", "end")
    )
    _, reference_support = monthly_reference_diagnostics(monthly, reference)
    trend_records = trends.to_dict(orient="index")
    # These plots also show trends for indicators absent from the retained trend table.
    for indicator in ("Rx5day", "sdii"):
        if indicator not in trend_records:
            trend_records[indicator] = sen_trend(indices[indicator])
    return {
        "coverage": coverage,
        "valid": valid.loc[valid.valid_precip, "reporting_year"].to_numpy(),
        "clim": read("precip_climatology").set_index("calendar_month"),
        "tclim": temp if not temp.empty else None,
        "timing": read("rainfall_timing")
        .pivot(index="reporting_year", columns="fraction", values="day")
        .reindex(columns=[0.25, 0.5, 0.75]),
        "anomaly": anomaly,
        "anomaly_reference_support": reference_support,
        "spi": {k: spi[spi.scale == k].set_index("date").value for k in (3, 6, 12)},
        "spi_dist": metadata["settings"]["spi_distribution"],
        "spi_checks": {
            k: checks[checks.scale == k].set_index("calendar_month") for k in (3, 6, 12)
        },
        "drought": {k: events[events.scale == k] for k in (3, 12)},
        "extremes": indices.rename(columns={"sdii": "SDII", "wet_days": "Wet days"}),
        "spells": spells.set_index("length_days").probability,
        "n_spells": len(read("dry_spells")),
        "acf": read("anomaly_acf").set_index("lag_months"),
        "annual": indices,
        "trends": trend_records,
        "sensitivity": {
            k: sensitivity[sensitivity.indicator == k]
            .set_index("start_year")
            .drop(columns="indicator")
            for k in ("total", "Rx1day")
        },
        "pt": pt if not pt.empty else None,
        "t_source": pt.temperature_source.iloc[0] if not pt.empty else None,
    }


def _recorded_label(metadata: dict, source: str) -> str:
    """A recipe label the compute step recorded, else the dataset's display name."""
    recorded = metadata.get("source_labels", {}).get(source)
    return recorded if recorded and recorded != source.upper() else dataset_name(source)


def recorded_recipes(metadata: dict) -> dict[str, dict]:
    """Each source's recorded forcing recipe; comparisons nest lineage one level deeper."""
    recipes = {}
    for source, record in metadata.get("lineage", {}).items():
        if isinstance(record, dict):
            record = record.get(source, record)
        if isinstance(record, dict) and record.get("forcing_recipe"):
            recipes[source] = record["forcing_recipe"]
    return recipes


def temperature_labels(metadata: dict, sources) -> dict[str, str]:
    """The dataset behind each source's temperature (``ERA5 (on E-OBS grid)``)."""
    recipes = recorded_recipes(metadata)
    return {s: variable_label(s, "temp", recipes.get(s)) for s in sources}


def _labels_for(form: str, view, sources, recipes: dict) -> list[str]:
    """Title source names: temperature and PET forms name their own dataset.

    The P–T scatter names its precipitation sources, then the temperature
    dataset when that is not simply the one source already named.
    """
    if form in {"temperature", "map-temp"}:
        return [view.temp_label(s) for s in sources]
    if form == "map-pet":
        return [variable_label(s, "pet", recipes.get(s)) for s in sources]
    names = [view.labels[s] for s in sources]
    temperature = pt_temperature_label(view) if form == "pt" else None
    if temperature and names != [temperature]:
        return [f"{', '.join(names)}; {temperature} temperature"]
    return names


def _reported_by_comparison(settings, sources) -> bool:
    """Whether the comparison rule states this source's omission for every source.

    The trend-sensitivity omission is a property of the PERIOD: with a
    comparison over the same period, the per-source rows repeated the
    comparison's row once per source.
    """
    if len(sources) != 1 or not settings.get("compared"):
        return False
    return sensitivity_omission(settings, comparison=True) == sensitivity_omission(
        settings
    )


def render(
    paths,
    settings,
    m0,
    sources,
    pooled_roots,
    overlays=None,
    scope="basin_avg",
    *,
    map_reference=None,
    map_reference_params=None,
    annotation="none",
    reference_record=None,
    sheet=None,
):
    """Export selected PNG annotations and independent JSON/Markdown inventories.

    ``reference_record`` replaces ``map_reference``/``map_reference_params`` for a
    re-render of retained products (``diagnostic_rerender``): the caller has
    checked its integrity, and current-byte identity drift is expected there.
    Figures and inventories go under ``paths["render_root"]`` when present.
    """
    root = Path(paths["root"])
    out_root = Path(paths.get("render_root", root))
    previous_path = Path(paths["render"]["captions_json"])
    previous = (
        json.loads(previous_path.read_text(encoding="utf-8"))["figures"]
        if previous_path.is_file()
        else {}
    )
    has_maps = any(form.startswith("map-") for form in paths["figures"])
    arguments = (
        reference_arguments(map_reference_params)
        if map_reference_params is not None
        else None
    )
    reference = None
    retained = None

    # Check the inputs once, then render the loaded snapshot. Exporting another
    # PNG does not require rereading climate inputs or qualifying the environment.
    if reference_record is not None:
        reference = reference_record
        arguments = {"completeness": reference["identity"]["completeness"]}
    elif arguments is not None:
        reference = load_reference(map_reference, **arguments)
    elif has_maps:
        raise ValueError("Source maps require the declared historical reference")
    if has_maps:
        with xr.open_dataset(paths["compute"]["maps"]) as fields:
            retained = fields.load()
        source = sources[0]
        entry = reference["identity"]["source_preparations"][source]
        validate_fields(
            retained,
            entry["preparation_identity"],
            entry,
            source=source,
            target=paths["compute"]["maps"],
        )
    features = (
        sheet["overlay"] if sheet else load_map_overlays(overlays) if has_maps else {}
    )
    reporting_features = features
    basin_geometry = None
    if sheet:
        basin_geometry = sheet["outline"].to_crs(4326).geometry.iloc[0]
        reporting_features = {
            **features,
            "locations": [
                point
                for point in features["locations"]
                if point["properties"].get("gauge_type") != "rain"
            ],
        }
    metadata = json.loads(
        Path(paths["compute"]["metadata"]).read_text(encoding="utf-8")
    )
    period = metadata["period"]
    results = {s: load_result(root, s, table_paths=paths["compute"]) for s in sources}
    months = artists.month_order(m0)
    calendar = pd.date_range(
        pd.Timestamp(year=period[0], month=m0, day=1),
        pd.Timestamp(year=period[1] + 1, month=m0, day=1),
        freq="MS",
        inclusive="left",
    )
    for result in results.values():
        for key in ("coverage", "anomaly"):
            result[key] = result[key].reindex(
                index=months, columns=range(period[0], period[1] + 1)
            )
        for scale in (3, 6, 12):
            result["spi"][scale] = result["spi"][scale].reindex(calendar)
    pooled = [_monthly_anomalies(Path(p)) for p in pooled_roots]
    bounds = artists.anomaly_bounds(np.concatenate(pooled))
    view = artists.View(
        sources=sources,
        labels={
            s: "CHIRPS"
            if s in {"chirps", "chirps_global"}
            else _recorded_label(metadata, s)
            for s in sources
        },
        styles=artists.dataset_styles(sources),
        results=results,
        years=np.arange(period[0], period[1] + 1),
        m0=m0,
        reference=tuple(settings["reference_period"][k] for k in ("start", "end")),
        wet_mm=settings["wet_day_threshold_mm"],
        agreement=pd.DataFrame(),
        common_years=np.array([]),
        support=f"{scope.replace('_', ' ')}, equal-weight cells",
        status="real-data exercised, not scientifically qualified",
        anom_bounds=bounds,
        max_missing_month=settings["max_missing_days_month"],
        max_missing_year=settings["max_missing_days_year"],
        temp_labels=temperature_labels(metadata, sources),
    )
    recipes = recorded_recipes(metadata)
    if len(sources) == 1:
        covered = results[sources[0]]["coverage"].gt(0).any(axis=0)
        available_years = covered.index[covered].to_numpy(dtype=int)
        if len(available_years):
            view.years = np.arange(available_years.min(), available_years.max() + 1)
    records = {}
    for form, filename in paths["figures"].items():
        if form.startswith("annual-map-"):
            continue
        availability = "available"
        support = (
            "native source cells intersecting the displayed map frame"
            if form.startswith("map-")
            else view.support
        )
        with use_preset(CST_PRESET):
            if form.startswith("map-"):
                variable = form.removeprefix("map-")
                field = retained[variable]
                counts = retained[f"{variable}_valid_years"]
                fig, map_info, notes = prepared_map(
                    field,
                    counts,
                    reference,
                    variable,
                    features if variable == "precip" else reporting_features,
                    sheet_frame=sheet["frame"] if sheet else None,
                    sheet_background=sheet["background"] if sheet else None,
                    basin_geometry=basin_geometry,
                )
                if sheet and variable == "precip" and sheet["station_note"]:
                    notes.append(sheet["station_note"])
                map_info["preparation_id"] = retained.attrs["map_preparation_id"]
                map_info["fields_digest"] = retained.attrs["map_fields_digest"]
                map_info["field_completeness"] = arguments["completeness"]
                map_info["field_period"] = [
                    retained.attrs["period_start"],
                    retained.attrs["period_end"],
                ]
                map_info["source_role"] = reference["identity"]["source_preparations"][
                    sources[0]
                ]["preparation_identity"]["role"]
                from blueearth_cst.shared.forcing_recipe import (
                    normalize_forcing_recipe,
                    read_forcing_recipe,
                )

                provenance = reference["identity"]["source_preparations"][sources[0]][
                    "preparation_identity"
                ]
                recipe = (
                    read_forcing_recipe(provenance["forcing_recipe"])
                    if "forcing_recipe" in provenance
                    else normalize_forcing_recipe(sources[0])
                )
                # The credit names the physical source (and PET method) only
                # for a non-default recipe; a default ERA5 field is credited
                # to its own store.
                credit_recipe = (
                    recipe
                    if recipe != normalize_forcing_recipe(sources[0])
                    or (sources[0] != "era5" and variable != "precip")
                    else None
                )
                if (
                    variable == "pet"
                    and map_info["source_role"] == "temperature-carrier"
                ):
                    # Name the PET method only when a retained record states it:
                    # the map preparation, else this store's diagnostics lineage.
                    recorded = provenance.get("forcing_recipe") or metadata.get(
                        "lineage", {}
                    ).get(sources[0], {}).get("forcing_recipe")
                    # A recipe credit already names the method ("(debruin PET)").
                    method = (
                        f" ({read_forcing_recipe(recorded).pet_method})"
                        if recorded and credit_recipe is None
                        else ""
                    )
                    notes.append(
                        "Supplied reference PET is shown without recomputation"
                        if recipe.pet_mode == "direct"
                        else f"PET is derived on the source grid{method} and can differ from model PET"
                    )
                elif (
                    variable in {"temp", "pet"}
                    and map_info["source_role"] == "precipitation-only"
                ):
                    notes.append("This auxiliary field does not set the colour classes")
                carried = variable_label(
                    sources[0],
                    variable,
                    provenance.get("forcing_recipe") or recipes.get(sources[0]),
                )
                lead, notes = climatology_map_caption_parts(
                    variable,
                    period,
                    native_spacing(field),
                    map_info["displayed_cells"],
                    notes,
                    # A borrowed field sits on the store's grid, not its own.
                    grid_dataset=dataset_name(sources[0])
                    if carried != dataset_name(sources[0])
                    else None,
                )
                text = map_caption(
                    lead,
                    sources[0],
                    notes,
                    recipe=credit_recipe,
                    variable=variable,
                )
                if not map_info["displayed_cells"]:
                    availability = "not displayed: native support does not intersect the displayed frame"
                elif not map_info["finite_cells"]:
                    availability = "unavailable: no complete annual map values"
                elif map_info["scale_status"] == "unavailable":
                    availability = "unscaled: historical reference unavailable"
            else:
                available = form == "anomaly" or any(
                    result["annual"].total.notna().any() for result in results.values()
                )
                if form in {"spi", "drought-events"}:
                    available = any(
                        series.notna().any()
                        for result in results.values()
                        for series in result["spi"].values()
                    )
                if form == "pt":
                    available = any(
                        result["pt"] is not None
                        and result["pt"].t_anom.notna().any()
                        and result["pt"].p_anom_pct.notna().any()
                        for result in results.values()
                    )
                if form == "timing":
                    available = any(
                        result["timing"].notna().any().any()
                        for result in results.values()
                    )
                fig = (
                    artists.CHARTS[form](view)
                    if available
                    else "Unavailable: no usable data or reference fit for this diagnostic."
                )
                if isinstance(fig, str):
                    availability = re.sub("<[^>]*>", "", fig)
                    fig, axs = new_fig(80)
                    axs[0, 0].text(
                        0.5, 0.5, availability, ha="center", va="center", wrap=True
                    )
                    axs[0, 0].set_axis_off()
                text = (
                    caption(form, view)
                    if form not in {"spi-checks", "sensitivity"}
                    else (
                        "Shapiro–Wilk normality checks of reference-period SPI by calendar month and accumulation scale, "
                        "comparing gamma and Pearson III fits. Cells show p-values; p < 0.05 indicates evidence of "
                        "departure from normality, while p ≥ 0.05 indicates insufficient evidence of departure. "
                        "Gray cells indicate unavailable estimates. Tests are exploratory and are not adjusted "
                        "for multiple comparisons."
                        if form == "spi-checks"
                        else "Sensitivity of Theil–Sen trends to the fitting period. Each point is a separate "
                        "fit from the indicated start year to the fixed final year; vertical error bars show "
                        "95% intervals adjusted for lag-1 serial dependence. Filled points indicate a two-sided "
                        "Mann–Kendall p < 0.05 and hollow points p ≥ 0.05. Each fit requires at least 15 valid "
                        "annual values. Dataset positions are offset slightly for readability."
                    )
                )
            if form in {"spi-checks", "sensitivity"}:
                text += f" Sources: {', '.join(view.labels.values())}. {support}."
            if form == "spi-checks":
                details = []
                for source in view.sources:
                    checks = view.results[source]["spi_checks"]
                    for distribution, name in (
                        ("gamma", "gamma"),
                        ("pearson3", "Pearson III"),
                    ):
                        values = np.concatenate(
                            [
                                checks[scale][f"sw_{distribution}"].to_numpy()
                                for scale in artists.SPI_SCALES
                            ]
                        )
                        details.append(
                            f"{view.labels[source]} {name}: {int((values < 0.05).sum())}"
                            f"/{int(np.isfinite(values).sum())} tests with p < 0.05"
                        )
                    hits = sum(
                        int(checks[scale]["p3_bound_hits"].sum())
                        for scale in artists.SPI_SCALES
                    )
                    details.append(
                        f"{view.labels[source]} Pearson III: {hits} monthly values at fitted "
                        "probability bounds, summed across accumulation scales"
                    )
                text += " " + "; ".join(details) + "."
            if availability != "available":
                text += f" Availability: {availability}."
            Path(filename).parent.mkdir(parents=True, exist_ok=True)
            # Fixed-aspect maps can leave a wide unused strip on the canvas.
            # Trim to all visible artists, retaining a 2 mm border on every side.
            map_export = (
                {"bbox_inches": "tight", "pad_inches": 2 / 25.4}
                if form.startswith("map-")
                else {}
            )
            contributing = (
                [s for s in sources if results[s]["tclim"] is not None]
                if form == "temperature"
                else sources
            )
            # Charts name the years they show (the caption's years); maps keep
            # the analysed window their climatology was computed over.
            shown = (
                period
                if form.startswith("map-") or not len(view.years)
                else (int(view.years[0]), int(view.years[-1]))
            )
            figure_title = title(
                form,
                _labels_for(form, view, contributing, recipes),
                shown,
                support,
                regridded=form in {"map-temp", "map-pet"}
                and _labels_for(form, view, sources[:1], recipes)[0]
                != dataset_name(sources[0]),
            )
            methods_text = text
            if form == "spi-checks":
                text = "Shapiro–Wilk normality checks of reference-period SPI for gamma and Pearson III fits. Cells show p-values; gray denotes unavailable estimates. Tests are exploratory and unadjusted for multiple comparisons."
            elif form == "sensitivity":
                starts = sorted(
                    {
                        int(year)
                        for s in contributing
                        for table in results[s]["sensitivity"].values()
                        for year in table.index
                    }
                )
                fitted = (
                    f" for start years {starts[0]}–{starts[-1]} to {view.years[-1]}"
                    if starts
                    else ""
                )
                text = (
                    "Sensitivity of Theil–Sen trends in "
                    f"{' and '.join(view.labels[s] for s in contributing)} annual "
                    f"precipitation and Rx1day to the fitting period{fitted}. Error "
                    "bars show 95% intervals adjusted for serial dependence; filled "
                    "points indicate Mann–Kendall p < 0.05."
                )
            export_figure(
                fig,
                filename,
                annotation=annotation,
                title=figure_title,
                caption=text,
                dpi=600,
                facecolor="white",
                **map_export,
            )
            plt.close(fig)
            relative = str(Path(filename).relative_to(out_root)).replace("\\", "/")
            records[relative] = {
                "title": figure_title,
                "caption": text,
                "methods_detail": methods_text,
                "sources": contributing,
                "period": period,
                "reference": settings["reference_period"],
                "support": support,
                "encoding": form,
                "methods": metadata["methods"],
                "availability": availability,
                "captioned_path": None,
                "caveats": [
                    "Not scientifically qualified",
                    "Source agreement is not accuracy",
                    "Input homogeneity unverified",
                ],
            }
            if form.startswith("map-"):
                records[relative]["map_reference"] = map_info
            if form == "anomaly":
                records[relative]["reference_support"] = {
                    s: results[s]["anomaly_reference_support"] for s in sources
                }
            if form in artists.CHARTS and form not in {"spi-checks", "sensitivity"}:
                records[relative]["methods_detail"] = caption_details(form, view)
    if retained is not None:
        retained.close()
    if len(sources) == 1:
        from blueearth_cst.climate_analysis.annual_spatial_render import (
            render_pages,
            retire_pages,
        )

        if settings.get("annual_spatial_anomalies", False):
            records.update(
                render_pages(
                    paths,
                    settings,
                    pooled_roots,
                    reference,
                    features,
                    annotation,
                    recipes.get(sources[0]),
                )
            )
        retire_pages(out_root, previous, records, sources[0])
    write_json(
        paths["render"]["captions_json"],
        {
            "schema_version": 1,
            "figures": records,
            "selected_forms": list(paths["figures"]),
            "anomaly_bounds": bounds,
            "produced_paths": list(records)
            + [
                Path(paths["render"][key]).relative_to(out_root).as_posix()
                for key in ("titles_json", "titles_md", "captions_json", "captions_md")
            ],
        },
    )
    Path(paths["render"]["captions_md"]).write_text(
        "# Figure captions\n\n"
        + "\n\n".join(
            f"## {key}\n\n{value['caption']}" for key, value in records.items()
        )
        + "\n",
        encoding="utf-8",
    )
    write_figure_titles(
        Path(paths["render"]["titles_md"]).parent,
        records,
        manifest_path=paths["render"]["titles_json"],
    )
    unavailable = Counter(
        item["availability"]
        for item in records.values()
        if item["availability"] != "available"
    )
    # The figure FOLDER, by full path (log_row prints it under <climate>): the
    # captions JSON under _engine/ is a machine file with an unstated base.
    log_row(
        f"Wrote {plural(len(records), 'diagnostic figure')} for {listed(sources)} "
        f"→ {Path(paths['render']['captions_md']).parent.as_posix()}",
        module="diagnostics",
    )
    for reason, count in unavailable.items():
        log_row(f"{plural(count, 'figure')}: {reason}", module="diagnostics")
    omitted = sensitivity_omission(settings, comparison=len(sources) > 1)
    if omitted and "sensitivity" not in paths["figures"]:
        if not _reported_by_comparison(settings, sources):
            log_row(f"{listed(sources)}: {omitted}", module="diagnostics")
        # An earlier, longer period may have drawn it: a file left here would
        # read as a current figure, so the omission removes it.
        from blueearth_cst.climate_analysis.annual_spatial_render import retire_file

        # The inventory's own figure folder (comparisons nest under basin_average/).
        stale = Path(paths["render"]["captions_md"]).parent / figure_filename(
            "comparison" if len(sources) > 1 else sources[0],
            *FORMS["sensitivity"],
            "basin_avg",
        )
        relative = stale.absolute().relative_to(out_root.absolute())
        if retire_file(out_root, relative):
            log_row(f"Removed stale {relative.as_posix()}", module="diagnostics")
    if len(sources) == 1 and not carries_temp(sources[0]):
        log_row(
            f"{sources[0]}: no native temperature; temperature and precipitation–temperature figures not requested",
            module="diagnostics",
        )
    return records
