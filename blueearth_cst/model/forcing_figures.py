"""Model-grid forcing adapter for the reviewed WF0 calculations and artists."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from blueearth_cst.climate_analysis import diagnostic_figures as artists
from blueearth_cst.climate_analysis import diagnostics as dg
from blueearth_cst.climate_analysis.diagnostic_render import (
    MAP_QUANTITIES,
    load_map_overlays,
    native_spacing,
    prepared_map,
)
from blueearth_cst.climate_analysis.diagnostic_settings import DEFAULTS
from blueearth_cst.plotting import prepared_charts as pc
from blueearth_cst.plotting.export import export_figure
from blueearth_cst.plotting.figure_titles import (
    figure_engine_dir,
    figure_inventory_paths,
    write_figure_titles,
)
from blueearth_cst.plotting.fundamentals import MONTH_ABBR
from blueearth_cst.plotting.preset import use_preset
from blueearth_cst.shared.forcing_labels import dataset_name
from blueearth_cst.shared.forcing_recipe import ForcingRecipe
from blueearth_cst.shared.interval_end import described_days
from blueearth_cst.shared.map_frames import forcing_attribution, map_caption
from blueearth_cst.shared.plot_preset import CST_PRESET
from blueearth_cst.shared.variable_registry import CLIMATE_VARS


def prepare_forcing(
    ds: xr.Dataset, inside: xr.DataArray, m0: int
) -> tuple[xr.Dataset, dict, np.ndarray]:
    """Reduce masked model forcing with WF0's default completeness policy.

    Monthly cell sums and counts implement the same cellwise calculation as
    ``diagnostic_maps.annual_fields`` without loading the daily cube eagerly.
    Basin series use equal-weight available cells, as in WF0. Amount gaps are
    infilled only for summaries; the input forcing is never changed. Forcing
    carries ``interval_end`` stamps, so months and years are those of the days
    the stamps describe.
    """
    missing = set(CLIMATE_VARS) - set(ds.data_vars)
    if missing:
        raise ValueError(f"Forcing is missing required variables: {sorted(missing)}")
    rename = {
        old: new
        for old, new in (("y", "latitude"), ("x", "longitude"))
        if old in ds.dims
    }
    ds = ds.rename(rename)
    inside = inside.rename(
        {old: new for old, new in rename.items() if old in inside.dims}
    )
    if set(inside.dims) != {"latitude", "longitude"}:
        raise ValueError(
            "The model basin mask must have latitude/longitude or y/x dimensions"
        )
    ds, inside = xr.align(ds, inside, join="exact")
    ds = ds.assign_coords(time=described_days(ds.time.values))
    index = pd.DatetimeIndex(ds.time.values)
    if index.empty or not index.is_unique or not index.is_monotonic_increasing:
        raise ValueError(
            "Forcing requires a nonempty, increasing, unique daily time index"
        )
    if not index.equals(index.normalize()) or not 1 <= m0 <= 12:
        raise ValueError(
            "Forcing requires midnight daily timestamps and a start month from 1 to 12"
        )
    calendar = pd.date_range(index.min(), index.max(), freq="D")
    years = dg.full_years(pd.Series(1.0, index=calendar), m0)
    tol = dg.Completeness(
        DEFAULTS["max_missing_days_month"], DEFAULTS["max_missing_days_year"]
    )
    output = xr.Dataset()
    results = {}
    for variable in CLIMATE_VARS:
        field = ds[variable].where(inside).where(np.isfinite(ds[variable]))
        field = field.reindex(time=calendar).chunk(
            {"time": 365, "latitude": 64, "longitude": 64}
        )
        grouped = field.astype("float64").resample(time="MS")
        # Compute monthly summaries and the daily basin series together so dask
        # can share reads, retaining only small reductions in memory.
        reduced = xr.Dataset(
            {
                "sum": grouped.sum().rename({"time": "month"}),
                "count": grouped.count().rename({"time": "month"}),
                "daily": field.mean(("latitude", "longitude")),
            }
        ).compute()
        month_index = pd.DatetimeIndex(reduced.month.values)
        month_days = xr.DataArray(
            pd.Series(1, index=calendar).resample("MS").size().to_numpy(),
            dims="month",
            coords={"month": reduced.month},
        )
        gaps = month_days - reduced["count"]
        # Infilling with each month's observed mean is algebraically equivalent
        # to WF0's daily infill, including annual mean day weighting for Temp.
        filled_sum = (
            reduced["sum"] / reduced["count"].where(reduced["count"] > 0) * month_days
        )
        year_coord = xr.DataArray(
            np.asarray(dg.reporting_year(month_index, m0)),
            dims="month",
            coords={"month": reduced.month},
            name="reporting_year",
        )
        valid = (gaps <= tol.max_month).groupby(year_coord).all() & (
            gaps.groupby(year_coord).sum() <= tol.max_year
        )
        annual = filled_sum.groupby(year_coord).sum().reindex(reporting_year=years)
        if variable == "temp":
            annual = annual / month_days.groupby(year_coord).sum().reindex(
                reporting_year=years
            )
        annual = annual.where(valid.reindex(reporting_year=years, fill_value=False))
        mean = annual.mean("reporting_year")
        mean.attrs = {"units": "degC" if variable == "temp" else "mm/year"}
        for coordinate in ("latitude", "longitude"):
            if ds.sizes[coordinate] > 1:
                mean.attrs[f"{coordinate}_resolution"] = abs(
                    float(ds[coordinate][1] - ds[coordinate][0])
                )
            elif hasattr(ds, "raster"):
                mean.attrs[f"{coordinate}_resolution"] = abs(
                    float(ds.raster.res[0 if coordinate == "longitude" else 1])
                )
        output[variable] = mean
        output[f"{variable}_valid_years"] = annual.count("reporting_year").astype(
            "int32"
        )
        output[f"{variable}_unavailable"] = ~np.isfinite(mean)
        daily = reduced.daily.to_series()
        yearly = dg.annual(daily, m0, "mean" if variable == "temp" else "sum", tol)
        eligible = dg.valid_years(daily, m0, tol)
        climatology = (
            dg.temperature_climatology(daily, m0, eligible, tol)
            if variable == "temp"
            else dg.monthly_climatology(dg.infill(daily, tol), m0, eligible)
        )
        results[variable] = {
            "annual": yearly.to_frame("total"),
            "clim": climatology,
            "trends": {"total": dg.sen_trend(yearly)},
        }
    # Keep the start-year labels for the inventory even if no year is complete.
    display_years = years if years.size else np.unique(dg.reporting_year(calendar, m0))
    return output, results, display_years


def render_forcing_figures(
    ds: xr.Dataset,
    inside: xr.DataArray,
    plot_dir: str | Path,
    overlays: dict[str, str | Path],
    m0: int,
    *,
    reference: dict,
    validate_current,
    recipe: ForcingRecipe | None = None,
    forcing_sha256: str | None = None,
    annotation: str = "none",
    sheet=None,
) -> list[Path]:
    """Write supported QA figures and record omissions using the shared map scales."""
    validate_current()
    features = sheet["overlay"] if sheet else load_map_overlays(overlays)
    fields, results, years = prepare_forcing(ds, inside, m0)
    map_inside = inside.rename(
        {
            old: new
            for old, new in (("y", "latitude"), ("x", "longitude"))
            if old in inside.dims
        }
    )
    # The days the interval_end stamps describe, as prepare_forcing plots them.
    index = described_days(ds.time.values)
    input_period = [str(index.min().date()), str(index.max().date())]
    all_years = np.unique(dg.reporting_year(index, m0))
    full_years = dg.full_years(
        pd.Series(1.0, index=pd.date_range(index.min(), index.max())), m0
    )
    partial_years = [int(y) for y in all_years if y not in full_years]
    basin_cells = int(inside.sum().compute())
    max_month = DEFAULTS["max_missing_days_month"]
    max_year = DEFAULTS["max_missing_days_year"]
    root = Path(plot_dir)
    root.mkdir(parents=True, exist_ok=True)
    records = {}
    written = []
    period = str(years[0]) if len(years) == 1 else f"{years[0]}–{years[-1]}"
    for variable in CLIMATE_VARS:
        is_temperature = variable == "temp"
        unit = artists.UNITS["degc" if is_temperature else "mm_year"]
        label = {"precip": "Precipitation", "temp": "Temperature", "pet": "PET"}[
            variable
        ]
        quantity = label if variable == "pet" else label.lower()
        source = None
        source_title = "Wflow forcing"
        credit = None
        if recipe is not None:
            source = (
                recipe.precip_source if variable == "precip" else recipe.temp_pet_source
            )
            if variable == "pet" and recipe.pet_mode == "direct":
                source = recipe.pet_source
            source_title += f" from {dataset_name(source)}"
            if source != recipe.precip_source:
                source_title += (
                    f" ({dataset_name(recipe.precip_source)} rainfall recipe)"
                )
            credit = forcing_attribution(recipe, variable)
        color, marker = artists.SOURCE_STYLE["era5"]
        yearly = results[variable]["annual"]["total"].reindex(years)
        trend = results[variable]["trends"]["total"]
        eligible = yearly.dropna().index.to_numpy()
        trend_unit = "°C decade⁻¹" if is_temperature else artists.UNITS["mm_decade"]
        segments = []
        if np.isfinite(trend["slope"]) and eligible.size:
            span = np.array([eligible[0], eligible[-1]], dtype=float)
            fitted = trend["intercept"] + trend["slope"] / 10 * span
            digits = 2 if is_temperature else 0
            segments.append(
                pc.TrendSegment(
                    color,
                    tuple(span),
                    tuple(fitted),
                    f"{artists.fmt_signed(trend['slope'], digits)} {trend_unit}",
                )
            )
        for kind in ("map", "annual", "monthly"):
            fig = None
            availability = "available"
            with use_preset(CST_PRESET):
                if kind == "map":
                    field = fields[variable]
                    map_features = features
                    if sheet and variable != "precip":
                        map_features = {
                            **features,
                            "locations": [
                                point
                                for point in features["locations"]
                                if point["properties"].get("gauge_type") != "rain"
                            ],
                        }
                    fig, map_info, map_notes = prepared_map(
                        field,
                        fields[f"{variable}_valid_years"],
                        reference,
                        variable,
                        map_features,
                        sheet_frame=sheet["frame"] if sheet else None,
                        sheet_background=sheet["background"] if sheet else None,
                        cell_edges=False,
                        inside=map_inside,
                        omit_empty=True,
                    )
                    map_info["field_period"] = [int(years[0]), int(years[-1])]
                    if sheet and variable == "precip" and sheet["station_note"]:
                        map_notes.append(sheet["station_note"])
                    spacing = native_spacing(field)
                    if spacing:
                        map_notes.append(f"Wflow grid spacing: {spacing}")
                    if map_info["finite_cells"] and map_info["unavailable_cells"]:
                        map_notes.append("Grey cells have no eligible annual values")
                    map_info["source_role"] = "model forcing"
                    map_info["field_completeness"] = {
                        "max_missing_days_month": max_month,
                        "max_missing_days_year": max_year,
                    }
                    map_text = map_caption(
                        f"{MAP_QUANTITIES[variable]} for {period} on the Wflow model grid",
                        notes=map_notes,
                        recipe=recipe,
                        variable=variable,
                    )
                    if not map_info["displayed_cells"]:
                        availability = (
                            "not displayed: no model grid cells in the map frame"
                        )
                    elif not map_info["finite_cells"]:
                        availability = "unavailable: no complete annual map values"
                    elif map_info["scale_status"] == "unavailable":
                        availability = "unscaled: historical reference unavailable"
                elif kind == "annual":
                    if eligible.size:
                        fig = pc.annual_series(
                            years,
                            [
                                pc.AnnualLine(
                                    "Wflow forcing", color, marker, yearly.to_numpy()
                                )
                            ],
                            ylabel=unit,
                            trends=segments,
                        )
                    else:
                        availability = "unavailable: no eligible annual values"
                    statistic = "means" if is_temperature else "totals"
                    details = f"Annual {quantity} {statistic} ({unit}), {period}"
                else:
                    climatology = results[variable]["clim"]
                    monthly_unit = artists.UNITS[
                        "degc" if is_temperature else "mm_month"
                    ]
                    if climatology["mean"].notna().any():
                        fig = pc.monthly_cycle(
                            [
                                pc.MonthlyBand(
                                    "Wflow forcing",
                                    color,
                                    marker,
                                    climatology["mean"].to_numpy(),
                                    climatology["p10"].to_numpy(),
                                    climatology["p90"].to_numpy(),
                                )
                            ],
                            month_labels=[
                                MONTH_ABBR[m - 1] for m in dg.month_order(m0)
                            ],
                            ylabel=monthly_unit,
                            band_label="10–90th percentile",
                            zero=not is_temperature,
                        )
                    else:
                        availability = "unavailable: no eligible monthly values"
                    details = f"Mean monthly {quantity} ({monthly_unit}), {period}"
                name = f"forcing_{variable}_{kind}.png"
                path = root / name
            caption = (
                map_text if kind == "map" else f"{details}, for the Wflow basin mean"
            )
            if kind != "map":
                caption += f" from {credit}." if credit else "."
                if kind == "monthly":
                    caption += " The line shows the mean and the band spans the 10th to 90th percentiles across years."
                if kind == "annual" and segments:
                    caption += " The dashed line shows the Theil–Sen trend."
                if partial_years or eligible.size < len(years):
                    caption += " Incomplete reporting years are excluded."
            if recipe is None:
                caption += " The forcing source is unavailable in the retained records."
            diagnostic = {
                "map": "annual climatology map",
                "annual": "annual series",
                "monthly": "monthly climatology",
            }[kind]
            records[name] = {
                "title": f"{label} {diagnostic} — {source_title}; {period}",
                "caption": caption,
                "sources": ["forcing"],
                "forcing_source": source,
                "period": [int(years[0]), int(years[-1])],
                "input_period": input_period,
                "basin_cells": basin_cells,
                "partial_years_excluded": partial_years,
                "eligible_basin_years": [int(year) for year in eligible],
                "support": "model basin cells",
                "encoding": kind,
                "availability": availability,
                "captioned_path": None,
                "methods": {
                    "water_year_start": m0,
                    "year_labels": "start",
                    "max_missing_days_month": max_month,
                    "max_missing_days_year": max_year,
                    "trend": "Theil–Sen",
                    "trend_min_years": 5,
                    "basin_mean": "equal-weight finite model cells per day",
                    "amount_gap_fill": "eligible missing days get the observed monthly mean",
                    "monthly_temperature": "means of observed days in eligible months",
                    "monthly_spread": "p10–p90",
                    "map_extent": (
                        map_info["display_frame"]["extent"] if kind == "map" else None
                    ),
                },
            }
            if kind == "map":
                records[name]["map_reference"] = map_info
            if fig is None:
                validate_current()
                path.unlink(missing_ok=True)
                continue
            try:
                validate_current()
                with use_preset(CST_PRESET):
                    export_figure(
                        fig,
                        path,
                        annotation=annotation,
                        title=records[name]["title"],
                        caption=caption,
                        dpi=600,
                        facecolor="white",
                        **(
                            {"bbox_inches": "tight", "pad_inches": 2 / 25.4}
                            if kind == "map"
                            else {}
                        ),
                    )
            finally:
                plt.close(fig)
            written.append(path)
    validate_current()
    engine = figure_engine_dir(root)
    engine.mkdir(parents=True, exist_ok=True)
    (engine / "figure_captions.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "figures": records,
                "forcing_recipe": recipe.to_dict() if recipe is not None else None,
                "forcing_sha256": forcing_sha256,
                "produced_paths": [path.name for path in written]
                + figure_inventory_paths(root),
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (root / "figure_captions.md").write_text(
        "# Figure captions\n\n"
        + "\n\n".join(
            f"## {path.name}\n\n{records[path.name]['caption']}" for path in written
        )
        + "\n",
        encoding="utf-8",
    )
    write_figure_titles(root, {path.name: records[path.name] for path in written})
    return written
