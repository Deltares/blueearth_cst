"""WF0 annual anomaly display preparation; drawing belongs to prepared_maps."""

import json
import re
from dataclasses import replace
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from blueearth_cst.climate_analysis.annual_spatial_anomalies import (
    PAGE_COLUMNS,
    YEARS_PER_PAGE,
    anomaly_paths,
    load_retained,
)
from blueearth_cst.plotting.fundamentals import (
    SYMMETRIC_LIMIT_LADDER,
    round_up_to_ladder,
)
from blueearth_cst.plotting.prepared_maps import (
    MapFrame,
    MapScale,
    RasterMap,
    draw_raster_panels,
)
from blueearth_cst.plotting.preset import use_preset
from blueearth_cst.shared.forcing_labels import dataset_name, variable_label
from blueearth_cst.shared.forcing_recipe import read_forcing_recipe
from blueearth_cst.shared.map_frames import basin_frame, map_caption
from blueearth_cst.shared.map_reference import (
    drawing_frame,
    field_edges,
    frame_intersection,
)
from blueearth_cst.shared.plot_colors import (
    CLIMATE_COLORMAPS,
    MAP_FEATURE_COLORS,
    PRECIP_ANOMALY_COLORMAP,
)
from blueearth_cst.shared.plot_preset import (
    ANOMALY_MAP_CLASSES,
    ANOMALY_MAP_COLORMAP_RANGE,
    CST_PRESET,
)
from blueearth_cst.shared.snake_utils import save_figure

#: Variable names on the anomaly key, matching the monthly-departure calendars.
KEY_LABELS = {"precip": "Precip.", "temp": "Temp."}
#: Display units: precipitation anomalies are annual totals.
DISPLAY_UNITS = {"precip": "mm/year", "temp": "°C"}


def class_boundaries(maximum: float, classes: int = ANOMALY_MAP_CLASSES) -> list[float]:
    """Equal-width classes covering ±maximum, with white centred on zero."""
    total = classes + 1
    half_step = round_up_to_ladder((maximum or 1.0) / total, SYMMETRIC_LIMIT_LADDER)
    return [float(f"{index * half_step:.12g}") for index in range(-total, total + 1, 2)]


def capped_colors(
    cmap: mpl.colors.Colormap,
    classes: int = ANOMALY_MAP_CLASSES,
    span: tuple[float, float] = ANOMALY_MAP_COLORMAP_RANGE,
) -> np.ndarray:
    """Keep the diverging colours and insert an opaque white centre class."""
    colors = cmap(np.linspace(*span, classes))
    return np.insert(colors, classes // 2, (1.0, 1.0, 1.0, 1.0), axis=0)


def anomaly_scale(variable: str, info: dict) -> MapScale:
    """The classed, zero-centred key of one variable's anomaly pages."""
    cmap = mpl.colormaps[
        PRECIP_ANOMALY_COLORMAP
        if variable == "precip"
        else CLIMATE_COLORMAPS["temp_crossing_freezing"]
    ]
    boundaries = info["class_boundaries"] or []
    low, high = ANOMALY_MAP_COLORMAP_RANGE
    return MapScale(
        DISPLAY_UNITS[variable],
        boundaries,
        boundaries,
        capped_colors(cmap, len(boundaries) - 2) if boundaries else [],
        cmap(low),
        cmap(high),
        MAP_FEATURE_COLORS["missing"],
        info["status"],
        extend="neither",
    )


def native_frame(field: xr.DataArray, reference: dict, overlays: dict) -> MapFrame:
    """Match climatology viewport and explicit singleton-cell edge semantics."""
    x, y = field_edges(field)
    frame = drawing_frame(reference)
    if overlays.get("basins"):
        import geopandas as gpd

        frame = basin_frame(
            gpd.GeoDataFrame.from_features(overlays["basins"], crs="EPSG:4326"),
            within=(x.min(), x.max(), y.min(), y.max()),
        )
    return frame


def prepare_display(
    roots: list, reference: dict, overlays: dict, settings: dict
) -> tuple[dict, dict]:
    """Pool only finite displayed comparison cells across enabled native sources."""
    loaded, limits = {}, {}
    for root in roots:
        fields, record = load_retained(root)
        for key in (
            "reference_period",
            "comparison_period",
            "max_missing_days_month",
            "max_missing_days_year",
        ):
            if record["settings"][key] != settings[key]:
                raise ValueError(f"{root}: stale annual spatial anomaly {key}")
        loaded[record["source"]] = (fields, record)
        for variable in record["variables"]:
            field = fields[f"{variable}_anomaly"]
            frame = native_frame(field, reference, overlays)
            support = frame_intersection(field, frame.extent)
            values = field.sel(reporting_year=record["comparison_years"]).values[
                :, support
            ]
            finite = values[np.isfinite(values)]
            if finite.size:
                limits[variable] = max(
                    limits.get(variable, 0.0), float(np.abs(finite).max())
                )
    scales = {}
    for variable in {v for _, record in loaded.values() for v in record["variables"]}:
        maximum = limits.get(variable)
        boundaries = class_boundaries(maximum) if maximum is not None else None
        scales[variable] = {
            "maximum_absolute": maximum,
            "limits": [boundaries[0], boundaries[-1]] if boundaries else None,
            "class_boundaries": boundaries,
            "all_zero": maximum == 0,
            "fallback": f"display-only ±{boundaries[-1]:g}; all finite anomalies are zero"
            if boundaries and maximum == 0
            else None,
            "status": "available" if maximum is not None else "unavailable",
            "scope": "finite comparison-year cells intersecting each displayed native frame; all candidate sources; equal-width classes cover the pooled maximum absolute anomaly",
        }
    return loaded, scales


def render_pages(
    paths: dict,
    settings: dict,
    roots: list,
    reference: dict,
    overlays: dict,
    annotation: str,
    recipe: dict | None = None,
) -> dict:
    """Render every declared page and return ordinary title/caption records.

    ``recipe`` is the store's recorded forcing recipe: temperature borrowed
    from another dataset is named and credited as that dataset.
    """
    loaded, scales = prepare_display(roots, reference, overlays, settings)
    # Source identity is explicit in the source-owned retained record.
    source = json.loads(
        Path(anomaly_paths(paths["root"])["record"]).read_text(encoding="utf-8")
    )["source"]
    fields, record = loaded[source]
    out_root = Path(paths.get("render_root", paths["root"]))
    records = {}
    for form, filename in paths["figures"].items():
        if not form.startswith("annual-map-"):
            continue
        _, _, variable, page = form.split("-")
        years = record["pages"][int(page) - 1]
        field = fields[f"{variable}_anomaly"]
        frame = native_frame(field, reference, overlays)
        support = frame_intersection(field, frame.extent)
        x, y = field_edges(field)
        info = scales[variable]
        scale = anomaly_scale(variable, info)
        neutral = (
            scale.boundaries[len(scale.boundaries) // 2] if scale.boundaries else None
        )
        notes, counts, rasters, details = [], [], [], []
        for year in years:
            values = field.sel(reporting_year=year).values
            count = int((support & np.isfinite(values)).sum())
            reason = (
                "Incomplete/out-of-span year"
                if year in record["comparison_partial"]
                else "No cells in frame"
                if not support.any()
                else "Reference unavailable"
                if not record["variables"][variable]["reference_cells"]
                else "No valid cell-years"
                if not count
                else ""
            )
            notes.append(reason if not count else "")
            counts.append(count)
            rasters.append(RasterMap(values, x, y, cell_edges=False))
            dates = record["year_dates"][str(year)]
            details.append(
                f"{year}: {dates[0]} to {dates[1]}, {count}/{int(support.sum())} cells"
                + (f", {reason.lower()}" if not count else "")
            )
        label = "Precipitation" if variable == "precip" else "Temperature"
        units = DISPLAY_UNITS[variable]
        name = variable_label(source, variable, recipe)
        borrowed = name != dataset_name(source)
        grid = (
            f"the {dataset_name(source)} grid"
            if borrowed
            else f"the {dataset_name(source)} native grid"
        )
        eligible = record["reference_eligible"]
        ref_dates = [
            record["year_dates"][str(eligible[0])][0],
            record["year_dates"][str(eligible[-1])][1],
        ]
        methods_text = map_caption(
            f"Annual {label.lower()} anomalies ({units}) on {grid}",
            source,
            [
                f"Annual {'totals' if variable == 'precip' else 'daily means'} minus each cell's arithmetic mean over {len(eligible)} eligible reference reporting years ({ref_dates[0]} to {ref_dates[1]}); every eligible reference year is required at each cell",
                f"Requested reference {record['reference_requested'][0]}–{record['reference_requested'][-1]}; excluded incomplete/out-of-span years: {record['reference_excluded_partial'] or 'none'}",
                "One reference year only; this is not a climate normal"
                if record["single_reference_year"]
                else "",
                f"Start-year labels, month {record['water_year_start']}; at most {settings['max_missing_days_month']} missing days per month and {settings['max_missing_days_year']} per year; tolerated gaps use that calendar month's observed mean",
                "Native cells intersecting the frame include cells outside the basin; no polygon mask or regridding. Gray is missing. Geographic aspect uses midpoint latitude",
                f"Equal-width classes cover the maximum absolute anomaly pooled over displayed cells of all candidate sources and comparison years. The white band spans ±{neutral:g} {units}"
                if neutral is not None
                else "No finite anomaly scale is available",
                info["fallback"] or "",
                "; ".join(details),
                "Descriptive departures, not trends or significance",
            ],
            recipe=read_forcing_recipe(recipe) if borrowed else None,
            variable=variable,
        )
        text = (
            f"Annual {label.lower()} anomalies ({units}) from {name} "
            f"for {years[0]}–{years[-1]}, relative to the {eligible[0]}–{eligible[-1]} mean. "
            + (
                "Brown indicates drier and teal wetter conditions."
                if variable == "precip"
                else "Blue indicates cooler and red warmer conditions."
            )
        )
        if neutral is not None:
            text += f" White marks the near-zero band (±{neutral:g} {units})."
        if any(count < int(support.sum()) for count in counts):
            text += " Gray denotes unavailable estimates."
        title = f"Annual {label.lower()} anomalies — {name} ({years[0]}–{years[-1]}), reference {eligible[0]}–{eligible[-1]}"
        if len(record["pages"]) > 1:
            title += f", page {int(page)}"
        # Full-page grid: 5 columns × 6 rows; years label the panels.
        preset = replace(
            CST_PRESET,
            map_panels={
                **CST_PRESET.map_panels,
                "columns": PAGE_COLUMNS,
                "max_panels_per_figure": YEARS_PER_PAGE,
            },
        )
        with use_preset(preset):
            (fig,) = draw_raster_panels(
                rasters,
                [str(year) for year in years],
                frame,
                scale,
                overlays,
                colorbar_title=f"{KEY_LABELS[variable]}\nanomaly\n({units})",
            )
            for ax, note in zip(fig.axes[: len(rasters)], notes):
                if note:
                    ax.text(
                        0.5,
                        0.5,
                        note,
                        transform=ax.transAxes,
                        ha="center",
                        va="center",
                        fontsize=preset.fonts["note"],
                        wrap=True,
                        bbox=preset.label_box,
                    )
            try:
                save_figure(
                    filename,
                    fig=fig,
                    annotation=annotation,
                    title=title,
                    caption=text,
                    dpi=600,
                    facecolor="white",
                )
            finally:
                plt.close(fig)
        relative = Path(filename).relative_to(out_root).as_posix()
        records[relative] = {
            "title": title,
            "caption": text,
            "methods_detail": methods_text,
            "sources": [source],
            "encoding": "annual_spatial_anomalies",
            "variable": variable,
            "period": [years[0], years[-1]],
            "years": years,
            "reference": settings["reference_period"],
            "reference_eligible": eligible,
            "support": "native source cells intersecting displayed frame",
            "display_frame": list(frame.extent),
            "scale": info,
            "displayed_cells": int(support.sum()),
            "finite_cells_by_year": counts,
            "unavailable_reasons": notes,
            "fields_sha256": record["fields_sha256"],
            "availability": "available"
            if any(counts)
            else "unavailable: no finite anomalies",
        }
    return records


def retire_pages(
    out_root: str | Path, previous: dict, current: dict, source: str
) -> None:
    """Retire exact, toolbox-named anomaly PNGs not rendered now; never follow links.

    Candidates are the previously recorded figures plus any on-disk file whose name
    fully matches this source's anomaly-map pattern: Snakemake deletes the declared
    caption inventory before the rule runs, so ``previous`` is empty in a workflow
    run and a change in page count would otherwise leave stale pages behind.
    """
    root = Path(out_root).resolve()
    pattern = re.compile(
        rf"plots/(?:annual_anomalies/page_[0-9]{{3,}}/)?"
        rf"{re.escape(source)}_(precip|temp)_annual_anomaly_map_basin(?:_ext)?"
        rf"(?:_page_[0-9]{{2,}})?\.png"
    )
    candidates = {
        relative
        for relative, record in previous.items()
        if record.get("encoding") == "annual_spatial_anomalies"
    }
    plots = root / "plots"
    if plots.is_dir() and not plots.is_symlink():
        for path in [
            *plots.glob("*.png"),
            *plots.glob("annual_anomalies/page_*/*.png"),
        ]:
            candidates.add(path.relative_to(root).as_posix())
    for relative in sorted(candidates):
        if relative in current or not pattern.fullmatch(relative):
            continue
        retire_file(root, relative)


def retire_file(out_root: str | Path, relative: str | Path) -> bool:
    """Delete one regular file under ``out_root``, never through a link; True if removed."""
    root = Path(out_root).resolve()
    path = root / relative
    if any(
        part.is_symlink() or getattr(part, "is_junction", lambda: False)()
        for part in [path, *path.parents]
        if part != root
    ):
        return False
    if path.resolve().is_relative_to(root) and path.is_file():
        path.unlink()
        return True
    return False


def retained_enabled(root: str | Path) -> bool:
    """A retained numerical file alone does not re-enable a retired figure family."""
    from blueearth_cst.climate_analysis.diagnostic_outputs import retained_captions_path

    inventory = retained_captions_path(root)
    if not inventory.is_file():
        return False
    records = json.loads(inventory.read_text(encoding="utf-8"))["figures"]
    return any(
        record.get("encoding") == "annual_spatial_anomalies"
        for record in records.values()
    )
