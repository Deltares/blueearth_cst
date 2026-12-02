"""Default spatial GCM diagnostics, independent of scenario generation."""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator

from blueearth_cst.climate_analysis.diagnostic_figures import plural
from blueearth_cst.plotting.fundamentals import MONTH_ABBR
from blueearth_cst.plotting.preset import use_preset
from blueearth_cst.projections.grid_weights import midpoint_edges
from blueearth_cst.projections.projection_figures import period_folder, scenario_label
from blueearth_cst.shared.plot_colors import (
    PROJECTION_CHANGE_COLORS,
)
from blueearth_cst.shared.plot_preset import CST_PRESET
from blueearth_cst.shared.provenance import file_sha256
from blueearth_cst.shared.snake_utils import log_row, save_figure

#: Spatial change maps need the median model to resolve at least this many
#: native cells intersecting the basin; coarser grids give a few blocks that
#: read as spatial structure they do not carry.
MIN_MAP_CELLS = 4


def _token(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def _page(page: int, figures: list) -> str:
    """WF0 pagination: `_page_NN` only when a product spans several pages."""
    return f"_page_{page:02d}" if len(figures) > 1 else ""


def basin_cells(field, basin) -> int:
    """Native cells of a lat/lon field whose drawn box overlaps the basin.

    Uses the boxes the maps draw (``midpoint_edges``), in the basin's
    EPSG:4326 coordinates; a box only touching the outline does not count.
    """
    from shapely.geometry import box

    x = next(name for name in ("longitude", "lon", "x") if name in field.dims)
    y = next(name for name in ("latitude", "lat", "y") if name in field.dims)
    xs, ys = midpoint_edges(field[x].values), midpoint_edges(field[y].values)
    count = 0
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            cell = box(
                min(xs[i], xs[i + 1]),
                min(ys[j], ys[j + 1]),
                max(xs[i], xs[i + 1]),
                max(ys[j], ys[j + 1]),
            )
            count += basin.intersection(cell).area > 1e-9 * cell.area
    return count


def _cmap(variable: str):
    return LinearSegmentedColormap.from_list(
        variable, PROJECTION_CHANGE_COLORS[variable]
    )


def render_gcm_diagnostics(
    tables,
    record,
    root,
    *,
    grids=None,
    geometries=(),
    scenarios=None,
    annotation="none",
) -> tuple[dict, list]:
    """Render all available native-grid change maps; return them and omissions.

    Map pages preserve model/scenario identity. Members are summarized by a
    cell-wise median within a model/scenario only. Native grids differ across
    models and are never interpolated onto a false common fine grid.
    """
    root = Path(root)
    manifest, skipped = {}, []

    def publish(fig, relative, text, window, **extra):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            save_figure(
                path,
                module="projection_plots",
                fig=fig,
                dpi=600,
                annotation=annotation,
                title="GCM projection changes",
                caption=text,
                facecolor="white",
            )
        finally:
            plt.close(fig)
        manifest[relative] = {
            "title": "GCM projection changes",
            "caption": text,
            "window_id": window["window_id"],
            "horizons": window.get("horizons", []),
            **extra,
        }

    with use_preset(CST_PRESET):
        if grids is not None:
            skipped = _spatial_maps(Path(grids), geometries, record, publish, scenarios)
    return manifest, skipped


def _spatial_maps(grids, geometries, record, publish, scenarios):
    import geopandas as gpd

    from blueearth_cst.plotting.prepared_maps import (
        MapScale,
        RasterMap,
        draw_raster_matrix,
        draw_raster_panels,
    )
    from blueearth_cst.projections.spatial_diagnostics import inventory_path
    from blueearth_cst.shared.map_frames import basin_frame, features, overlay_features

    inventory = json.loads(inventory_path(grids).read_text(encoding="utf-8"))
    layers = {}
    for path in geometries:
        path = Path(path)
        if path.suffix.lower() == ".geojson" and path.stem in {
            "basins",
            "subbasins",
            "rivers",
            "locations",
            "region",
        }:
            layer = gpd.read_file(path)
            if layer.crs is None:
                raise ValueError(f"map geometry requires a CRS: {path}")
            layers[path.stem] = layer.to_crs(4326)
    basin = layers.get("basins", layers.get("region"))
    if basin is None or basin.empty:
        raise ValueError("spatial GCM diagnostics require basin or region geometry")
    layers["basins"] = basin.dissolve()
    frame = basin_frame(layers["basins"])
    overlays = overlay_features(
        {name: features(value) for name, value in layers.items()}
    )
    from matplotlib.collections import QuadMesh
    from matplotlib.path import Path as PlotPath
    from shapely.plotting import patch_from_polygon

    geometry = layers["basins"].geometry.union_all()
    polygons = (
        list(geometry.geoms) if geometry.geom_type == "MultiPolygon" else [geometry]
    )
    clip_path = PlotPath.make_compound_path(
        *(patch_from_polygon(polygon).get_path() for polygon in polygons)
    )

    def clip_maps(fig):
        for ax in fig.axes:
            if np.allclose(ax.get_xlim(), frame.extent[:2]) and np.allclose(
                ax.get_ylim(), frame.extent[2:]
            ):
                for artist in ax.collections:
                    if isinstance(artist, QuadMesh):
                        artist.set_clip_path(clip_path, ax.transData)

    loaded = []
    for member in inventory["members"]:
        if scenarios and member["scenario"] not in scenarios:
            continue
        path = grids / member["path"]
        if not path.resolve().is_relative_to(grids.resolve()):
            raise ValueError(
                "spatial diagnostic member path escapes its retained directory"
            )
        if member.get("sha256") and file_sha256(path) != member["sha256"]:
            raise ValueError(f"retained spatial diagnostic is damaged: {path.name}")
        with xr.open_dataset(path) as ds:
            loaded.append((member, ds.load()))

    cells = {}
    for identity, ds in loaded:
        if identity["model"] not in cells:
            field = next(
                ds[name] for name in ("temp_annual", "precip_annual") if name in ds
            )
            cells[identity["model"]] = basin_cells(field, geometry)
    if cells and (median := float(np.median(list(cells.values())))) < MIN_MAP_CELLS:
        reason = (
            f"median model has {median:g} native cell{'' if median == 1 else 's'} "
            "intersecting the basin, "
            f"fewer than the {MIN_MAP_CELLS} spatial change maps require"
        )
        log_row(f"Spatial change maps skipped: {reason}", module="projection_plots")
        loaded_windows = {identity["window_id"] for identity, _ in loaded}
        windows = [w["window_id"] for w in record["windows"]]
        return [
            {"path": f"{period_folder(w)}/cmip6_*_change_map_*.png", "reason": reason}
            for w in dict.fromkeys(windows)
            if w in loaded_windows
        ]

    def raster(field):
        x = next(name for name in ("longitude", "lon", "x") if name in field.dims)
        y = next(name for name in ("latitude", "lat", "y") if name in field.dims)
        return RasterMap(
            field.transpose(y, x).values,
            midpoint_edges(field[x].values),
            midpoint_edges(field[y].values),
        )

    for window in record["windows"]:
        folder = period_folder(window["window_id"])
        members = [
            (identity, ds)
            for identity, ds in loaded
            if identity["window_id"] == window["window_id"]
        ]
        if not members:
            continue
        models = sorted({identity["model"] for identity, _ in members})
        scenario_names = sorted({identity["scenario"] for identity, _ in members})
        grouped = {}
        for identity, ds in members:
            grouped.setdefault((identity["model"], identity["scenario"]), []).append(ds)
        span = "{}–{} relative to {}–{}".format(*window["used"], *window["reference"])
        for variable in ("temp", "precip"):
            if not any(f"{variable}_annual" in ds for _, ds in members):
                continue
            summaries = {
                key: xr.concat(values, "member_sample", join="exact").median(
                    "member_sample", skipna=True
                )
                for key, values in grouped.items()
            }
            unit = "°C" if variable == "temp" else "%"
            name = "temperature" if variable == "temp" else "precipitation"
            for period in ("annual", "monthly"):
                key = f"{variable}_{period}"
                finite = np.concatenate(
                    [ds[key].values.ravel() for ds in summaries.values() if key in ds]
                )
                finite = finite[np.isfinite(finite)]
                if not len(finite):
                    continue
                limit = max(float(np.abs(finite).max()), 0.01)
                bounds = MaxNLocator(nbins=8, symmetric=True).tick_values(-limit, limit)
                cmap = _cmap(variable)
                scale = MapScale(
                    unit,
                    bounds,
                    bounds,
                    cmap(np.linspace(0, 1, len(bounds) - 1)),
                    cmap(0.0),
                    cmap(1.0),
                    "#dddddd",
                    "available",
                )
                if period == "annual":
                    matrices, titles = [], []
                    for model in models:
                        row, labels = [], []
                        template = next(
                            ds for (m, _), ds in summaries.items() if m == model
                        )
                        for scenario in scenario_names:
                            ds = summaries.get((model, scenario))
                            value = (
                                ds[key]
                                if ds is not None and key in ds
                                else xr.full_like(template[key], np.nan)
                            )
                            row.append(raster(value))
                            labels.append("" if ds is not None else "No members")
                        matrices.append(row)
                        titles.append(labels)
                    figures = draw_raster_matrix(
                        matrices,
                        [m.rsplit("/", 1)[-1] for m in models],
                        [scenario_label(s) for s in scenario_names],
                        titles,
                        frame,
                        scale,
                        overlays,
                        colorbar_title=f"Change ({unit})",
                    )
                    for page, fig in enumerate(figures, 1):
                        clip_maps(fig)
                        counts = {
                            f"{m}/{s}": len(values)
                            for (m, s), values in grouped.items()
                        }
                        publish(
                            fig,
                            f"{folder}/cmip6_{variable}_annual_change_map_basin{_page(page, figures)}.png",
                            f"Annual {name} change ({unit}) on each model's native grid, {span}; rows: models, "
                            "columns: scenarios; cell-wise median of paired members. Grey: unavailable. "
                            f"Page {page}/{len(figures)}.",
                            window,
                            member_counts=counts,
                        )
                else:
                    for (model, scenario), ds in summaries.items():
                        if key not in ds:
                            continue
                        panels = [
                            raster(ds[key].sel(month=month)) for month in range(1, 13)
                        ]
                        figures = draw_raster_panels(
                            panels,
                            MONTH_ABBR,
                            frame,
                            scale,
                            overlays,
                            colorbar_title=f"Change ({unit})",
                        )
                        for page, fig in enumerate(figures, 1):
                            clip_maps(fig)
                            publish(
                                fig,
                                f"{folder}/cmip6_{variable}_monthly_change_map_{_token(model.rsplit('/', 1)[-1])}_{_token(scenario)}_basin{_page(page, figures)}.png",
                                f"Monthly {name} change ({unit}) on the native grid, {model}, {scenario_label(scenario)}, {span}; "
                                f"cell-wise median of {plural(len(grouped[(model, scenario)]), 'member')}. "
                                "Dry-reference or incomplete cells are unavailable, not zero. "
                                f"Page {page}/{len(figures)}.",
                                window,
                            )
    return []
