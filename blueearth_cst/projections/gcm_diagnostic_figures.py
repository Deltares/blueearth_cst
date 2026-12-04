"""Default spatial GCM diagnostics, independent of scenario generation."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator

from blueearth_cst.climate_analysis.diagnostic_figures import plural
from blueearth_cst.plotting.fundamentals import MONTH_ABBR
from blueearth_cst.plotting.preset import active, use_preset
from blueearth_cst.projections.grid_weights import midpoint_edges
from blueearth_cst.projections.projection_analysis import (
    ROBUST_SIGN_FRACTION,
    median_sign_share,
    signs_agree,
)
from blueearth_cst.projections.projection_figures import period_folder, scenario_label
from blueearth_cst.shared.plot_colors import (
    IPCC_DIVERGING_COLORS,
)
from blueearth_cst.shared.plot_preset import CST_PRESET
from blueearth_cst.shared.provenance import file_sha256
from blueearth_cst.shared.snake_utils import log_row, save_figure

#: Native-grid change maps need the median model to resolve at least this many
#: native cells intersecting the basin; coarser grids give a few blocks that
#: read as spatial structure they do not carry.
MIN_MAP_CELLS = 4

#: Model-agreement maps: the common grid's spacing (degrees; AR6 uses 1° for
#: CMIP6 ensemble maps, so never finer), the share of a common cell a model's
#: finite native cells must cover to contribute, and the contributing models a
#: cell needs before agreement is stated.
AGREEMENT_GRID_DEGREES = 1.0
MIN_CELL_COVER = 0.5
MIN_AGREEMENT_MODELS = 3
#: Low-agreement hatching (AR6 approach B): thin dark diagonal lines over a
#: wider white line, because a plain dark line is lost on the darkest teal and
#: blue classes.
AGREEMENT_HATCH = "///"
MISSING_GREY = "#dddddd"
#: Agreement-map panels wrap in at most two columns, each map at most this tall.
AGREEMENT_COLUMNS = 2
AGREEMENT_MAX_MAP_MM = 70.0


def _token(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def _count_range(counts) -> str:
    """``12`` or ``10–12``: the spread of contributing-model counts."""
    low, high = int(np.min(counts)), int(np.max(counts))
    return f"{low}" if low == high else f"{low}–{high}"


def _page(page: int, figures: list) -> str:
    """WF0 pagination: `_page_NN` only when a product spans several pages."""
    return f"_page_{page:02d}" if len(figures) > 1 else ""


def _dims(field):
    x = next(name for name in ("longitude", "lon", "x") if name in field.dims)
    y = next(name for name in ("latitude", "lat", "y") if name in field.dims)
    return x, y


def _cells_over(xs, ys, basin) -> np.ndarray:
    """(lat, lon) mask of the boxes between edges ``xs``/``ys`` overlapping ``basin``.

    A box only touching the outline does not count: the overlap area must
    exceed ``1e-9`` of the box. Only boxes crossing the outline need that
    area; boxes inside it count and boxes clear of it do not.
    """
    import shapely

    def bounds(edges):
        edges = np.asarray(edges, dtype=float)
        return np.minimum(edges[:-1], edges[1:]), np.maximum(edges[:-1], edges[1:])

    (x0, x1), (y0, y1) = bounds(xs), bounds(ys)
    boxes = shapely.box(
        x0[None, :], y0[:, None], x1[None, :], y1[:, None]
    )  # (lat, lon)
    shapely.prepare(basin)  # in place; speeds the predicates, changes nothing else
    mask = shapely.intersects(basin, boxes)
    edge = mask & ~shapely.contains_properly(basin, boxes)
    overlap = shapely.area(shapely.intersection(boxes[edge], basin))
    mask[edge] = overlap > 1e-9 * shapely.area(boxes[edge])
    return mask


def basin_cells(field, basin) -> int:
    """Native cells of a lat/lon field whose drawn box overlaps the basin.

    Uses the boxes the maps draw (``midpoint_edges``), in the basin's
    EPSG:4326 coordinates; a box only touching the outline does not count.
    """
    x, y = _dims(field)
    xs, ys = midpoint_edges(field[x].values), midpoint_edges(field[y].values)
    return int(_cells_over(xs, ys, basin).sum())


def degree_grid(extent, step=AGREEMENT_GRID_DEGREES):
    """Whole-degree cell edges (longitude, latitude) covering a map extent."""
    west, east, south, north = extent

    def edges(low, high):
        return np.arange(
            np.floor(low / step) * step, np.ceil(high / step) * step + step / 2, step
        )

    return edges(west, east), edges(south, north)


def _overlaps(target, native, sine=False):
    """Overlap of each target interval with each native one (target × native).

    In degrees, or with ``sine`` as the difference of sin(latitude), so that a
    longitude overlap times a latitude overlap is the spherical overlap area.
    """
    t_lo, t_hi = (
        np.minimum(target[:-1], target[1:]),
        np.maximum(target[:-1], target[1:]),
    )
    n_lo, n_hi = (
        np.minimum(native[:-1], native[1:]),
        np.maximum(native[:-1], native[1:]),
    )
    lo = np.maximum(t_lo[:, None], n_lo[None, :])
    hi = np.minimum(t_hi[:, None], n_hi[None, :])
    if sine:
        lo, hi = (np.sin(np.deg2rad(np.clip(v, -90, 90))) for v in (lo, hi))
    return np.clip(hi - lo, 0, None)


def remap_by_overlap(field, lon_edges, lat_edges) -> np.ndarray:
    """Area-weighted mean of a native lat/lon field on a regular target grid.

    Native cell edges are the maps' ``midpoint_edges``; weights are spherical
    overlap areas, consistent with ``grid_weights``. Missing native cells drop
    out of both the sum and the covered area, and a target cell is NaN unless
    finite native cells cover at least ``MIN_CELL_COVER`` of it. Native
    longitudes are shifted by whole turns to the target's convention. Returns
    a (lat, lon) array for ascending ``lat_edges`` and ``lon_edges``.
    """
    x, y = _dims(field)
    values = field.transpose(y, x).values.astype(float)
    lon = field[x].values.astype(float)
    turn = 360.0 * np.round((np.mean(lon_edges) - np.mean(lon)) / 360.0)
    o_lon = _overlaps(lon_edges, midpoint_edges(lon) + turn)
    o_lat = _overlaps(lat_edges, midpoint_edges(field[y].values), sine=True)
    finite = np.isfinite(values)
    covered = o_lat @ finite.astype(float) @ o_lon.T
    total = o_lat @ np.where(finite, values, 0.0) @ o_lon.T
    area = np.outer(np.diff(np.sin(np.deg2rad(lat_edges))), np.diff(lon_edges))
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = total / covered
    return np.where(covered >= MIN_CELL_COVER * area, mean, np.nan)


def model_agreement(stack):
    """Per cell of a (model, lat, lon) stack: models, median and sign agreement.

    Uses the sign-agreement table's convention (`median_sign_share`) and its
    80% criterion; cells with fewer than ``MIN_AGREEMENT_MODELS`` finite
    models get a NaN median and no agreement.
    """
    stack = np.asarray(stack, dtype=float)
    count = np.isfinite(stack).sum(axis=0)
    median = np.full(count.shape, np.nan)
    agree = np.zeros(count.shape, dtype=bool)
    for cell in zip(*np.nonzero(count >= MIN_AGREEMENT_MODELS), strict=True):
        median[cell], _, share = median_sign_share(stack[(slice(None), *cell)])
        agree[cell] = signs_agree(share)
    return count, median, agree


def _cmap(variable: str):
    return LinearSegmentedColormap.from_list(variable, IPCC_DIVERGING_COLORS[variable])


def _change_scale(variable, values):
    """The change maps' symmetric classed ramp over the finite ``values``."""
    from blueearth_cst.plotting.prepared_maps import MapScale

    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    limit = max(float(np.abs(finite).max()), 0.01)
    bounds = MaxNLocator(nbins=8, symmetric=True).tick_values(-limit, limit)
    cmap = _cmap(variable)
    return MapScale(
        "°C" if variable == "temp" else "%",
        bounds,
        bounds,
        cmap(np.linspace(0, 1, len(bounds) - 1)),
        cmap(0.0),
        cmap(1.0),
        MISSING_GREY,
        "available",
    )


def _agreement_scale(variable, values):
    """IPCC AR6 diverging classes for the agreement map, one half when one sign occurs.

    Zero is a class boundary. When every value shares one sign, the classes run
    from zero over that half only; otherwise the scale is symmetric. Class
    colours sample the AR6 map (``prec_div`` or ``temp_div``) at each class
    centre on a range symmetric about zero, so the half shown keeps the map's
    colours for those values.
    """
    from blueearth_cst.plotting.prepared_maps import MapScale

    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    low, high = float(finite.min()), float(finite.max())
    limit = max(abs(low), abs(high), 0.01)
    if low >= 0 and high > 0:
        bounds = MaxNLocator(nbins=8).tick_values(0, limit)
    elif high <= 0 and low < 0:
        bounds = MaxNLocator(nbins=8).tick_values(-limit, 0)
    else:
        bounds = MaxNLocator(nbins=8, symmetric=True).tick_values(-limit, limit)
    top = float(np.abs(bounds).max())
    cmap = LinearSegmentedColormap.from_list(
        f"ipcc_{variable}", IPCC_DIVERGING_COLORS[variable]
    )
    centres = (bounds[:-1] + bounds[1:]) / 2
    return MapScale(
        "°C" if variable == "temp" else "%",
        bounds,
        bounds,
        cmap(0.5 + centres / (2 * top)),
        cmap(0.5 + bounds[0] / (2 * top)),
        cmap(0.5 + bounds[-1] / (2 * top)),
        MISSING_GREY,
        "available",
    )


def _agreement_preset(frame, panels):
    """The map-panel preset wrapped in two columns, maps at most a set height.

    Four scenarios give 2 × 2, as the combined-periods cloud. The canvas
    narrows only when a tall frame would make maps taller than
    ``AGREEMENT_MAX_MAP_MM``.
    """
    preset = active()
    settings = dict(preset.map_panels)
    columns = min(AGREEMENT_COLUMNS, max(1, panels))
    west, east, south, north = frame.extent
    ratio = frame.aspect * (north - south) / (east - west)
    fixed = (
        2 * settings["outer_padding_mm"]
        + settings["key_space_mm"]
        + (columns - 1) * settings["horizontal_gap_mm"]
    )
    widest = columns * AGREEMENT_MAX_MAP_MM / ratio + fixed
    settings.update(columns=columns, width_mm=min(settings["width_mm"], widest))
    return replace(preset, map_panels=settings)


def _hatch(ax, x0, y0, width, height, clip):
    """Low-agreement hatching of one cell, clipped to the basin."""
    for color, linewidth in (("white", 1.5), (active().colors["ink"], 0.5)):
        patch = Rectangle(
            (x0, y0),
            width,
            height,
            facecolor="none",
            edgecolor=color,
            hatch=AGREEMENT_HATCH,
            lw=0,
            zorder=1.5,
        )
        patch.set_hatch_linewidth(linewidth)
        patch.set_clip_path(clip, ax.transData)
        ax.add_patch(patch)


def _key_band(fig, handles, height_mm=6.0):
    """Fit the agreement key below the panels without resizing the maps."""
    width, height = fig.get_size_inches()
    preset = active()
    padding = preset.map_panels["outer_padding_mm"] / 25.4
    renderer = fig.canvas.get_renderer()
    for columns in range(len(handles), 0, -1):
        legend = fig.legend(
            handles=handles,
            loc="lower left",
            ncols=columns,
            frameon=False,
            borderaxespad=0,
            handlelength=2.2,
            handleheight=1.2,
            fontsize=preset.fonts["tick"],
            labelcolor=preset.colors["ink"],
        )
        bounds = legend.get_window_extent(renderer).transformed(
            fig.dpi_scale_trans.inverted()
        )
        if bounds.width <= width - 2 * padding or columns == 1:
            break
        legend.remove()
    # Very tall basins can produce a canvas narrower than a single key entry.
    new_width = max(width, bounds.width + 2 * padding)
    extra = max(height_mm / 25.4, bounds.height + 0.8 * padding)
    positions = [ax.get_position().bounds for ax in fig.axes]
    fig.set_size_inches(new_width, height + extra)
    for ax, (x, y, w, h) in zip(fig.axes, positions, strict=True):
        ax.set_position(
            (
                (x * width + (new_width - width) / 2) / new_width,
                (y * height + extra) / (height + extra),
                w * width / new_width,
                h * height / (height + extra),
            )
        )
    legend.set_bbox_to_anchor((padding / new_width, 0.4 * padding / (height + extra)))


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
    """Render the GCM change maps; return them and the products omitted.

    Native-grid map pages preserve model/scenario identity. Members are
    summarized by a cell-wise median within a model/scenario only. Native grids
    differ across models and are never interpolated onto a false common fine
    grid. The stated exception is the model-agreement map, which remaps each
    model by overlap area onto a common 1° grid, no finer than typical model
    resolution, to compare models cell by cell; it is drawn for every basin,
    while the native-grid maps need ``MIN_MAP_CELLS``.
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

    prepared = []
    for window in record["windows"]:
        members = [
            (identity, ds)
            for identity, ds in loaded
            if identity["window_id"] == window["window_id"]
        ]
        if not members:
            continue
        grouped = {}
        for identity, ds in members:
            grouped.setdefault((identity["model"], identity["scenario"]), []).append(ds)
        summaries = {
            key: xr.concat(values, "member_sample", join="exact").median(
                "member_sample", skipna=True
            )
            for key, values in grouped.items()
        }
        prepared.append((window, members, grouped, summaries))

    def span_of(window):
        return "{}–{} relative to {}–{}".format(*window["used"], *window["reference"])

    # The agreement map is drawn for every basin, before the native-grid gate.
    skipped = []
    lon_edges, lat_edges = degree_grid(frame.extent)
    over_basin = _cells_over(lon_edges, lat_edges, geometry)
    for window, members, _, summaries in prepared:
        folder = period_folder(window["window_id"])
        scenario_names = sorted({identity["scenario"] for identity, _ in members})
        for variable in ("temp", "precip"):
            key = f"{variable}_annual"
            if not any(key in ds for _, ds in members):
                continue
            relative = f"{folder}/cmip6_{variable}_annual_agreement_map_basin"
            panels = {}
            for scenario in scenario_names:
                stack = [
                    remap_by_overlap(ds[key], lon_edges, lat_edges)
                    for (_, s), ds in sorted(summaries.items())
                    if s == scenario and key in ds
                ]
                if stack:
                    panels[scenario] = model_agreement(stack)
            drawn = {
                s: (count[over_basin & np.isfinite(median)], median, agree)
                for s, (count, median, agree) in panels.items()
            }
            if not any(len(n) for n, _, _ in drawn.values()):
                skipped.append(
                    {
                        "path": f"{relative}.png",
                        "reason": "no 1° cell over the basin is covered by "
                        f"{MIN_AGREEMENT_MODELS} or more models",
                    }
                )
                continue
            scale = _agreement_scale(
                variable,
                np.concatenate([m[over_basin] for _, m, _ in drawn.values()]),
            )
            shape = over_basin.shape
            fields = {
                s: drawn[s][1] if s in drawn else np.full(shape, np.nan)
                for s in scenario_names
            }
            titles = [
                scenario_label(s)
                if s in drawn and len(drawn[s][0])
                else f"{scenario_label(s)}: unavailable"
                for s in scenario_names
            ]
            with use_preset(
                _agreement_preset(frame, len(scenario_names)), rcparams=False
            ):
                figures = draw_raster_panels(
                    [
                        RasterMap(fields[s], lon_edges, lat_edges)
                        for s in scenario_names
                    ],
                    titles,
                    frame,
                    scale,
                    overlays,
                    colorbar_title=f"Change ({scale.units})",
                )
            hatched = {
                s: np.isfinite(fields[s]) & ~drawn[s][2] & over_basin for s in drawn
            }
            order = iter(scenario_names)
            no_cells = np.zeros(shape, dtype=bool)
            for page, fig in enumerate(figures, 1):
                for ax in fig.axes:
                    if not np.allclose(ax.get_xlim(), frame.extent[:2]):
                        continue
                    scenario = next(order)
                    for j, i in zip(
                        *np.nonzero(hatched.get(scenario, no_cells)), strict=True
                    ):
                        _hatch(
                            ax,
                            lon_edges[i],
                            lat_edges[j],
                            lon_edges[i + 1] - lon_edges[i],
                            lat_edges[j + 1] - lat_edges[j],
                            clip_path,
                        )
                clip_maps(fig)
                ink = active().colors["ink"]
                colour = Patch(
                    facecolor="white",
                    edgecolor=ink,
                    lw=0.4,
                    label="Colour: high model agreement "
                    f"(≥{ROBUST_SIGN_FRACTION:.0%} of models agree on the sign of change)",
                )
                hatch = Patch(
                    facecolor="white",
                    edgecolor=ink,
                    hatch=AGREEMENT_HATCH,
                    lw=0.4,
                    label="Diagonal lines: low model agreement "
                    f"(<{ROBUST_SIGN_FRACTION:.0%})",
                )
                grey = Patch(
                    facecolor=MISSING_GREY,
                    label=f"Fewer than {MIN_AGREEMENT_MODELS} models",
                )
                missing = any(
                    (over_basin & ~np.isfinite(fields[s])).any() for s in scenario_names
                )
                _key_band(fig, [colour, hatch, *([grey] if missing else [])])
                support = "; ".join(
                    f"{scenario_label(s)} {_count_range(drawn[s][0])}"
                    for s in scenario_names
                    if s in drawn and len(drawn[s][0])
                )
                unit = scale.units
                half = (
                    ""
                    if scale.boundaries[0] < 0 < scale.boundaries[-1]
                    else "; every value is "
                    + ("an increase" if scale.boundaries[0] >= 0 else "a decrease")
                    + ", so the scale shows only that half of the map, from zero"
                )
                publish(
                    fig,
                    f"{relative}{_page(page, figures)}.png",
                    f"Annual {'temperature' if variable == 'temp' else 'precipitation'} "
                    f"change ({unit}), {span_of(window)}, on a common 1° "
                    "latitude–longitude grid: each model's cell-wise median of paired "
                    "members is remapped from its native grid by spherical overlap "
                    "area, and a model contributes to a cell that its finite native "
                    f"cells cover by at least {MIN_CELL_COVER:.0%}. Colour: multi-model "
                    "median, one value per model, on the IPCC AR6 WGI "
                    f"{'temp_div' if variable == 'temp' else 'prec_div'} colour map "
                    f"(IPCC-WG1/colormaps){half}; contributing models per cell over "
                    f"the basin: {support}. Colour alone: high model agreement "
                    f"(≥{ROBUST_SIGN_FRACTION:.0%} of contributing models agree on the "
                    "sign of the median); diagonal lines: low model agreement "
                    f"(<{ROBUST_SIGN_FRACTION:.0%}), the simple approach B of IPCC AR6 "
                    "WGI Cross-Chapter Box Atlas.1. Grey: unavailable, fewer than "
                    f"{MIN_AGREEMENT_MODELS} contributing models. Each 1° cell covers a "
                    "different area from the basin as a whole, so its sign agreement can "
                    "differ from the basin-mean classes of the robustness matrix. "
                    "Agreement is not significance. "
                    f"Page {page}/{len(figures)}.",
                    window,
                    model_counts={
                        s: [int(drawn[s][0].min()), int(drawn[s][0].max())]
                        for s in scenario_names
                        if s in drawn and len(drawn[s][0])
                    },
                )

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
            f"fewer than the {MIN_MAP_CELLS} native-grid change maps require"
        )
        log_row(f"Native-grid change maps skipped: {reason}", module="projection_plots")
        return skipped + [
            {"path": f"{period_folder(w)}/cmip6_*_change_map_*.png", "reason": reason}
            for w in dict.fromkeys(window["window_id"] for window, *_ in prepared)
        ]

    def raster(field):
        x, y = _dims(field)
        return RasterMap(
            field.transpose(y, x).values,
            midpoint_edges(field[x].values),
            midpoint_edges(field[y].values),
        )

    for window, members, grouped, summaries in prepared:
        folder = period_folder(window["window_id"])
        models = sorted({identity["model"] for identity, _ in members})
        scenario_names = sorted({identity["scenario"] for identity, _ in members})
        span = span_of(window)
        for variable in ("temp", "precip"):
            if not any(f"{variable}_annual" in ds for _, ds in members):
                continue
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
                scale = _change_scale(variable, finite)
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
    return skipped
