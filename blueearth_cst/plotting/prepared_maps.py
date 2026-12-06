"""Draw prepared geographic rasters without workflow IO or scientific preparation.

The map template (``blueearth_cst/plotting/docs/cst-style.md``, Spatial map template).
The caller supplies common frame, ticks, resolved colors and loaded GeoJSON
features (``basins``, ``divides``, ``rivers``, ``locations``), and owns style
context, captions, backend selection and export. Feature styling comes from the
active preset's ``maps`` tokens.
"""

import math
import textwrap
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import BoundaryNorm, ListedColormap, to_rgba
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.legend import Legend
from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea, TextArea, VPacker
from matplotlib.patches import Patch, PathPatch, Rectangle
from matplotlib.path import Path
from matplotlib.patheffects import Normal, Stroke
from matplotlib.text import Text
from matplotlib.ticker import FuncFormatter
from matplotlib.transforms import Bbox
from numpy.typing import NDArray

from blueearth_cst.plotting.fundamentals import style_colourbar
from blueearth_cst.plotting.location_labels import (
    location_label,
    map_display_label,
    wrap_label,
)
from blueearth_cst.plotting.preset import active

#: Stream-order attribute names, in lookup order (hydromt spells it ``strord``).
RIVER_ORDER_KEYS = ("order", "strord")
#: Kilometres per degree of latitude; longitude scales by cos(latitude).
KM_PER_DEGREE = 111.32

# Side panel geometry, in map-axes fractions (>1 lies right of the frame).
PANEL_LEFT = 1.03
PANEL_GAP = 0.04
#: Locator inset width in the side panel, and inside the map on overview maps;
#: its height keeps it square on the page.
PANEL_LOCATOR_WIDTH = 0.22
MAP_LOCATOR_WIDTH, MAP_LOCATOR_MAX_HEIGHT = 0.28, 0.4
#: Colourbar length, its floor when the locator and title crowd it, and the
#: room its two-line title takes above it.
COLORBAR_HEIGHT, COLORBAR_MIN, COLORBAR_TITLE_ROOM = 0.7, 0.25, 0.12
#: Smallest key text a class legend shrinks to before warning (pt).
MIN_KEY_FONT = 4.0
#: Clear space a key keeps between neighbouring tick labels before it shows
#: every second tick only (mm).
KEY_LABEL_GAP_MM = 0.6
MISSING_LABEL = "No data"

# Maximum physical map frame; keys and coordinate labels extend the canvas.
MAP_WIDTH_MM, MAP_HEIGHT_MM = 150.0, 95.0
MAP_PADDING_MM = 3.0
# Minimum side-panel width beyond the frame (locator or widest usual key), so a
# basin's single maps share one canvas width; wider content still extends it.
SIDE_PANEL_MM = 34.0

#: Point-label offsets (pt) in preference order: a near ring, then a wider one
#: so a position clear of markers, labels and linework usually exists.
LABEL_OFFSETS = (
    (8, 8),
    (-8, 8),
    (8, -8),
    (-8, -8),
    (16, 0),
    (-16, 0),
    (0, 16),
    (0, -16),
    (24, 16),
    (-24, 16),
    (24, -16),
    (-24, -16),
    (36, 0),
    (-36, 0),
    (0, 30),
    (0, -30),
    (16, 32),
    (-16, 32),
    (16, -32),
    (-16, -32),
    (36, 28),
    (-36, 28),
    (36, -28),
    (-36, -28),
)
#: Label placement penalties: leaving the frame dominates, then covering a
#: marker, label or in-map inset, then covering a river (heavier) or the basin
#: outline/divides (lighter); the offset order breaks ties.
LABEL_OUTSIDE_PENALTY = 1000.0
LABEL_OVERLAP_PENALTY = 10.0
LABEL_RIVER_PENALTY = 4.0
LABEL_OUTLINE_PENALTY = 2.0
LABEL_ORDER_PENALTY = 0.01
#: Legend-hidden artist labels that tag overlay linework for label placement.
_RIVER_TAG, _OUTLINE_TAG, _LOCATION_TAG = "_cst_river", "_cst_outline", "_cst_location"


def _map_figure(frame: "MapFrame") -> tuple[Figure, Axes]:
    """Fit the geographic aspect inside a common physical map envelope."""
    west, east, south, north = frame.extent
    ratio = frame.aspect * (north - south) / (east - west)
    width = min(MAP_WIDTH_MM, MAP_HEIGHT_MM / ratio) / 25.4
    height = width * ratio
    fig = plt.figure(figsize=(width + 1, height + 1), layout="none")
    ax = fig.add_axes(
        (
            0.5 / (width + 1),
            0.5 / (height + 1),
            width / (width + 1),
            height / (height + 1),
        )
    )
    return fig, ax


def _fit_map_canvas(fig: Figure, ax: Axes, side_panel: bool = False) -> None:
    """Measure decorations and extend the canvas without resizing the map.

    With ``side_panel`` the right edge sits at least ``SIDE_PANEL_MM`` beyond
    the frame, so maps of one basin share a canvas width whatever their key or
    locator; content wider than that still extends the canvas.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    frame = ax.get_window_extent(renderer).transformed(fig.dpi_scale_trans.inverted())
    bounds = ax.get_tightbbox(renderer).transformed(fig.dpi_scale_trans.inverted())
    if side_panel and bounds.x1 < frame.x1 + SIDE_PANEL_MM / 25.4:
        # A transparent strip to the panel's minimum edge: tight-cropped
        # exports measure artists, so empty canvas alone would be trimmed.
        reach = SIDE_PANEL_MM / 25.4 / frame.width
        ax.add_patch(
            Rectangle(
                (1.0, 0.0),
                reach,
                1e-3,
                transform=ax.transAxes,
                fill=False,
                edgecolor="none",
                clip_on=False,
            )
        )
        right = frame.x1 + SIDE_PANEL_MM / 25.4
        bounds = Bbox.from_extents(bounds.x0, bounds.y0, right, bounds.y1)
    padding = MAP_PADDING_MM / 25.4
    width, height = bounds.width + 2 * padding, bounds.height + 2 * padding
    fig.set_size_inches(width, height)
    ax.set_position(
        (
            (frame.x0 - bounds.x0 + padding) / width,
            (frame.y0 - bounds.y0 + padding) / height,
            frame.width / width,
            frame.height / height,
        )
    )
    fig.canvas.draw()


@dataclass(frozen=True)
class MapFrame:
    """Common west/east/south/north viewport and explicit geographic display."""

    extent: tuple[float, float, float, float]
    longitude_ticks: Sequence[float]
    latitude_ticks: Sequence[float]
    aspect: float


@dataclass(frozen=True)
class MapScale:
    """Resolved continuous classes; unavailable scales have no boundaries/ticks.

    ``extend`` names the sides permitted to show an extension (``both``,
    ``min``, ``max`` or ``neither``); values beyond a permitted side take the
    under/over colour. The colourbar draws a pointed extension only on a
    permitted side that some drawn finite cell lies strictly beyond (see
    ``key_extend``). With ``neither`` values beyond the outer boundaries fall
    into the end classes.
    """

    units: str
    boundaries: Sequence[float]
    ticks: Sequence[float]
    colors: Sequence[Any]
    under_color: Any
    over_color: Any
    missing_color: Any
    status: str
    extend: str = "both"


@dataclass(frozen=True)
class MapClasses:
    """Nominal classes: raster values are ``codes``, keyed by ``labels``.

    Only classes present in the drawn area enter the key, and of those only
    classes covering at least ``key_min_share`` of the drawn classified cells
    (smaller ones are still drawn; ``unkeyed_classes`` names them for the
    caption). Codes the table does not declare draw in ``unclassified_color``
    and are keyed as such.
    """

    title: str
    codes: Sequence[float]
    colors: Sequence[Any]
    labels: Sequence[str]
    missing_color: Any
    unclassified_color: Any = "#bdbdbd"
    unclassified_label: str = "Unclassified"
    alpha: float = 1.0
    key_min_share: float = 0.0


@dataclass(frozen=True)
class LocatorMap:
    """A "where is this" inset from supplied basemap features.

    ``window`` is west/east/south/north; ``land`` holds polygon features,
    ``borders`` line features and ``places`` ``(x, y, name)`` tuples. The main
    map's frame is outlined on it.
    """

    window: tuple[float, float, float, float]
    land: Sequence[Mapping[str, Any]] = ()
    borders: Sequence[Mapping[str, Any]] = ()
    places: Sequence[tuple[float, float, str]] = ()
    country_label: tuple[float, float, str] | None = None

    @property
    def display_extent(self):
        """Geographic extent of the fixed, square locator panel."""
        west, east, south, north = self.window
        half = (north - south) / (2 * math.cos(math.radians((south + north) / 2)))
        centre = (west + east) / 2
        return (centre - half, centre + half, south, north)


@dataclass(frozen=True)
class RasterMap:
    """Native latitude × longitude values and one-more-element cell-edge arrays.

    ``rgba`` optionally replaces the classified fill with an adapter-prepared
    image of the same rows and columns (a hillshaded relief), drawn over the
    classes; transparent pixels show the classes or missing colour beneath.
    The key still comes from the scale.
    """

    values: NDArray[np.number]
    longitude_edges: NDArray[np.number]
    latitude_edges: NDArray[np.number]
    inside: NDArray[np.bool_] | None = None
    cell_edges: bool = True
    rgba: NDArray[np.floating] | None = None


class _ClosedUpperBoundaryNorm(BoundaryNorm):
    """Keep the final endpoint in the last class; strict excess stays over-range."""

    def __call__(self, value: Any, clip: bool | None = None) -> Any:
        result = super().__call__(value, clip)
        closed = np.ma.where(
            np.ma.asarray(value) == self.boundaries[-1], self.Ncmap - 1, result
        )
        return closed[()] if np.ndim(value) == 0 else closed


def _numeric_vector(value: Any, name: str) -> NDArray[np.number]:
    array = np.asanyarray(value)
    if (
        array.ndim != 1
        or not np.issubdtype(array.dtype, np.number)
        or np.iscomplexobj(array)
        or not np.isfinite(array).all()
        or np.ma.getmaskarray(array).any()
    ):
        raise ValueError(f"{name} must be a finite unmasked numeric vector")
    return array


def _validate(
    raster: RasterMap, frame: MapFrame, scale: "MapScale | MapClasses"
) -> None:
    values = np.asanyarray(raster.values)
    if (
        values.ndim != 2
        or 0 in values.shape
        or not np.issubdtype(values.dtype, np.number)
        or np.iscomplexobj(values)
    ):
        raise ValueError("Raster values must be a nonempty numeric 2D array")
    for edges, name, length in (
        (raster.longitude_edges, "longitude edges", values.shape[1] + 1),
        (raster.latitude_edges, "latitude edges", values.shape[0] + 1),
    ):
        array = _numeric_vector(edges, name)
        if len(array) != length:
            raise ValueError(f"{name} must contain {length} values")
        steps = np.diff(array.astype(np.float64))
        precision = (
            2 * float(np.max(np.abs(np.spacing(array))))
            if np.issubdtype(array.dtype, np.floating)
            else 0
        )
        if not (np.all(steps > 0) or np.all(steps < 0)):
            raise ValueError(f"{name} must describe a monotonic grid")
        # pcolormesh honors native nonuniform cell edges (e.g. Gaussian GCM
        # latitudes). Only the optional imshow RGBA overlay needs equal spacing.
        if raster.rgba is not None and not np.allclose(
            steps, steps[0], rtol=0, atol=precision
        ):
            raise ValueError(f"{name} must describe a regular grid for an RGBA overlay")
    if raster.inside is not None:
        inside = np.asanyarray(raster.inside)
        if (
            inside.shape != values.shape
            or inside.dtype != np.dtype(bool)
            or np.ma.getmaskarray(inside).any()
        ):
            raise ValueError("inside must be an unmasked boolean array matching values")
    if not isinstance(raster.cell_edges, bool):
        raise ValueError("cell_edges must be boolean")
    if raster.rgba is not None and np.shape(raster.rgba) != (*values.shape, 4):
        raise ValueError("rgba must be a rows × columns × 4 array matching values")
    extent = _numeric_vector(frame.extent, "frame extent")
    if len(extent) != 4:
        raise ValueError("Frame extent must contain west/east/south/north")
    west, east, south, north = extent
    if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
        raise ValueError("Frame must be geographic and not cross the antimeridian")
    if not np.isfinite(frame.aspect) or frame.aspect <= 0:
        raise ValueError("Frame aspect must be finite and positive")
    for ticks, name, low, high in (
        (frame.longitude_ticks, "longitude ticks", west, east),
        (frame.latitude_ticks, "latitude ticks", south, north),
    ):
        array = _numeric_vector(ticks, name)
        if not np.all(np.diff(array) > 0) or np.any((array < low) | (array > high)):
            raise ValueError(f"{name} must increase within the closed frame")
    if isinstance(scale, MapClasses):
        codes = _numeric_vector(scale.codes, "class codes")
        if (
            len(set(codes.tolist())) != len(codes)
            or len(scale.colors) != len(codes)
            or len(scale.labels) != len(codes)
        ):
            raise ValueError("Classes need distinct codes, one colour and label each")
        for color in (*scale.colors, scale.missing_color, scale.unclassified_color):
            to_rgba(color)
        return
    if not isinstance(scale.units, str) or not scale.units:
        raise ValueError("Map scale units must be a nonempty string")
    if scale.extend not in {"both", "min", "max", "neither"}:
        raise ValueError("Map scale extend must be both, min, max or neither")
    if scale.status not in {"available", "unavailable"}:
        raise ValueError("Map scale status must be available or unavailable")
    boundaries = _numeric_vector(scale.boundaries, "scale boundaries")
    ticks = _numeric_vector(scale.ticks, "scale ticks")
    for color in (
        *scale.colors,
        scale.under_color,
        scale.over_color,
        scale.missing_color,
    ):
        to_rgba(color)
    if scale.status == "unavailable":
        if len(boundaries) or len(ticks) or len(scale.colors):
            raise ValueError("Unavailable scales must have no classes or ticks")
    elif (
        len(boundaries) < 2
        or not np.all(np.diff(boundaries) > 0)
        or len(scale.colors) != len(boundaries) - 1
        or not np.all(np.diff(ticks) > 0)
        or np.any((ticks < boundaries[0]) | (ticks > boundaries[-1]))
    ):
        raise ValueError(
            "Available scale needs increasing boundaries, one colour per class "
            "and increasing ticks within the boundaries"
        )


def _geometry_lines(geometry: Mapping[str, Any]) -> Sequence[Any]:
    kind, coordinates = geometry["type"], geometry["coordinates"]
    if kind == "Polygon":
        return coordinates
    if kind == "MultiPolygon":
        return [ring for polygon in coordinates for ring in polygon]
    if kind == "LineString":
        return [coordinates]
    return coordinates if kind == "MultiLineString" else []


def _river_order(properties: Mapping[str, Any]) -> float | None:
    for key in RIVER_ORDER_KEYS:
        value = properties.get(key)
        if isinstance(value, (int, float)) and math.isfinite(value):
            return float(value)
    return None


def _draw_rivers(
    ax: Axes, rivers: Sequence[Mapping[str, Any]], scale: float = 1.0
) -> None:
    """Blue reaches stepped by stream order; thin reaches first, round joins.

    The layer's lowest order takes the first step and orders past the last
    step reuse it. A layer without an order attribute draws one uniform weight.
    """
    maps = active().maps
    orders = [_river_order(f.get("properties") or {}) for f in rivers]
    known = [order for order in orders if order is not None]
    lowest = min(known) if known else 0.0
    steps = maps["river_order"]
    styled = []
    for feature, order in zip(rivers, orders):
        if order is None:
            width, color = maps["river_width"], maps["river"]
        else:
            width, color = steps[min(max(int(order - lowest), 0), len(steps) - 1)]
        styled.append((width, color, feature))
    # A thin white halo keeps reaches legible over any ramp, blue ones included.
    halo = maps["halo"]
    for width, color, feature in sorted(styled, key=lambda item: item[0]):
        for coordinates in _geometry_lines(feature["geometry"]):
            points = np.asarray(coordinates)
            ax.plot(
                points[:, 0],
                points[:, 1],
                color=color,
                lw=width * scale,
                solid_capstyle="round",
                solid_joinstyle="round",
                zorder=3,
                label=_RIVER_TAG,
                path_effects=[
                    Stroke(
                        linewidth=(width + maps["river_halo_width"]) * scale,
                        foreground=halo,
                        capstyle="round",
                        joinstyle="round",
                    ),
                    Normal(),
                ],
            )


def _draw_overlays(
    ax: Axes,
    overlays: Mapping[str, Sequence[Mapping[str, Any]]],
    scale: float = 1.0,
    point_handles=None,
) -> list[tuple[float, float, str]]:
    """Draw rivers, divides, the basin outline and locations; return labels."""
    maps = active().maps
    halo = maps["halo"]
    _draw_rivers(ax, overlays.get("rivers", []), scale)
    for key, color, width, dashes, zorder in (
        ("divides", maps["divide"], maps["divide_width"], maps["divide_dash"], 4),
        ("basins", maps["basin_outline"], maps["basin_outline_width"], None, 4.5),
    ):
        for feature in overlays.get(key, []):
            for coordinates in _geometry_lines(feature["geometry"]):
                points = np.asarray(coordinates)
                (artist,) = ax.plot(
                    points[:, 0],
                    points[:, 1],
                    color=color,
                    lw=width * scale,
                    zorder=zorder,
                    label=_OUTLINE_TAG,
                )
                if dashes is not None:
                    artist.set_dashes(dashes)
                artist.set_path_effects(
                    [
                        Stroke(
                            linewidth=(width + maps["outline_halo_width"]) * scale,
                            foreground=halo,
                        ),
                        Normal(),
                    ]
                )
    locations = [
        feature
        for feature in overlays.get("locations", [])
        if feature["geometry"]["type"] == "Point"
    ]
    outlet_count = sum(
        (feature.get("properties") or {}).get("location_role") == "automatic_outlet"
        for feature in locations
    )
    outlet_number = 0
    labels = []
    for feature in locations:
        geometry = feature["geometry"]
        x, y = geometry["coordinates"][:2]
        properties = feature.get("properties") or {}
        gauge_type = properties.get("gauge_type")
        kind = gauge_type or (
            "outlet"
            if properties.get("location_role") == "automatic_outlet"
            or properties.get("is_primary")
            else "location"
        )
        symbol, color, size = (
            {"rain": "^", "discharge": "s"}.get(gauge_type, maps["location_marker"]),
            maps["location"],
            maps["location_size"] * scale,
        )
        if point_handles is not None:
            symbol, color = _SPATIAL_POINTS.get(kind, _SPATIAL_POINTS["location"])
            size *= 1.15
        (handle,) = ax.plot(
            x,
            y,
            symbol,
            color=color,
            mec=maps["marker_edge"],
            mew=0.6 * scale,
            ms=size,
            zorder=5,
            label=_LOCATION_TAG,
        )
        if properties.get("location_role") == "automatic_outlet":
            outlet_number += 1
            label = "outlet" if outlet_count == 1 else f"outlet {outlet_number:02d}"
        else:
            label = location_label(properties)
        if point_handles is not None:
            point_handles[kind] = handle
            label = label.removesuffix(" (synthetic)")
            if label.islower() and label != "outlet":
                label = label[:1].upper() + label[1:]
        elif gauge_type:
            label = f"{label} ({gauge_type} gauge)"
        if label:
            labels.append((x, y, label))
    return labels


_SPATIAL_POINTS = {
    "rain": ("^", "#AA3377"),
    "discharge": ("s", "#007A52"),
    "outlet": ("X", "#262626"),
    "location": ("D", "#50445f"),
}
_POINT_LABELS = {
    "rain": "Rain\ngauge",
    "discharge": "Discharge\ngauge",
    "outlet": "Outlet",
    "location": "Reporting\nlocation",
}


def _nice_length(target_km: float) -> float:
    """The largest 1/2/2.5/5 x 10^k kilometres not above ``target_km``."""
    exponent = math.floor(math.log10(target_km))
    for step in (5, 2.5, 2, 1):
        if step * 10**exponent <= target_km:
            return step * 10**exponent
    return 10 ** (exponent - 1) * 5


def _raster_coverage(raster: RasterMap, bounds: Bbox) -> float:
    """Fraction of a data-coordinate box covered by visible raster cells."""
    x, y = np.asarray(raster.longitude_edges), np.asarray(raster.latitude_edges)
    widths = np.minimum(np.maximum(x[:-1], x[1:]), bounds.x1) - np.maximum(
        np.minimum(x[:-1], x[1:]), bounds.x0
    )
    heights = np.minimum(np.maximum(y[:-1], y[1:]), bounds.y1) - np.maximum(
        np.minimum(y[:-1], y[1:]), bounds.y0
    )
    cols, rows = widths > 0, heights > 0
    if raster.inside is None:
        area = heights[rows].sum() * widths[cols].sum()
    else:
        area = (
            heights[rows] @ np.asarray(raster.inside)[np.ix_(rows, cols)] @ widths[cols]
        )
    return float(area / (bounds.width * bounds.height))


def _draw_scale_bar(
    ax: Axes,
    frame: MapFrame,
    raster: RasterMap,
    overlays: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    end_labels: bool = False,
) -> None:
    """Choose an in-frame corner using the scale's rendered footprint."""
    preset = active()
    renderer = ax.figure.canvas.get_renderer()
    pixels_per_point = renderer.points_to_pixels(1)
    west, east, south, north = frame.extent
    km_per_degree = KM_PER_DEGREE * math.cos(math.radians((south + north) / 2))
    width_km = (east - west) * km_per_degree
    length_km = _nice_length(0.25 * width_km)
    distance = f"{length_km:g} km" if length_km >= 1 else f"{length_km * 1000:g} m"
    fontsize = preset.fonts["tick"]
    text_width, _, _ = renderer.get_text_width_height_descent(
        distance, FontProperties(size=fontsize), ismath=False
    )
    width_pt = ax.bbox.width / pixels_per_point
    height_pt = ax.bbox.height / pixels_per_point
    # Shrink the lettering and padding only for unusually narrow or short maps.
    sizing = min(
        1.0,
        width_pt / (text_width / pixels_per_point + 2 * fontsize),
        height_pt / (3 * fontsize + 5),
    )
    fontsize *= sizing
    segments = preset.maps["scale_bar_segments"]
    segment_width = width_pt * (length_km / width_km) / segments
    height = 3 * sizing
    ink = preset.colors["ink"]
    length = segment_width * segments
    halo = [
        Stroke(
            linewidth=preset.maps["scale_bar_halo_width"],
            foreground=preset.maps["halo"],
        ),
        Normal(),
    ]
    left = 0.0
    if end_labels:
        font = FontProperties(size=fontsize)
        zero_width, _, _ = renderer.get_text_width_height_descent("0", font, False)
        end_width, _, _ = renderer.get_text_width_height_descent(distance, font, False)
        left = zero_width / (2 * pixels_per_point)
        bar = DrawingArea(
            left + length + end_width / (2 * pixels_per_point),
            height + 2 * sizing + fontsize,
        )
        for x, text in ((left, "0"), (left + length, distance)):
            bar.add_artist(
                Text(
                    x,
                    height + 2 * sizing,
                    text,
                    ha="center",
                    va="bottom",
                    fontproperties=font,
                    color=ink,
                    path_effects=halo,
                )
            )
        content = bar
    else:
        bar = DrawingArea(length, height)
        label = TextArea(
            distance, textprops={"size": fontsize, "color": ink, "path_effects": halo}
        )
        content = VPacker(children=[label, bar], align="center", pad=0, sep=2 * sizing)
    for index in range(segments):
        bar.add_artist(
            Rectangle(
                (left + index * segment_width, 0),
                segment_width,
                height,
                facecolor=ink if index % 2 == 0 else "white",
                edgecolor=ink,
                linewidth=0.5,
            )
        )
    marker_boxes = [
        line.get_window_extent(renderer)
        for line in ax.lines
        if line.get_label() == _LOCATION_TAG
    ]
    label_boxes = [text.get_window_extent(renderer) for text in ax.texts]
    inset_boxes = [child.get_window_extent(renderer) for child in ax.child_axes]
    line_paths = [
        line.get_transform().transform_path(line.get_path())
        for line in ax.lines
        if line.get_label() in (_RIVER_TAG, _OUTLINE_TAG)
    ]
    basin_paths = [
        path
        for feature in overlays.get("basins", ())
        for path in _polygon_paths(feature["geometry"])
    ]
    options = []
    for corner in ("lower left", "upper left", "lower right", "upper right"):
        scale = AnchoredOffsetbox(
            loc=corner,
            child=content,
            bbox_to_anchor=(0, 0, 1, 1),
            bbox_transform=ax.transAxes,
            prop={"size": fontsize},
            pad=0.25,
            borderpad=0.4,
            frameon=False,
        )
        scale.set_figure(ax.figure)
        footprint = scale.get_window_extent(renderer).padded(0.5 * pixels_per_point)
        if not (
            ax.bbox.contains(footprint.x0, footprint.y0)
            and ax.bbox.contains(footprint.x1, footprint.y1)
        ):
            continue
        bounds = footprint.transformed(ax.transData.inverted())
        score = (
            sum(footprint.overlaps(box) for box in inset_boxes),
            sum(footprint.overlaps(box) for box in marker_boxes),
            sum(footprint.overlaps(box) for box in label_boxes),
            sum(path.intersects_bbox(footprint, filled=False) for path in line_paths),
            any(path.intersects_bbox(bounds) for path in basin_paths),
            round(_raster_coverage(raster, bounds), 6),
        )
        options.append((score, scale))
    if not options:
        warnings.warn(
            "Map frame is too small for a readable distance scale", stacklevel=2
        )
        return
    score, scale = min(options, key=lambda option: option[0])
    if any(score):
        scale.patch.set_visible(True)
        scale.patch.set_facecolor(preset.maps["halo"])
        scale.patch.set_edgecolor("none")
        scale.patch.set_alpha(0.85)
    ax.add_artist(scale)


def _place_point_labels(
    fig: Figure,
    ax: Axes,
    labels: Sequence[tuple[float, float, str]],
    *,
    short_leaders=False,
) -> None:
    """Haloed, optionally two-line labels at the clearest in-frame offset.

    Each label takes the ``LABEL_OFFSETS`` candidate with the lowest penalty
    (see the ``LABEL_*_PENALTY`` constants). Names are drawn in their map
    display form (``map_display_label``).
    """
    maps = active().maps
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    radius = 4 * fig.dpi / 72
    # An in-map locator is occupied ground; side-panel insets lie outside the frame.
    occupied = [
        box
        for child in ax.child_axes
        if ax.bbox.contains(*(box := child.get_window_extent(renderer)).p0 + 1)
    ]
    for x, y, _ in labels:
        px, py = ax.transData.transform((x, y))
        occupied.append(
            Bbox.from_extents(px - radius, py - radius, px + radius, py + radius)
        )
    linework = {
        tag: [
            line.get_transform().transform_path(line.get_path())
            for line in ax.lines
            if line.get_label() == tag
        ]
        for tag in (_RIVER_TAG, _OUTLINE_TAG)
    }

    def covers(box: Bbox, tag: str) -> bool:
        return any(path.intersects_bbox(box, filled=False) for path in linework[tag])

    for x, y, label in labels:
        if not ax.get_xlim()[0] <= x <= ax.get_xlim()[1] or not (
            ax.get_ylim()[0] <= y <= ax.get_ylim()[1]
        ):
            continue
        text = ax.annotate(
            wrap_label(map_display_label(label), maps["location_label_wrap"]),
            (x, y),
            xytext=(8, 8),
            textcoords="offset points",
            fontsize=maps["location_label_size"],
            fontweight="bold",
            color=active().colors["ink"],
            zorder=6,
            # Shared in-plot label box: a thin halo alone is lost on dark fills.
            bbox={**active().label_box, "facecolor": maps["halo"]},
            path_effects=[
                Stroke(
                    linewidth=maps["location_label_halo_width"],
                    foreground=maps["halo"],
                ),
                Normal(),
            ],
            arrowprops={
                "arrowstyle": "-",
                "color": active().colors["muted"],
                "lw": 0.5,
                "shrinkA": 1.5,
                "shrinkB": 4,
                "path_effects": [
                    Stroke(linewidth=1.5, foreground=maps["halo"]),
                    Normal(),
                ],
            },
        )
        text.set_in_layout(False)
        options = []
        offsets = (
            ((5, -4), (-5, -4), (5, 4), (-5, 4), *LABEL_OFFSETS)
            if short_leaders
            else LABEL_OFFSETS
        )
        for order, (dx, dy) in enumerate(offsets):
            _set_label_offset(text, dx, dy)
            text.update_positions(renderer)
            # The text alone: an annotation's extent includes its leader, which
            # starts on the marker (and so on its river) at every offset.
            box = Text.get_window_extent(text, renderer).expanded(1.08, 1.15)
            outside = not (
                ax.bbox.contains(box.x0, box.y0) and ax.bbox.contains(box.x1, box.y1)
            )
            score = (
                LABEL_OUTSIDE_PENALTY * outside
                + LABEL_OVERLAP_PENALTY * sum(box.overlaps(o) for o in occupied)
                + LABEL_RIVER_PENALTY * covers(box, _RIVER_TAG)
                + LABEL_OUTLINE_PENALTY * covers(box, _OUTLINE_TAG)
                + LABEL_ORDER_PENALTY * order
                + (0.32 * math.hypot(dx, dy) if short_leaders else 0)
            )
            options.append((score, dx, dy, box))
        _, dx, dy, box = min(options, key=lambda option: option[0])
        _set_label_offset(text, dx, dy)
        occupied.append(box)


def _set_label_offset(text: Any, dx: float, dy: float) -> None:
    """Offset a point label, aligning it away from its point."""
    text.set_position((dx, dy))
    align = "left" if dx > 0 else "right" if dx < 0 else "center"
    text.set_ha(align)
    text.set_multialignment(align)
    text.set_va("bottom" if dy > 0 else "top" if dy < 0 else "center")


def _polygon_paths(geometry: Mapping[str, Any]) -> list[Path]:
    """Compound paths (exterior plus holes) for a Polygon or MultiPolygon."""
    kind, coordinates = geometry["type"], geometry["coordinates"]
    polygons = [coordinates] if kind == "Polygon" else coordinates
    if kind not in {"Polygon", "MultiPolygon"}:
        return []
    paths = []
    for rings in polygons:
        vertices, codes = [], []
        for ring in rings:
            ring = np.asarray(ring, dtype=float)[:, :2]
            vertices.extend(ring.tolist())
            codes.extend(
                [Path.MOVETO, *[Path.LINETO] * (len(ring) - 2), Path.CLOSEPOLY]
            )
        paths.append(Path(vertices, codes))
    return paths


def _in_map_corner(
    ax: Axes,
    frame: MapFrame,
    overlays: Mapping[str, Sequence[Mapping[str, Any]]],
    width: float,
    height: float,
) -> tuple[float, float]:
    """Lower-left of the in-map corner box covering the least basin and locations.

    The lower-left corner stays available for the distance scale. Ties keep the
    upper left.
    """
    west, east, south, north = frame.extent
    points = [
        point
        for key in ("basins", "locations")
        for feature in overlays.get(key, [])
        for line in (
            _geometry_lines(feature["geometry"])
            if feature["geometry"]["type"] != "Point"
            else [[feature["geometry"]["coordinates"]]]
        )
        for point in line
    ]
    xy = np.asarray(points, dtype=float)[:, :2] if points else np.empty((0, 2))
    fx = (xy[:, 0] - west) / (east - west)
    fy = (xy[:, 1] - south) / (north - south)
    corners = ((0.0, 1.0 - height), (1.0 - width, 1.0 - height), (1.0 - width, 0.0))
    return min(
        corners,
        key=lambda c: int(
            (
                (fx >= c[0])
                & (fx <= c[0] + width)
                & (fy >= c[1])
                & (fy <= c[1] + height)
            ).sum()
        ),
    )


def _draw_locator(
    ax: Axes,
    locator: LocatorMap,
    frame: MapFrame,
    top: float,
    overlays: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    background=None,
) -> float:
    """Draw the locator inset; return the side-panel height it took.

    In the side panel by default. With ``overlays`` it sits inside the map, in
    the clearest upper or lower-right corner, flush with the frame, and takes
    no panel height (the overview-map exception).
    """
    maps = active().maps
    west, east, south, north = frame.extent
    axes_ratio = frame.aspect * (north - south) / (east - west)
    if overlays is not None:
        # Square on the page and small: a wide basin's short frame caps the height.
        height = min(MAP_LOCATOR_WIDTH / axes_ratio, MAP_LOCATOR_MAX_HEIGHT)
        width = height * axes_ratio
        x0, y0 = _in_map_corner(ax, frame, overlays, width, height)
        inset = ax.inset_axes((x0, y0, width, height))
        inset.set_zorder(7)
        taken = 0.0
    else:
        width = PANEL_LOCATOR_WIDTH
        height = min(width / axes_ratio, top)
        inset = ax.inset_axes((PANEL_LEFT, top - height, width, height))
        taken = height
    w0, e0, s0, n0 = locator.window
    inset.set_facecolor(maps["locator_ocean"])
    for feature in locator.land if background is None else ():
        for path in _polygon_paths(feature["geometry"]):
            inset.add_patch(
                PathPatch(
                    path,
                    facecolor=maps["locator_land"],
                    edgecolor=maps["locator_coast"],
                    linewidth=0.35,
                )
            )
    for feature in locator.borders if background is None else ():
        for coordinates in _geometry_lines(feature["geometry"]):
            points = np.asarray(coordinates)
            inset.plot(points[:, 0], points[:, 1], color=maps["locator_border"], lw=0.3)
    halo = [Stroke(linewidth=1.6, foreground=maps["halo"]), Normal()]
    # The box is square on the page, so the longitude span that fills it is the
    # latitude span times the midpoint-latitude aspect. Final limits come first
    # so label collision boxes are measured in the drawn geometry.
    aspect = 1 / math.cos(math.radians((s0 + n0) / 2))
    if background is not None:
        inset.imshow(
            background, extent=locator.display_extent, origin="upper", zorder=0
        )
    inset.set_xlim(*locator.display_extent[:2])
    inset.set_ylim(s0, n0)
    inset.set_aspect(aspect, adjustable="box")
    inset.apply_aspect()
    mark = inset.add_patch(
        Rectangle(
            (west, south),
            east - west,
            north - south,
            fill=False,
            edgecolor=maps["locator_mark"],
            linewidth=0.9,
            zorder=5,
        )
    )
    renderer = ax.figure.canvas.get_renderer()
    # The basin mark is reserved; places arrive largest first. A label tries
    # the right, then the left of its point, and is dropped (with its point)
    # rather than overprinting the mark or an earlier label.
    placed: list[Bbox] = [mark.get_window_extent(renderer).expanded(1.6, 1.6)]
    if locator.country_label:
        x, y, name = locator.country_label
        for dy in (0, -6, 6, -12, 12):
            label = inset.annotate(
                name,
                (x, y),
                xytext=(0, dy),
                textcoords="offset points",
                ha="center",
                va="center",
                fontsize=5.5,
                fontweight="bold",
                color=maps["locator_city"],
                path_effects=halo,
            )
            box = label.get_window_extent(renderer)
            if (
                inset.bbox.contains(*box.p0)
                and inset.bbox.contains(*box.p1)
                and not box.overlaps(placed[0])
            ):
                placed.append(box)
                break
            label.remove()
    for x, y, name in locator.places:
        (marker,) = inset.plot(x, y, "o", ms=1.8, color=maps["locator_city"])
        point = marker.get_window_extent(renderer)
        if any(point.overlaps(other) for other in placed[:1]):
            marker.remove()
            continue
        for dx, align in ((2, "left"), (-2, "right")):
            text = inset.annotate(
                name,
                (x, y),
                xytext=(dx, 0),
                textcoords="offset points",
                ha=align,
                fontsize=4.5,
                color=maps["locator_city"],
                va="center",
                path_effects=halo,
                annotation_clip=True,
            )
            box = Bbox.union([text.get_window_extent(renderer), point]).expanded(
                1.05, 1.2
            )
            inside = inset.bbox.contains(box.x0, box.y0) and inset.bbox.contains(
                box.x1, box.y1
            )
            if inside and not any(box.overlaps(other) for other in placed):
                placed.append(box)
                break
            text.remove()
        else:
            marker.remove()
    inset.set_xticks([])
    inset.set_yticks([])
    for spine in inset.spines.values():
        spine.set_linewidth(0.6)
        spine.set_edgecolor(active().colors["ink"])
    return taken


def wrap_key_title(title: str | None) -> str | None:
    """Wrap each line of a key title at ``maps.key_title_wrap`` characters.

    Existing line breaks (e.g. a units line) are kept; words are never split.
    A parenthesised units line stays whole: its mathtext markup counts
    characters the reader never sees, and a unit split over two lines
    ("(m²" / "m⁻²)") reads as two things.
    A fixed title width keeps the side panel, and so the canvas, one width.
    """
    if not title:
        return title
    width = active().maps["key_title_wrap"]
    return "\n".join(
        line
        if line.startswith("(") and line.endswith(")")
        else textwrap.fill(line, width, break_long_words=False) or line
        for line in title.split("\n")
    )


def _side_legend(
    ax: Axes, handles: list, title: str | None, fontsize: float, bottom=0.0
) -> Any:
    """A key in the side panel, its lower-left corner on the frame's bottom."""
    preset = active()
    return ax.legend(
        handles=handles,
        title=title,
        loc="lower left",
        bbox_to_anchor=(PANEL_LEFT, bottom),
        bbox_transform=ax.transAxes,
        borderaxespad=0.0,
        borderpad=0.0,
        frameon=False,
        fontsize=fontsize,
        title_fontsize=preset.fonts["tick"],
        alignment="left",
        handlelength=1.4,
        handleheight=1.0,
        labelcolor=preset.colors["ink"],
    )


def _fit_legend(
    fig: Figure, ax: Axes, handles, title, available: float, bottom=0.0
) -> Any:
    """Shrink a side legend's text until it fits ``available`` of the frame height.

    Warns when it still does not fit at the smallest permitted size.
    """
    fontsize = active().fonts["tick"]
    legend = _side_legend(ax, handles, title, fontsize, bottom)
    for _ in range(6):
        fig.canvas.draw()
        height = legend.get_window_extent().height / ax.bbox.height
        if height <= available:
            return legend
        fontsize *= 0.97 * available / height
        if fontsize < MIN_KEY_FONT:
            break
        legend = _side_legend(ax, handles, title, fontsize, bottom)
    warnings.warn(
        f"Map key ({len(handles)} entries) exceeds the frame height", stacklevel=3
    )
    return legend


def _swatch(color: Any, label: str, alpha: float = 1.0) -> Patch:
    return Patch(
        facecolor=color,
        edgecolor=active().colors["axis"],
        linewidth=0.4,
        alpha=alpha,
        label=label,
    )


def _class_shares(
    raster: RasterMap, frame: MapFrame, classes: MapClasses
) -> tuple[np.ma.MaskedArray, dict[int, float]]:
    """Class-index raster and each drawn class's share of drawn classified cells.

    Index ``len(codes)`` stands for undeclared codes.
    """
    values = np.ma.masked_invalid(raster.values)
    codes = np.asarray(classes.codes, dtype=float)
    index = np.full(values.shape, len(codes), dtype=float)
    for position, code in enumerate(codes):
        index[(values == code).filled(False)] = position
    index = np.ma.array(index, mask=np.ma.getmaskarray(values))
    inside = np.ones(values.shape, bool) if raster.inside is None else raster.inside
    drawn = index[inside & _in_frame(raster, frame) & ~index.mask].astype(int)
    found, counts = np.unique(drawn, return_counts=True)
    total = max(int(counts.sum()), 1)
    return index, {int(i): c / total for i, c in zip(found, counts)}


def unkeyed_classes(
    raster: RasterMap, frame: MapFrame, classes: MapClasses
) -> list[str]:
    """Labels of drawn classes left out of the key for covering too little area."""
    _, shares = _class_shares(raster, frame, classes)
    return [
        classes.labels[i] if i < len(classes.codes) else classes.unclassified_label
        for i, share in sorted(shares.items())
        if share < classes.key_min_share
    ]


def _in_frame(raster: RasterMap, frame: MapFrame) -> NDArray[np.bool_]:
    """Cells whose footprint intersects the frame."""
    west, east, south, north = frame.extent
    x, y = np.asarray(raster.longitude_edges), np.asarray(raster.latitude_edges)
    xs = (np.maximum(x[:-1], x[1:]) > west) & (np.minimum(x[:-1], x[1:]) < east)
    ys = (np.maximum(y[:-1], y[1:]) > south) & (np.minimum(y[:-1], y[1:]) < north)
    return ys[:, None] & xs[None, :]


def key_extend(rasters: Sequence[RasterMap], frame: MapFrame, scale: MapScale) -> str:
    """The permitted extension sides that drawn cells actually reach.

    A side counts when a finite cell in the frame (and inside ``inside`` when
    given) lies strictly beyond that outer boundary; the closed upper boundary
    itself stays in the last class. Pass every raster one key represents so
    all pages of a panel set carry the same key.
    """
    if scale.status != "available" or scale.extend == "neither":
        return "neither"
    low, high = scale.boundaries[0], scale.boundaries[-1]
    under = over = False
    for raster in rasters:
        values = np.ma.filled(np.ma.asarray(raster.values, dtype=float), np.nan)
        drawn = _in_frame(raster, frame) & np.isfinite(values)
        if raster.inside is not None:
            drawn &= np.asarray(raster.inside)
        under = under or bool((values[drawn] < low).any())
        over = over or bool((values[drawn] > high).any())
    under &= scale.extend in {"both", "min"}
    over &= scale.extend in {"both", "max"}
    return {
        (True, True): "both",
        (True, False): "min",
        (False, True): "max",
        (False, False): "neither",
    }[under, over]


def _scale_colourbar(
    fig: Figure, mappable: Any, cax: Axes, scale: MapScale, extend: str
):
    """A map key: supplied ticks, pointed extensions only where drawn cells reach."""
    return fig.colorbar(
        mappable,
        cax=cax,
        ticks=scale.ticks,
        extend=extend,
        extendrect=False,
        format=FuncFormatter(_tick_text),
    )


def _tick_text(value: float, _position: Any = None) -> str:
    """Shortest tick text without padded zeros, with a typographic minus."""
    text = f"{round(value, 10):g}"
    return "0" if text == "-0" else text.replace("-", "−")


def _thin_crowded_key_ticks(fig: Figure, colorbar: Any) -> None:
    """Skip crowded tick labels at a regular stride while retaining both ends."""
    ticks = list(colorbar.get_ticks())
    if len(ticks) < 3:
        return
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = sorted(
        (
            label.get_window_extent(renderer)
            for label in colorbar.ax.get_yticklabels()
            if label.get_visible() and label.get_text()
        ),
        key=lambda box: box.y0,
    )
    gap = KEY_LABEL_GAP_MM * fig.dpi / 25.4
    if len(boxes) != len(ticks):
        return
    intervals = len(ticks) - 1
    for stride in range(1, intervals + 1):
        if intervals % stride:
            continue
        shown = boxes[::stride]
        if stride < intervals and any(
            upper.y0 - lower.y1 < gap for lower, upper in zip(shown, shown[1:])
        ):
            continue
        if stride > 1:
            colorbar.set_ticks(ticks[::stride])
            colorbar.minorticks_off()
        break


def _coordinate_formatter(ticks: Sequence[float]) -> FuncFormatter:
    """One axis's coordinate labels share the decimals its finest tick needs."""
    texts = [
        np.format_float_positional(
            float(value), precision=12, fractional=True, trim="-"
        )
        for value in ticks
    ]
    decimals = max((len(text.partition(".")[2]) for text in texts), default=0)

    def text(value: float, _position: Any = None) -> str:
        label = f"{value:.{decimals}f}"
        if float(label) == 0:
            label = label.lstrip("-")
        return label.replace("-", "−")

    return FuncFormatter(text)


def _thin_coordinate_ticks(ax: Axes) -> None:
    """Thin equally spaced labels when the rendered axes leave too little room."""
    ax.apply_aspect()
    renderer = ax.figure.canvas.get_renderer()
    gap = renderer.points_to_pixels(2)
    for axis, horizontal in ((ax.xaxis, True), (ax.yaxis, False)):
        ticks = axis.get_majorticklocs()
        labels = axis.get_majorticklabels()
        if len(labels) != len(ticks):
            continue
        boxes = [label.get_window_extent(renderer) for label in labels]
        stride = 1
        while stride < len(ticks):
            pairs = zip(boxes[::stride], boxes[stride::stride], strict=False)
            if all(
                (
                    first.x1 + gap <= second.x0
                    if horizontal
                    else first.y1 + gap <= second.y0
                )
                for first, second in pairs
            ):
                break
            stride *= 2
        if stride > 1:
            middle = len(ticks) // 2
            visible = (
                ticks[::stride] if stride < len(ticks) else ticks[middle : middle + 1]
            )
            axis.set_ticks(visible)
            axis.set_major_formatter(_coordinate_formatter(visible))


def missing_shown(raster: RasterMap, frame: MapFrame) -> bool:
    """Whether the map draws missing cells, which is when it keys "No data"."""
    inside = (
        np.ones(np.shape(raster.values), dtype=bool)
        if raster.inside is None
        else np.asarray(raster.inside)
    )
    missing = ~np.isfinite(np.asarray(raster.values, dtype=float))
    return bool((inside & _in_frame(raster, frame) & missing).any())


def draw_raster_map(
    raster: RasterMap,
    frame: MapFrame,
    scale: MapScale | MapClasses,
    overlays: Mapping[str, Sequence[Mapping[str, Any]]],
    colorbar_title: str | None = None,
    locator: LocatorMap | None = None,
    show_key: bool = True,
    locator_in_map: bool = False,
    *,
    spatial_keys: bool = False,
    background=None,
    locator_background=None,
    ax: Axes | None = None,
    compact: bool = False,
    key_missing: bool = False,
    key_rasters: Sequence[RasterMap] | None = None,
    scale_bar_end_labels: bool = False,
    raster_clip: Path | None = None,
) -> Figure:
    """Draw supplied classes or honest unscaled hatching; never change input arrays.

    A ``MapScale`` draws a classified ramp with its colourbar; ``MapClasses`` a
    nominal raster with a class legend. Finite unscaled cells receive neutral
    hatching; missing cells take the missing colour and are keyed "No data" when
    any are drawn; cells outside ``inside`` stay white. The side panel stacks
    the optional ``locator`` at the top and the key at the bottom;
    ``locator_in_map`` instead places it inside the map's clearest corner (the
    overview maps' exception). Geographic grids use the supplied aspect and thin
    the supplied ticks where labels would overlap. The distance scale uses the
    clearest corner inside the frame.
    ``colorbar_title`` defaults to the scale's units; ``show_key=False`` omits
    the key. A scale's colourbar extensions follow ``key_extend`` over
    ``key_rasters`` (default: this raster), so a key shared by several maps
    reflects all of them. The map frame fits within 150 × 95 mm at its geographic aspect;
    labels, keys and external locators extend the canvas without shrinking it.
    ``raster_clip`` clips the raster artists to a geographic path and places
    the background below them.
    With ``ax``, draw into the caller's figure without resizing its canvas.
    ``compact`` retains spatial layers and location markers but omits coordinate
    labels/ticks, point labels, scale bar and key; the caller owns panel headings
    and the shared key.
    Compact overlay marks and strokes scale by the square root of panel width
    relative to 150 mm, bounded to 0.5–1; text sizes remain controlled by the caller.
    """
    _validate(raster, frame, scale)
    owns_canvas = ax is None
    if owns_canvas:
        fig, ax = _map_figure(frame)
    else:
        fig = ax.figure
    values = np.ma.masked_invalid(raster.values)
    inside = (
        np.ones(values.shape, dtype=bool)
        if raster.inside is None
        else np.asarray(raster.inside)
    )
    missing = missing_shown(raster, frame) or key_missing
    classes = scale if isinstance(scale, MapClasses) else None
    present: list[int] = []
    if classes is not None:
        codes = np.asarray(classes.codes, dtype=float)
        index, shares = _class_shares(raster, frame, classes)
        present = sorted(
            i for i, share in shares.items() if share >= classes.key_min_share
        )
        cmap = ListedColormap(
            [*classes.colors, classes.unclassified_color]
        ).with_extremes(bad=classes.missing_color)
        norm = BoundaryNorm(np.arange(len(codes) + 2) - 0.5, cmap.N)
        displayed = index
    elif scale.status == "available":
        cmap = ListedColormap(scale.colors).with_extremes(
            under=scale.under_color, over=scale.over_color, bad=scale.missing_color
        )
        clip = scale.extend == "neither"
        norm = _ClosedUpperBoundaryNorm(scale.boundaries, cmap.N, clip=clip)
        displayed = values
    else:
        cmap = ListedColormap(["#eeeeee"]).with_extremes(bad=scale.missing_color)
        norm = None
        displayed = np.ma.array(np.zeros(values.shape), mask=np.ma.getmaskarray(values))
    mesh = ax.pcolormesh(
        raster.longitude_edges,
        raster.latitude_edges,
        displayed,
        cmap=cmap,
        norm=norm,
        shading="flat",
        edgecolors=(0.25, 0.25, 0.25, 0.12) if raster.cell_edges else "none",
        linewidth=0.25 if raster.cell_edges else 0,
        alpha=classes.alpha if classes is not None else None,
    )
    if raster_clip is not None:
        mesh.set_clip_path(raster_clip, ax.transData)
    if raster.rgba is not None:
        x, y = np.asarray(raster.longitude_edges), np.asarray(raster.latitude_edges)
        north_first = y[0] > y[-1]
        relief = ax.imshow(
            raster.rgba,
            extent=(x[0], x[-1], y[-1], y[0])
            if north_first
            else (x[0], x[-1], y[0], y[-1]),
            origin="upper" if north_first else "lower",
            interpolation="none",
            aspect="auto",
            zorder=1,
        )
        if raster_clip is not None:
            relief.set_clip_path(raster_clip, ax.transData)
    if classes is None and scale.status == "unavailable":
        xedges, yedges = raster.longitude_edges, raster.latitude_edges
        for i, j in np.argwhere(inside & ~np.ma.getmaskarray(values)):
            hatch = ax.add_patch(
                Rectangle(
                    (min(xedges[j : j + 2]), min(yedges[i : i + 2])),
                    abs(xedges[j + 1] - xedges[j]),
                    abs(yedges[i + 1] - yedges[i]),
                    facecolor="none",
                    edgecolor="#b0b0b0",
                    linewidth=0,
                    hatch="///",
                )
            )
            if raster_clip is not None:
                hatch.set_clip_path(raster_clip, ax.transData)
    if raster.inside is not None:
        outside = ax.pcolormesh(
            raster.longitude_edges,
            raster.latitude_edges,
            np.ma.masked_where(inside, np.zeros(values.shape)),
            cmap=ListedColormap(["white"]),
            shading="flat",
            edgecolors="none",
            linewidth=0,
        )
        if raster_clip is not None:
            outside.set_clip_path(raster_clip, ax.transData)
    west, east, south, north = frame.extent
    ax.set_xlim(west, east)
    ax.set_ylim(south, north)
    ax.set_aspect(frame.aspect)
    # The frame shares the key outline's colour.
    for spine in ax.spines.values():
        spine.set_edgecolor(active().colors["axis"])
    overlay_scale = 1.0
    if compact:
        width_mm = ax.get_position().width * fig.get_figwidth() * 25.4
        panels = active().map_panels
        overlay_scale = min(
            1.0,
            max(
                panels["overlay_min_scale"],
                math.sqrt(width_mm / panels["overlay_reference_width_mm"]),
            ),
        )
        for spine in ax.spines.values():
            spine.set_linewidth(active().lines["boundary"] * overlay_scale)
    if background is not None:
        ax.imshow(
            background,
            extent=(west, east, south, north),
            aspect=frame.aspect,
            origin="upper",
            interpolation="nearest",
            zorder=0 if raster_clip is not None else 1.1,
        )
    point_handles = {} if spatial_keys else None
    labels = _draw_overlays(ax, overlays, overlay_scale, point_handles)
    if compact:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("")
        ax.set_ylabel("")
        return fig
    ax.set_xticks(frame.longitude_ticks)
    ax.set_yticks(frame.latitude_ticks)
    ax.set_xlabel("Longitude (°)")
    ax.set_ylabel("Latitude (°)")
    ax.xaxis.set_major_formatter(_coordinate_formatter(frame.longitude_ticks))
    ax.yaxis.set_major_formatter(_coordinate_formatter(frame.latitude_ticks))
    ax.grid(color="#777777", alpha=0.15, linewidth=0.4)
    _thin_coordinate_ticks(ax)

    # --- side panel: locator on top, key on the frame's bottom ---------------
    top = 1.0
    if locator is not None and locator_in_map:
        _draw_locator(ax, locator, frame, top, overlays)
    elif locator is not None:
        top -= (
            _draw_locator(ax, locator, frame, top, background=locator_background)
            + PANEL_GAP
        )
    bottom = 0.0
    point_key = None
    if point_handles:
        kinds = [kind for kind in _POINT_LABELS if kind in point_handles]
        point_key = Legend(
            ax,
            [point_handles[k] for k in kinds],
            [_POINT_LABELS[k] for k in kinds],
            loc="lower left",
            bbox_to_anchor=(PANEL_LEFT, 0),
            bbox_transform=ax.transAxes,
            frameon=False,
            borderpad=0,
            borderaxespad=0,
            alignment="left",
            fontsize=active().fonts["tick"],
            labelcolor=active().colors["ink"],
            handlelength=1,
            handletextpad=0.45,
            labelspacing=0.65,
        )
        ax.add_artist(point_key)
        if locator is None:
            fig.canvas.draw()
            bottom = point_key.get_window_extent().height / ax.bbox.height + PANEL_GAP
    missing_color = scale.missing_color
    if show_key and classes is not None:
        handles = [
            _swatch(
                classes.colors[i]
                if i < len(classes.codes)
                else classes.unclassified_color,
                classes.labels[i]
                if i < len(classes.codes)
                else classes.unclassified_label,
                classes.alpha,
            )
            for i in present
        ]
        if missing:
            handles.append(_swatch(missing_color, MISSING_LABEL))
        _fit_legend(
            fig, ax, handles, wrap_key_title(classes.title), top - bottom, bottom
        )
    elif show_key and scale.status == "available":
        if missing:
            swatch = _side_legend(
                ax,
                [_swatch(missing_color, MISSING_LABEL)],
                None,
                active().fonts["tick"],
                bottom,
            )
            fig.canvas.draw()
            bottom += swatch.get_window_extent().height / ax.bbox.height + PANEL_GAP
        # Placed in the map axes' own fractions rather than through
        # ``fig.colorbar(ax=ax)``: the locked aspect leaves the axes shorter than
        # its layout cell, so a cell-anchored bar overhangs the frame bottom.
        # Width keeps matplotlib's default 20:1 bar in physical units; the bar
        # gives way to the locator and its own title.
        height = max(
            min(
                0.46 if point_key and locator is None else COLORBAR_HEIGHT,
                top - bottom - COLORBAR_TITLE_ROOM,
            ),
            COLORBAR_MIN,
        )
        axes_ratio = frame.aspect * (north - south) / (east - west)
        cax = ax.inset_axes((PANEL_LEFT, bottom, height / 20 * axes_ratio, height))
        extend = key_extend(key_rasters or [raster], frame, scale)
        colorbar = _scale_colourbar(fig, mesh, cax, scale, extend)
        style_colourbar(
            colorbar,
            wrap_key_title(scale.units if colorbar_title is None else colorbar_title),
        )
        _thin_crowded_key_ticks(fig, colorbar)
        if point_key and locator is not None:
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            bar_right = cax.get_tightbbox(renderer).x1
            point_width = point_key.get_window_extent(renderer).width
            x = max(
                bar_right + renderer.points_to_pixels(3),
                (bar_right + ax.child_axes[0].bbox.x1 - point_width) / 2,
            )
            point_key.set_bbox_to_anchor(
                (ax.transAxes.inverted().transform((x, 0))[0], 0),
                transform=ax.transAxes,
            )
    elif show_key and missing:
        _side_legend(
            ax,
            [_swatch(missing_color, MISSING_LABEL)],
            None,
            active().fonts["tick"],
            bottom,
        )
    _place_point_labels(fig, ax, labels, short_leaders=spatial_keys)
    if not scale_bar_end_labels:
        _draw_scale_bar(ax, frame, raster, overlays)
    if background is not None or locator_background is not None:
        ax.annotate(
            "Positron (adapted) · OpenFreeMap · © OpenMapTiles · © OpenStreetMap contributors",
            xy=(1, 0),
            xycoords="axes fraction",
            xytext=(-2, 2),
            textcoords="offset points",
            ha="right",
            va="bottom",
            fontsize=4.8,
            color="#494949",
            zorder=10,
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 1},
        )
    if scale_bar_end_labels:
        _draw_scale_bar(ax, frame, raster, overlays, end_labels=True)
    if owns_canvas:
        # Reserved wherever the panel holds something, so keyed maps share one
        # canvas width; a map with no key or locator (subbasin overview) is
        # cropped to its frame instead of carrying an empty panel.
        _fit_map_canvas(
            fig, ax, side_panel=show_key or locator is not None or bool(point_handles)
        )
    return fig


def draw_raster_panels(
    rasters: Sequence[RasterMap],
    titles: Sequence[str],
    frame: MapFrame,
    scale: MapScale,
    overlays: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    colorbar_title: str | None = None,
) -> list[Figure]:
    """Draw compact spatial panels using the active preset's ``map_panels``.

    Panels share the supplied geographic frame and scientific scale. The caller
    owns units, class boundaries, colour meaning, missing-data explanation and
    ordering; this helper never rounds or recalculates their values. Default
    geometry is four columns, narrow gutters and a bottom-aligned shared key.
    Return ordered figures, each containing at most ``max_panels_per_figure``
    fields. All pages keep identical map sizes and the supplied scale, including
    a partially filled final page. The caller owns page filenames or PDF export.
    """
    if not rasters or len(rasters) != len(titles):
        raise ValueError(
            "map panels require a nonempty raster list and matching titles"
        )
    for raster in rasters:
        _validate(raster, frame, scale)
    settings = active().map_panels
    maximum = settings["max_panels_per_figure"]
    if type(maximum) is not int or maximum <= 0:
        raise ValueError("max_panels_per_figure must be a positive integer")
    columns = min(int(settings["columns"]), maximum, len(rasters))
    extend = key_extend(rasters, frame, scale)
    return [
        _draw_raster_panel_page(
            rasters[start : start + maximum],
            titles[start : start + maximum],
            frame,
            scale,
            overlays,
            columns=columns,
            colorbar_title=colorbar_title,
            extend=extend,
        )
        for start in range(0, len(rasters), maximum)
    ]


def _draw_raster_panel_page(
    rasters: Sequence[RasterMap],
    titles: Sequence[str],
    frame: MapFrame,
    scale: MapScale,
    overlays: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    columns: int,
    colorbar_title: str | None,
    extend: str,
    row_labels: Sequence[str] = (),
    column_labels: Sequence[str] = (),
    geometry_columns: int | None = None,
) -> Figure:
    """Draw one page with column geometry and key fixed across the panel set.

    ``extend`` is the panel set's ``key_extend``, decided over all pages.
    """
    preset = active()
    settings = preset.map_panels
    rows = math.ceil(len(rasters) / columns)
    width = settings["width_mm"]
    padding = settings["outer_padding_mm"]
    xgap, ygap = settings["horizontal_gap_mm"], settings["vertical_gap_mm"]
    heading = settings["heading_space_mm"] if any(titles) else 0.0
    label_space = settings["row_label_space_mm"] if row_labels else 0.0
    geometry_columns = columns if geometry_columns is None else geometry_columns
    map_width = (
        width
        - 2 * padding
        - label_space
        - settings["key_space_mm"]
        - (geometry_columns - 1) * xgap
    ) / geometry_columns
    if map_width <= 0:
        raise ValueError("spatial panel preset leaves no room after matrix row labels")
    west, east, south, north = frame.extent
    map_height = map_width * frame.aspect * (north - south) / (east - west)
    height = 2 * padding + rows * (map_height + heading) + (rows - 1) * ygap
    column_heading = settings["heading_space_mm"] if column_labels else 0.0
    height += column_heading
    fig = plt.figure(figsize=(width / 25.4, height / 25.4), layout="none")
    axes = []
    for index, (raster, title) in enumerate(zip(rasters, titles, strict=True)):
        row, column = divmod(index, columns)
        left = padding + label_space + column * (map_width + xgap)
        bottom = (
            height
            - padding
            - row * (map_height + heading + ygap)
            - heading
            - map_height
            - column_heading
        )
        ax = fig.add_axes(
            (left / width, bottom / height, map_width / width, map_height / height)
        )
        draw_raster_map(raster, frame, scale, overlays, ax=ax, compact=True)
        ax.set_title(
            title,
            loc="left",
            pad=settings["heading_pad_pt"],
            fontsize=preset.fonts["tick"],
        )
        axes.append(ax)
        if row_labels and column == 0:
            fig.text(
                (padding + label_space - 2) / width,
                (bottom + map_height / 2) / height,
                textwrap.fill(row_labels[row], 22),
                ha="right",
                va="center",
                fontsize=preset.fonts["tick"],
                color=preset.colors["ink"],
            )
        if column_labels and row == 0:
            fig.text(
                (left + map_width / 2) / width,
                (height - padding) / height,
                column_labels[column],
                ha="center",
                va="top",
                fontsize=preset.fonts["tick"],
                color=preset.colors["ink"],
            )
    if scale.status == "available":
        key_left = width - padding - settings["key_space_mm"] + settings["key_gap_mm"]
        cax = fig.add_axes(
            (
                key_left / width,
                padding / height,
                settings["key_width_mm"] / width,
                settings["key_height_fraction"],
            )
        )
        colorbar = _scale_colourbar(fig, axes[0].collections[0], cax, scale, extend)
        style_colourbar(
            colorbar,
            wrap_key_title(scale.units if colorbar_title is None else colorbar_title),
        )
        _thin_crowded_key_ticks(fig, colorbar)
    return fig


def draw_raster_matrix(
    rasters: Sequence[Sequence[RasterMap]],
    row_labels: Sequence[str],
    column_labels: Sequence[str],
    panel_titles: Sequence[Sequence[str]],
    frame: MapFrame,
    scale: MapScale,
    overlays: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    colorbar_title: str | None = None,
) -> list[Figure]:
    """Labelled spatial matrix, paginated in rectangular blocks without reflow.

    Row and column meanings survive page breaks. All tiles, including explicitly
    unavailable combinations, count toward the common page cap.
    """
    rows, columns = len(row_labels), len(column_labels)
    if (
        not rows
        or not columns
        or len(rasters) != rows
        or len(panel_titles) != rows
        or any(len(row) != columns for row in (*rasters, *panel_titles))
    ):
        raise ValueError(
            "map matrix requires matching nonempty rectangular fields and labels"
        )
    for row in rasters:
        for raster in row:
            _validate(raster, frame, scale)
    settings = active().map_panels
    maximum = settings["max_panels_per_figure"]
    if type(maximum) is not int or maximum <= 0:
        raise ValueError("max_panels_per_figure must be a positive integer")
    page_columns = min(int(settings["columns"]), columns, maximum)
    if page_columns < 1:
        raise ValueError("map matrix requires a positive page capacity")
    page_rows = max(1, maximum // page_columns)
    extend = key_extend([raster for row in rasters for raster in row], frame, scale)
    figures = []
    for start_row in range(0, rows, page_rows):
        selected_rows = range(start_row, min(start_row + page_rows, rows))
        for start_column in range(0, columns, page_columns):
            selected_columns = range(
                start_column, min(start_column + page_columns, columns)
            )
            figures.append(
                _draw_raster_panel_page(
                    [rasters[r][c] for r in selected_rows for c in selected_columns],
                    [
                        panel_titles[r][c]
                        for r in selected_rows
                        for c in selected_columns
                    ],
                    frame,
                    scale,
                    overlays,
                    columns=len(selected_columns),
                    geometry_columns=page_columns,
                    row_labels=[row_labels[r] for r in selected_rows],
                    column_labels=[column_labels[c] for c in selected_columns],
                    colorbar_title=colorbar_title,
                    extend=extend,
                )
            )
    return figures


def draw_raster_panels_detailed(
    rasters: Sequence[RasterMap],
    headings: Sequence[str],
    frame: MapFrame,
    scale: MapScale,
    overlays: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    colorbar_title: str | None = None,
    notes: Sequence[str] | None = None,
    columns: int = 3,
    panel_width_mm: float = 65.0,
    panel_height_mm: float = 50.0,
) -> Figure:
    """Compose prepared maps with fixed type, geographic aspect and one shared key.

    Fill rows chronologically in supplied order; trailing cells stay empty. Fit
    each map within the physical panel envelope, then measure its decorations
    and space the cells without shrinking maps or fonts. The caller owns page
    selection, scientific scale resolution, headings, unavailable reasons and
    export. Notes appear within the associated frame. No data are aggregated.
    """
    if not rasters or len(rasters) != len(headings):
        raise ValueError("Map panels require equally sized nonempty rasters/headings")
    if type(columns) is not int or columns < 1:
        raise ValueError("Map panel columns must be a positive integer")
    if not all(np.isfinite(v) and v > 0 for v in (panel_width_mm, panel_height_mm)):
        raise ValueError("Map panel dimensions must be positive and finite")
    if notes is not None and len(notes) != len(rasters):
        raise ValueError("Map panel notes must match rasters")
    for raster in rasters:
        _validate(raster, frame, scale)
    columns = min(columns, len(rasters))
    rows = math.ceil(len(rasters) / columns)
    west, east, south, north = frame.extent
    ratio = frame.aspect * (north - south) / (east - west)
    width = min(panel_width_mm, panel_height_mm / ratio) / 25.4
    height = width * ratio
    # A generous temporary canvas lets labels measure at their final physical size.
    cell_width, cell_height = width + 1.2, height + 0.9
    fig = plt.figure(figsize=(columns * cell_width, rows * cell_height), layout="none")
    axes = []
    for i, (raster, heading) in enumerate(zip(rasters, headings)):
        row, col = divmod(i, columns)
        ax = fig.add_axes(
            (
                (col * cell_width + 0.5) / fig.get_figwidth(),
                ((rows - row - 1) * cell_height + 0.4) / fig.get_figheight(),
                width / fig.get_figwidth(),
                height / fig.get_figheight(),
            )
        )
        draw_raster_map(
            raster,
            frame,
            scale,
            overlays,
            colorbar_title,
            ax=ax,
            show_key=i == len(rasters) - 1,
            key_missing=any(missing_shown(r, frame) for r in rasters),
            key_rasters=rasters,
        )
        ax.set_title(heading, loc="left", fontsize=active().fonts["label"])
        if notes and notes[i]:
            ax.text(
                0.5,
                0.5,
                notes[i],
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=active().fonts["note"],
                wrap=True,
                bbox=active().label_box,
            )
        axes.append(ax)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [
        ax.get_tightbbox(renderer).transformed(fig.dpi_scale_trans.inverted())
        for ax in axes
    ]
    frames = [
        ax.get_window_extent(renderer).transformed(fig.dpi_scale_trans.inverted())
        for ax in axes
    ]
    left = max(f.x0 - b.x0 for f, b in zip(frames, boxes))
    right = max(b.x1 - f.x1 for f, b in zip(frames, boxes))
    bottom = max(f.y0 - b.y0 for f, b in zip(frames, boxes))
    top = max(b.y1 - f.y1 for f, b in zip(frames, boxes))
    gap, pad = 4 / 25.4, MAP_PADDING_MM / 25.4
    cell_width, cell_height = left + width + right, bottom + height + top
    canvas_width = columns * cell_width + (columns - 1) * gap + 2 * pad
    canvas_height = rows * cell_height + (rows - 1) * gap + 2 * pad
    fig.set_size_inches(canvas_width, canvas_height)
    for i, ax in enumerate(axes):
        row, col = divmod(i, columns)
        ax.set_position(
            (
                (pad + col * (cell_width + gap) + left) / canvas_width,
                (pad + (rows - row - 1) * (cell_height + gap) + bottom) / canvas_height,
                width / canvas_width,
                height / canvas_height,
            )
        )
    fig.canvas.draw()
    return fig
