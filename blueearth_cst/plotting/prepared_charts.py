"""Draw prepared annual series and monthly bands without scientific preparation.

Callers own ordering, units, statistical meaning, style context and export.
Arrays are read without mutation; masked values and NaNs retain their gaps.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Annotation
from numpy.typing import NDArray

from blueearth_cst.plotting import fundamentals as f
from blueearth_cst.plotting.preset import active

TREND_DASH = (0, (5, 2.5))


@dataclass(frozen=True)
class PreparedLine:
    """A labelled numeric or datetime series; scientific masks are caller-owned."""

    label: str
    x: object
    y: object
    color: str
    linestyle: object = "-"
    marker: str = ""
    linewidth: float | None = None


def series_panel(
    lines: Sequence[PreparedLine],
    *,
    xlabel: str,
    ylabel: str,
    ticks: tuple[Sequence, Sequence[str]] | None = None,
    xlim: tuple | None = None,
    log_y: bool = False,
    height_mm: float | None = None,
) -> Figure:
    """Draw one prepared comparison panel on the standard single-chart canvas.

    Missing values retain gaps. Two or more lines get the canonical inside
    legend; a single line has none (the caption names it). ``log_y`` drops
    non-positive values from view. The caller owns units, support and export.
    """
    if not lines:
        raise ValueError("supply at least one prepared line")
    for line in lines:
        _vector(line.y, "line values")
        if np.asanyarray(line.x).ndim != 1 or len(line.x) != len(line.y):
            raise ValueError("line coordinates must have matching vector lengths")
    fig, axes = f.new_fig(height_mm or active().heights["single"])
    ax = axes[0, 0]
    handles = []
    for line in lines:
        style = f.time_series_style(line.label, line.color)
        style["linestyle"] = line.linestyle
        if line.linewidth is not None:
            style["linewidth"] = line.linewidth
        y = np.asanyarray(line.y, dtype=float)
        if log_y:
            y = np.where(y > 0, y, np.nan)
        (artist,) = ax.plot(
            line.x,
            y,
            label=line.label,
            marker=line.marker,
            markevery=max(1, len(y) // 12),
            **style,
        )
        handles.append(artist)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    if log_y:
        ax.set_yscale("log")
    else:
        ax.set_ylim(0, None)
    if xlim is not None:
        ax.set_xlim(*xlim)
    if np.issubdtype(np.asanyarray(lines[0].x).dtype, np.datetime64):
        from matplotlib.dates import AutoDateLocator, ConciseDateFormatter

        locator = AutoDateLocator(minticks=3, maxticks=5)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(ConciseDateFormatter(locator))
        f.date_year_ticks(ax)
    if ticks is not None:
        ax.set_xticks(ticks[0], ticks[1])
        ax.set_xticks([], minor=True)
    if not any(np.isfinite(np.asanyarray(line.y)).any() for line in lines):
        ax.set_yticks([])
        ax.text(
            0.5,
            0.5,
            "No common support",
            transform=ax.transAxes,
            ha="center",
            va="center",
        )
    f.time_series_grid(ax)
    if len(handles) > 1:
        f.inside_legend(fig, ax, handles, lines=handles)
    return fig


@dataclass(frozen=True)
class AnnualLine:
    """One source's values, already aligned with the supplied display years."""

    label: str
    color: str
    marker: str
    values: NDArray[np.number]


@dataclass(frozen=True)
class MonthlyBand:
    """A supplied mean and envelope in the caller's twelve-month label order."""

    label: str
    color: str
    marker: str
    mean: NDArray[np.number]
    lower: NDArray[np.number]
    upper: NDArray[np.number]


@dataclass(frozen=True)
class TrendSegment:
    """Already evaluated fitted endpoints and their caller-formatted annotation."""

    color: str
    years: tuple[float, float]
    values: tuple[float, float]
    label: str


def _vector(value: object, name: str, length: int | None = None) -> None:
    array = np.asanyarray(value)
    if array.ndim != 1 or not np.issubdtype(array.dtype, np.number):
        raise ValueError(f"{name} must be a one-dimensional numeric array")
    if length is not None and len(array) != length:
        raise ValueError(f"{name} must contain {length} values")


def _annual_inputs(years: NDArray[np.number], lines: Sequence[AnnualLine]) -> None:
    _vector(years, "years")
    if not len(years):
        raise ValueError("years must not be empty")
    for line in lines:
        _vector(line.values, "annual values", len(years))


def _trend_inputs(trends: Sequence[TrendSegment]) -> None:
    for trend in trends:
        _vector(trend.years, "trend years", 2)
        _vector(trend.values, "trend values", 2)


def _identity_handles(sources: Sequence[AnnualLine | MonthlyBand]) -> list[Line2D]:
    return [
        Line2D(
            [],
            [],
            marker=source.marker,
            label=source.label,
            **f.time_series_style(source.label, source.color),
        )
        for source in sources
    ]


def draw_annual_lines(
    ax: Axes,
    years: NDArray[np.number],
    lines: Sequence[AnnualLine],
) -> list[Line2D]:
    """Draw source lines without changing ticks, legends or margins."""
    _annual_inputs(years, lines)
    artists = []
    for line in lines:
        artists.extend(
            ax.plot(
                years,
                line.values,
                marker=line.marker,
                label=line.label,
                **f.time_series_style(line.label, line.color),
            )
        )
    return artists


#: Corners tried for stacked slope labels, in order of preference.
_LABEL_CORNERS = ("upper right", "upper left", "lower right", "lower left")


def draw_annual_trends(
    ax: Axes,
    trends: Sequence[TrendSegment],
    *,
    reserved: Sequence[str] = (),
) -> tuple[list[Line2D], list[Annotation]]:
    """Draw supplied trend segments and stack their slope labels in free space.

    Labels sit together in the axes corner whose stack crosses the fewest drawn
    segments and markers; when every corner is occupied, the y-range gains
    headroom and the corners are tried again (cst-style: slope labels off
    their lines). ``reserved`` names corners kept free, such as one a legend
    drawn afterwards will take.
    """
    _trend_inputs(trends)
    lines = []
    for trend in trends:
        lines.extend(
            ax.plot(
                trend.years,
                trend.values,
                color=trend.color,
                lw=active().lines["ref"],
                ls=TREND_DASH,
                alpha=0.6,
            )
        )
    if not trends:
        return lines, []
    ax.margins(y=0.08)
    fontsize = active().fonts["tick"]
    # Highest trend end on top, so the stack reads in the order of the lines.
    ordered = sorted(trends, key=lambda trend: trend.values[-1], reverse=True)
    annotations = [
        ax.annotate(
            trend.label,
            (0, 0),
            xycoords="axes fraction",
            xytext=(0, 0),
            textcoords="offset points",
            fontsize=fontsize,
            color=trend.color,
            bbox=dict(active().label_box),
        )
        for trend in ordered
    ]
    corners = [corner for corner in _LABEL_CORNERS if corner not in reserved]
    _place_in_free_corner(ax, annotations, corners, step=1.9 * fontsize)
    return lines, annotations


def _place_in_free_corner(
    ax: Axes, annotations: Sequence[Annotation], corners: Sequence[str], *, step: float
) -> None:
    """Stack ``annotations`` in the least occupied corner of ``ax``."""
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    drawn = [line for line in ax.lines if line.get_visible()]
    pad = 3 * fig.dpi / 72

    def place(corner: str) -> int:
        vertical, horizontal = corner.split()
        x = 0.02 if horizontal == "left" else 0.98
        y = 0.97 if vertical == "upper" else 0.03
        sign = -1 if vertical == "upper" else 1
        for i, annotation in enumerate(annotations):
            rank = i if vertical == "upper" else len(annotations) - 1 - i
            annotation.xy = (x, y)
            annotation.set_position((0, sign * rank * step))
            annotation.set_horizontalalignment(horizontal)
            annotation.set_verticalalignment("top" if vertical == "upper" else "bottom")
        score = 0
        for annotation in annotations:
            # Padded so a label also clears the markers drawn at its vertices.
            box = annotation.get_window_extent(renderer).padded(pad)
            for line in drawn:
                path = line.get_transform().transform_path(line.get_path())
                if len(path.vertices) > 1 and path.intersects_bbox(box, filled=False):
                    score += 1
                score += int(box.count_contains(path.vertices))
        return score

    def best() -> tuple[int, str]:
        return min((place(corner), i, corner) for i, corner in enumerate(corners))[::2]

    score, corner = best()
    if score:
        low, high = ax.get_ylim()
        ax.set_ylim(low, high + (high - low) * 0.1 * len(annotations))
        fig.canvas.draw()
        score, corner = best()
    place(corner)


def annual_series(
    years: NDArray[np.number],
    lines: Sequence[AnnualLine],
    *,
    ylabel: str,
    trends: Sequence[TrendSegment] = (),
) -> Figure:
    """Draw the standard annual chart from aligned values and retained fits."""
    _annual_inputs(years, lines)
    _trend_inputs(trends)
    fig, axes = f.new_fig(active().heights["single"])
    ax = axes[0, 0]
    draw_annual_lines(ax, years, lines)
    displayed = years
    if len(lines) == 1:
        finite = np.isfinite(lines[0].values)
        if finite.any():
            displayed = years[finite]
    f.year_ticks(ax, displayed)
    ax.margins(y=0.08)
    # Several series share a stacked inside legend (cst-style default); the
    # slope labels then keep clear of its corner.
    handles, _ = ax.get_legend_handles_labels()
    corner = (
        f.inside_legend(fig, ax, handles, lines=ax.lines) if len(lines) > 1 else None
    )
    draw_annual_trends(ax, trends, reserved=(corner,) if corner else ())
    ax.set_ylabel(ylabel)
    f.time_series_grid(ax)
    return fig


def monthly_cycle(
    bands: Sequence[MonthlyBand],
    *,
    month_labels: Sequence[str],
    ylabel: str,
    band_label: str,
    zero: bool,
) -> Figure:
    """Draw twelve supplied means/envelopes; labels define their display order."""
    if len(month_labels) != 12:
        raise ValueError("month_labels must contain twelve labels")
    for band in bands:
        for name in ("mean", "lower", "upper"):
            _vector(getattr(band, name), f"monthly {name}", 12)
    fig, axes = f.new_fig(active().heights["single"])
    ax = axes[0, 0]
    x = np.arange(12)
    top = 0.0
    fills = []
    lines = []
    for band in bands:
        fills.append(
            ax.fill_between(
                x,
                band.lower,
                band.upper,
                color=band.color,
                alpha=active().band_alpha,
                lw=0,
            )
        )
        lines.extend(
            ax.plot(
                x,
                band.mean,
                marker=band.marker,
                **f.time_series_style(band.label, band.color),
            )
        )
        finite = np.ma.asarray(band.upper).compressed()
        finite = finite[np.isfinite(finite)]
        if finite.size:
            top = max(top, float(finite.max()))
    ax.set_xticks(x, month_labels)
    ax.set_xlim(-0.5, 11.5)
    if zero:
        ax.set_ylim(0, max(top * 1.08, 1))
    else:
        ax.margins(y=0.08)
    ax.set_ylabel(ylabel)
    f.time_series_grid(ax)
    spread = Patch(
        facecolor=active().colors["muted"],
        alpha=active().band_alpha,
        edgecolor="none",
        label=band_label,
    )
    # One series needs no key: the caption names the source and the band.
    if len(bands) > 1:
        f.inside_legend(fig, ax, [*_identity_handles(bands), spread], fills, lines)
    return fig
