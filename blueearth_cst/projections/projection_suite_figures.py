"""WF2 suite artists: plot prepared tables, never recompute climate statistics."""

import matplotlib

matplotlib.use("Agg")
import zlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.legend_handler import HandlerPatch, HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle
from matplotlib.ticker import MaxNLocator, MultipleLocator

from blueearth_cst.plotting.fundamentals import (
    MM,
    inside_legend,
    new_fig,
    time_series_grid,
    time_series_style,
    year_ticks,
    ygrid,
)
from blueearth_cst.plotting.preset import active, use_preset
from blueearth_cst.projections.projection_analysis import (
    MIN_MODELS_IQR,
    MONTH_DAYS,
    SEASON_MONTHS,
)
from blueearth_cst.projections.projection_figures import (
    SCENARIO_COLORS,
    figure_key,
    scenario_label,
)
from blueearth_cst.shared.plot_preset import (
    CST_PRESET,
    FS_NOTE,
    FS_TICK,
    H_SINGLE,
    H_STACK2,
    INK,
    LW_RANGE,
    LW_REF,
    MUTED,
    W_COL1,
    W_FULL,
    W_MID,
)

STRIP_PERIODS = ("annual", "DJF", "MAM", "JJA", "SON")
MONTHS = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)


def _color(scenario):
    return SCENARIO_COLORS.get(scenario, MUTED)


_label = scenario_label


def _scenarios(table, order=None):
    found = set(table.scenario.dropna())
    return [s for s in (order or SCENARIO_COLORS) if s in found] + sorted(
        found - set(order or SCENARIO_COLORS)
    )


def _panels(periods, ylabel):
    fig, axes = new_fig(H_SINGLE, ncols=len(periods), width_mm=W_FULL, sharey=True)
    for i, (ax, period) in enumerate(zip(axes.flat, periods, strict=True)):
        ax.text(
            0.02,
            1.02,
            f"{chr(97 + i)})",
            transform=ax.transAxes,
            va="bottom",
            color=INK,
            fontsize=FS_NOTE,
        )
        ax.set_xlabel("Annual" if period == "annual" else period)
        ygrid(ax)
    axes.flat[0].set_ylabel(ylabel)
    return fig, axes.flat


def _legend(fig, scenarios):
    fig.legend(
        handles=[
            Line2D([], [], color=_color(s), marker="o", label=_label(s))
            for s in scenarios
        ],
        loc="outside upper center",
        ncols=max(1, len(scenarios)),
    )


#: The historical-variability band: the mean change the models' own
#: year-to-year variability gives on its own (``noise_halfwidth``).
NOISE_FILL = "#dfe4e7"

#: The Historical group of the seasonal-values grids.
HISTORICAL_COLOR = "#5b6770"


def _dry_cell(xy, width, height, **kw):
    """A hatched mostly-dry area: excluded sign cells, dry panels and months.

    Hatched rather than flat gray, which would read like the palest agreement
    class or the historical-variability band.
    """
    return Rectangle(
        xy,
        width,
        height,
        facecolor="white",
        edgecolor="#cfd6da",
        hatch="///",
        lw=0,
        **kw,
    )


def _mostly_dry(rows):
    """Whether at most half the models in prepared summary ``rows`` remain.

    For precipitation the exclusions are the analysis dry-reference rule in
    practice; the figures shade rather than drop these periods.
    """
    if rows.empty or "n_models_excluded" not in rows:
        return False
    kept = pd.to_numeric(rows.n_models, errors="coerce").sum()
    excluded = pd.to_numeric(rows.n_models_excluded, errors="coerce").sum()
    return excluded > 0 and kept <= excluded


#: Why a robustness cell has no class, in the words the matrix legend
#: ("Excluded (…)") and the caption share. The dry rule takes precedence and
#: keeps its own wording.
UNCLASSIFIED_REASONS = {
    "no_change": "no model change",
    "few_variability": "too few models with a variability estimate",
}


def _unclassified(row):
    """Why a cell has no robustness class, from its row ("" when it has one).

    No model has a change (``n`` is 0), or models have one but at most half
    of them have a variability estimate (the analysis majority rule,
    ``has_variability_majority``).
    """
    category = row.get("robustness")
    if isinstance(category, str) and category:
        return ""
    return UNCLASSIFIED_REASONS["few_variability" if row.n > 0 else "no_change"]


def _dry_excluded(data):
    """Precipitation cells left with at most half their scenario's largest support.

    The matrix's dry rule: the dry threshold left too few models for
    agreement to mean much. ``data`` holds one variable/quantity's rows.
    """
    return data.n <= 0.5 * data.groupby("scenario").n.transform("max")


def unclassified_cells(tables, window_id=""):
    """The reasons the robustness matrix hatches a shown cell for want of a class.

    Shown cells are the annual and seasonal mean changes; dry-excluded
    precipitation cells are left to :func:`dry_shading`, as the dry rule
    takes precedence. Returns the reasons present, in the
    ``UNCLASSIFIED_REASONS`` order and wording.
    """
    data = tables.get("sign_agreement", pd.DataFrame())
    if data.empty or "robustness" not in data:
        return []
    data = data.loc[(data.window_id == window_id) & (data.statistic == "mean")]
    temp = data.loc[(data.variable == "temp") & (data.quantity == "change")]
    precip = data.loc[(data.variable == "precip") & (data.quantity == "change_pct")]
    shown = pd.concat([temp, precip.loc[~_dry_excluded(precip)]])
    shown = shown.loc[shown.period.isin(STRIP_PERIODS)]
    found = {_unclassified(row) for _, row in shown.iterrows()}
    return [reason for reason in UNCLASSIFIED_REASONS.values() if reason in found]


def dry_shading(filename, tables, record, window_id=""):
    """Whether a product shades any mostly-dry period (the artists' own rules)."""
    key = figure_key(filename)
    if "precipitation" not in key and key != "sign-agreement.png":
        return False
    if key == "sign-agreement.png":
        data = tables.get("sign_agreement", pd.DataFrame())
        if data.empty:
            return False
        data = data.loc[
            (data.window_id == window_id)
            & (data.statistic == "mean")
            & (data.variable == "precip")
            & (data.quantity == "change_pct")
        ]
        support = data.groupby("scenario").n.transform("max")
        return bool((data.n <= 0.5 * support).any())
    if key in GRID_PRODUCTS:
        name, variable, quantity, statistic = GRID_PRODUCTS[key]
        if variable != "precip" or not (
            quantity == "change_pct" or statistic in ("sd", "cv")
        ):
            return False
        data = tables.get(SUMMARIES[name], pd.DataFrame())
        periods, by = SEASONS, ["period"]
    elif key.startswith("monthly-change-"):
        data = tables.get("change_summary", pd.DataFrame())
        quantity, statistic, periods, by = (
            "change_pct",
            "mean",
            MONTHS,
            ["period", "scenario"],
        )
    else:
        return False
    if data.empty:
        return False
    data = data.loc[
        (data.window_id == window_id)
        & (data.variable == "precip")
        & (data.quantity == quantity)
        & (data.statistic == statistic)
        & data.period.isin(periods)
    ]
    source = GRID_PRODUCTS[key][0] if key in GRID_PRODUCTS else "model_changes"
    if source in tables:  # as drawn
        data = data.loc[
            data.scenario.isin(
                grid_support(filename, tables, window_id).get("models", {})
            )
        ]
    return any(_mostly_dry(rows) for _, rows in data.groupby(by))


SEASONS = tuple(SEASON_MONTHS)


def reference_amounts(climatology, scenarios=None):
    """Reference precipitation per period (mm), from the prepared climatology.

    The ensemble-median monthly reference rate times each month's days, summed
    over the period: the seasonal-cycle figure's historical line as an amount,
    so a percentage change can be read against how much falls. Uses the first
    displayed scenario's models, as the seasonal-cycle figure does.
    """
    data = climatology.loc[
        (climatology.variable == "precip") & (climatology.side == "reference")
    ]
    if data.empty:
        return {}
    rates = (
        data.loc[data.scenario == _scenarios(data, scenarios)[0]]
        .set_index("period")["median"]
        .reindex(MONTHS)
    )
    return {
        period: sum(rates[m] * MONTH_DAYS[m] for m in months)
        for period, months in {"annual": MONTHS, **SEASON_MONTHS}.items()
    }


def shown_scenarios(table, scenarios=None):
    """Scenarios with at least ``MIN_MODELS_IQR`` models with a value, if any.

    A handful of points reads as a distribution it is not, so sparser
    scenarios are left out of the seasonal grids; captions name them.
    Returns (shown, dropped) with dropped as {scenario: model count}.
    """
    support = (
        table.loc[np.isfinite(table.value.astype(float))]
        .groupby("scenario")
        .model.nunique()
    )
    order = [s for s in _scenarios(table, scenarios) if s != "historical"]
    shown = [s for s in order if support.get(s, 0) >= MIN_MODELS_IQR]
    # A small ensemble where no scenario reaches the minimum keeps them all:
    # the rule removes a sparse scenario beside fuller ones, not the figure.
    if not shown:
        shown = [s for s in order if support.get(s, 0)]
    return shown, {s: int(support.get(s, 0)) for s in order if s not in shown}


#: Seasonal-grid products: (model table, variable, quantity, statistic). The
#: summary table is the model table's summary twin.
GRID_PRODUCTS = {
    "change-temperature.png": ("model_changes", "temp", "change", "mean"),
    "change-precipitation-pct.png": ("model_changes", "precip", "change_pct", "mean"),
    "values-precipitation-total.png": ("seasonal_values", "precip", "value", "total"),
    "values-temperature-mean.png": ("seasonal_values", "temp", "value", "mean"),
    "values-precipitation-sd.png": ("seasonal_values", "precip", "value", "sd"),
    "values-temperature-sd.png": ("seasonal_values", "temp", "value", "sd"),
    "values-precipitation-cv.png": ("seasonal_values", "precip", "value", "cv"),
}
#: Monthly-change products: (variable, quantity) of the model changes.
MONTHLY_PRODUCTS = {
    "monthly-change-temperature.png": ("temp", "change"),
    "monthly-change-precipitation.png": ("precip", "change_pct"),
}
SUMMARIES = {
    "model_changes": "change_summary",
    "seasonal_values": "seasonal_values_summary",
}
#: Y-axis unit per (variable, quantity, statistic); the title says the rest.
GRID_UNITS = {
    ("temp", "change", "mean"): "°C",
    ("precip", "change_pct", "mean"): "%",
    ("precip", "value", "total"): "mm (season total)",
    ("temp", "value", "mean"): "°C",
    ("precip", "value", "sd"): "mm (season total)",
    ("temp", "value", "sd"): "°C",
    ("precip", "value", "cv"): "%",
}


def grid_support(filename, tables, window_id="", scenarios=None):
    """Models per shown group (min and max over seasons) and dropped scenarios.

    For the seasonal-grid captions, which report model counts instead of
    printing them in the panels. Empty for other products.
    """
    key = figure_key(filename)
    if key in GRID_PRODUCTS:
        name, variable, quantity, statistic = GRID_PRODUCTS[key]
        periods = SEASONS
    elif key in MONTHLY_PRODUCTS:
        variable, quantity = MONTHLY_PRODUCTS[key]
        name, statistic, periods = "model_changes", "mean", MONTHS
    else:
        return {}
    data = tables[name]
    data = data.loc[
        (data.variable == variable)
        & (data.quantity == quantity)
        & (data.statistic == statistic)
        & data.period.isin(periods)
    ]
    if window_id and "window_id" in data:
        data = data.loc[data.window_id == window_id]
    shown, dropped = shown_scenarios(data, scenarios)
    finite = data.loc[np.isfinite(data.value.astype(float))]
    counts = finite.groupby(["scenario", "period"]).model.nunique()
    groups = (["historical"] if quantity == "value" else []) + shown
    return {
        "models": {
            s: [int(counts[s].min()), int(counts[s].max())]  # JSON-stable
            for s in groups
            if s in counts.index.get_level_values(0)
        },
        "dropped": dropped,
    }


def _round_axis(ax, low, high, floor=None):
    """Y limits and ticks on 1-2-5 steps, at most 8 labels, with a margin.

    A limit moves one step further out when the data sit within 3% of the
    range from it, so points stay clear of the frame; ``floor`` pins the lower
    end (0 for amounts) with a sliver below it.
    """
    ticks = MaxNLocator(nbins=7, steps=[1, 2, 5, 10]).tick_values(low, high)
    step = ticks[1] - ticks[0]
    top, bottom = ticks[ticks >= high].min(), ticks[ticks <= low].max()
    if top - high < 0.03 * (top - bottom):
        top += step
    if floor is not None:
        bottom = floor - 0.03 * (top - floor)
    elif low - bottom < 0.03 * (top - bottom):
        bottom -= step
    ax.yaxis.set_major_locator(MultipleLocator(step))
    ax.set_ylim(bottom, top)


def _group(ax, x, values, color, row, seed):
    """Model points, the prepared median tick and IQR band of one group."""
    values = np.sort(values[np.isfinite(values)])
    rng = np.random.default_rng(zlib.crc32(seed.encode()))
    if row is not None and row.iqr_shown:
        ax.add_patch(
            Rectangle(
                (x - 0.3, row.q25),
                0.6,
                row.q75 - row.q25,
                facecolor=color,
                alpha=0.22,
                lw=0,
                zorder=2,
            )
        )
    ax.scatter(
        x + rng.uniform(-0.16, 0.16, len(values)),
        values,
        color=tuple(0.8 * c for c in to_rgb(color)),
        edgecolors="white",
        linewidths=0.3,
        s=10,
        alpha=0.7,
        zorder=4,
    )
    if row is not None and np.isfinite(row["median"]):
        ax.plot(
            [x - 0.3, x + 0.3],
            [row["median"]] * 2,
            color=color,
            lw=1.8,
            solid_capstyle="butt",
            zorder=5,
        )


def season_grid(
    models,
    summary,
    *,
    variable,
    quantity,
    statistic="mean",
    scenarios=None,
    amounts=None,
):
    """Seasonal 2x2 grid of model points, median and IQR per scenario.

    Changes (``quantity`` "change"/"change_pct") share one y-axis across
    seasons, with the historical-variability band. Seasonal values
    (``"value"``: total, mean, sd, cv) add a Historical group and give each
    season its own axis, so dry seasons are not squeezed. Precipitation %
    changes, SD and CV hatch mostly-dry seasons. The y-axis shows the unit
    only; periods go in the title and caption.
    """
    pick = lambda t: t.loc[  # noqa: E731
        (t.variable == variable)
        & (t.quantity == quantity)
        & t.period.isin(SEASONS)
        & (t.statistic == statistic)
    ]
    models, sums = pick(models), pick(summary)
    scen, _ = shown_scenarios(models, scenarios)
    totals = quantity == "value"
    groups = (["historical"] if totals else []) + scen
    unit = GRID_UNITS[(variable, quantity, statistic)]
    # Amounts, spreads and CV start at zero; mean temperature does not.
    floor = 0 if totals and statistic != "mean" else None
    fig, grid = new_fig(2 * 65, nrows=2, ncols=2, width_mm=W_FULL, sharey=not totals)
    values = models.loc[models.scenario.isin(groups), "value"].to_numpy(float)
    values = np.r_[0, values[np.isfinite(values)]]
    for i, (ax, season) in enumerate(zip(grid.flat, SEASONS, strict=True)):
        panel = sums.loc[sums.period == season]
        title = f"{chr(97 + i)}) {season}"
        if amounts and np.isfinite(amounts.get(season, np.nan)):
            title += f" · ref. ≈{amounts[season]:.0f} mm"
        dry = (
            variable == "precip"
            and (quantity == "change_pct" or statistic in ("sd", "cv"))
            and _mostly_dry(panel.loc[panel.scenario.isin(scen)])
        )
        if dry:
            ax.add_patch(_dry_cell((0, 0), 1, 1, transform=ax.transAxes, zorder=0))
            title += " · dry"
        ax.set_title(title, loc="left")
        if not scen:
            ax.text(
                0.5,
                0.5,
                "No eligible\nmodel estimates",
                transform=ax.transAxes,
                ha="center",
                va="center",
                color=MUTED,
                fontsize=FS_NOTE,
            )
            ax.set_xticks([])
            if i % 2 == 0:
                ax.set_ylabel(unit)
            continue
        if totals:
            local = models.loc[
                (models.period == season) & models.scenario.isin(groups), "value"
            ].to_numpy(float)
            local = local[np.isfinite(local)]
            if not len(local):
                local = np.array([0.0, 1.0])
            low = 0 if floor is not None else local.min()
            _round_axis(ax, low, local.max(), floor=floor)
        else:
            _round_axis(ax, values.min(), values.max())
            if not dry and "noise_halfwidth" in panel:
                half = panel.noise_halfwidth.astype(float).median()
                if np.isfinite(half):
                    ax.axhspan(-half, half, color=NOISE_FILL, lw=0, zorder=0.5)
        ygrid(ax)
        if floor is not None or not totals:
            ax.axhline(0, color=MUTED, lw=LW_REF)
        # The Historical group sits left of a divider, set back from the
        # scenarios so its label does not crowd theirs.
        first = int(totals)
        xs = ([-0.35] if totals else []) + [first + j for j in range(len(scen))]
        for x, s in zip(xs, groups, strict=True):
            rows = panel.loc[panel.scenario == s]
            _group(
                ax,
                x,
                models.loc[
                    (models.period == season) & (models.scenario == s), "value"
                ].to_numpy(float),
                HISTORICAL_COLOR if s == "historical" else _color(s),
                rows.iloc[0] if len(rows) else None,
                f"{season}:{s}",
            )
        if totals:
            ax.axvline(0.4, color=MUTED, lw=0.5, ls=":")
        ax.set_xticks(
            xs, ["Historical" if s == "historical" else _label(s) for s in groups]
        )
        ax.tick_params(axis="x", length=0, pad=2)
        ax.set_xlim(xs[0] - 0.65, xs[-1] + 0.6)
        if i % 2 == 0:
            ax.set_ylabel(unit)
    return fig


def seasonal_figure(climatology, changes, summary, *, variable, scenarios=None):
    """Monthly median climatologies, with only the historical model range shaded."""
    data = climatology.loc[climatology.variable == variable]
    fig, axes = new_fig(H_SINGLE, width_mm=W_MID)
    ax = axes[0, 0]
    scen = _scenarios(data, scenarios)
    unit = "°C" if variable == "temp" else "mm d⁻¹"
    historical = (
        data.loc[(data.scenario == scen[0]) & (data.side == "reference")]
        .set_index("period")
        .reindex(MONTHS)
    )
    ax.fill_between(
        range(12), historical["min"], historical["max"], color=MUTED, alpha=0.18, lw=0
    )
    ax.plot(range(12), historical["median"], **time_series_style("historical", INK))
    handles = [
        Line2D([], [], label="Historical", **time_series_style("historical", INK))
    ]
    for s in scen:
        future = (
            data.loc[(data.scenario == s) & (data.side == "future")]
            .set_index("period")
            .reindex(MONTHS)
        )
        ax.plot(range(12), future["median"], **time_series_style(s, _color(s)))
        handles.append(
            Line2D([], [], label=_label(s), **time_series_style(s, _color(s)))
        )
    ax.set_xticks(range(12), MONTHS)
    ax.set_xlim(-0.4, 11.4)
    ax.set_ylabel(unit)
    ax.tick_params(axis="both", length=3)
    if variable == "precip":
        ax.set_ylim(bottom=0)
    time_series_grid(ax)
    # Above the axes: the historical range spans both top corners, so an
    # inside legend would cover it.
    fig.legend(handles=handles, loc="outside upper center", ncols=len(handles))
    return fig


def _tint(color, amount):
    """``color`` mixed towards white by ``amount`` (0 keeps it, 1 is white)."""
    return tuple(c + (1 - c) * amount for c in to_rgb(color))


def monthly_change_figure(models, summary, *, variable, scenarios=None):
    """Monthly box plots of model changes, one panel per scenario in two columns.

    Tinted IQR boxes with a median bar and light whiskers to the inter-model
    range, over a continuous historical-variability band. Scenarios with fewer
    than ``MIN_MODELS_IQR`` models are left out, as on the seasonal grids.
    """
    quantity = "change_pct" if variable == "precip" else "change"
    pick = lambda t: t.loc[  # noqa: E731
        (t.variable == variable)
        & (t.statistic == "mean")
        & (t.quantity == quantity)
        & t.period.isin(MONTHS)
    ]
    data = pick(summary)
    scen, _ = shown_scenarios(pick(models), scenarios)
    ncols = min(2, max(1, len(scen)))
    nrows = max(1, (len(scen) + ncols - 1) // ncols)
    fig, axes = new_fig(
        65 * nrows, nrows=nrows, ncols=ncols, width_mm=W_FULL, sharey=True
    )
    shown = data.loc[data.scenario.isin(scen)]
    bounds = np.r_[
        0,
        shown[["min", "max"]].to_numpy(float).ravel(),
        shown.get("noise_halfwidth", pd.Series(dtype=float)).to_numpy(float),
    ]
    bounds = bounds[np.isfinite(bounds)]
    for j, s in enumerate(scen):
        ax = axes.flat[j]
        color = _color(s)
        rows = data.loc[data.scenario == s].set_index("period").reindex(MONTHS)
        for x, (_, row) in enumerate(rows.iterrows()):
            if variable == "precip" and _mostly_dry(rows.iloc[[x]]):
                ax.add_patch(
                    _dry_cell(
                        (x - 0.5, 0), 1, 1, transform=ax.get_xaxis_transform(), zorder=0
                    )
                )
            # Full-width month cells join into one stepped band.
            elif np.isfinite(half := float(row.get("noise_halfwidth", np.nan))):
                ax.add_patch(
                    Rectangle(
                        (x - 0.5, -half),
                        1,
                        2 * half,
                        color=NOISE_FILL,
                        lw=0,
                        zorder=0.5,
                    )
                )
            if not np.isfinite(row["median"]):
                continue
            ax.plot(
                [x] * 2,
                [row["min"], row["max"]],
                color=_tint(color, 0.35),
                lw=LW_RANGE,
                solid_capstyle="butt",
                zorder=2,
            )
            if row.iqr_shown:
                ax.add_patch(
                    Rectangle(
                        (x - 0.3, row.q25),
                        0.6,
                        row.q75 - row.q25,
                        facecolor=_tint(color, 0.7),
                        edgecolor=color,
                        lw=0.6,
                        zorder=3,
                    )
                )
            ax.plot(
                [x - 0.3, x + 0.3],
                [row["median"]] * 2,
                color=tuple(0.8 * c for c in to_rgb(color)),
                lw=1.6,
                solid_capstyle="butt",
                zorder=4,
            )
        ax.set_title(f"{chr(97 + j)}) {_label(s)}", loc="left")
        ax.set_xticks(range(12), MONTHS)
        ax.set_xlim(-0.6, 11.6)
        ax.tick_params(axis="x", length=0, pad=2)
        ax.axhline(0, color=MUTED, lw=LW_REF, zorder=1)
        if len(bounds):
            _round_axis(ax, bounds.min(), bounds.max())
        if j % ncols == 0:
            ax.set_ylabel("%" if variable == "precip" else "°C")
        ygrid(ax)
    if not scen:
        axes.flat[0].text(
            0.5,
            0.5,
            "No eligible\nmodel estimates",
            transform=axes.flat[0].transAxes,
            ha="center",
            va="center",
            color=MUTED,
            fontsize=FS_NOTE,
        )
    for ax in list(axes.flat)[max(1, len(scen)) :]:
        ax.set_visible(False)
    return fig


def ipcc_trajectory(
    envelope,
    *,
    variable,
    scenarios=None,
    members=None,
    windows=(),
    reference=(1985, 2014),
):
    """Prepared annual model medians and ranges, with distinct historical traces."""
    data = envelope.loc[envelope.variable == variable]
    fig, axes = new_fig(H_SINGLE, width_mm=W_MID)
    ax = axes[0, 0]
    scen = _scenarios(data, scenarios)
    handles = []
    if members is not None:
        traces = members.loc[members.variable == variable]
        historical = traces.loc[traces.year <= 2014].drop_duplicates(
            ["model", "member", "year"]
        )
        historical_models = historical.groupby(["model", "year"]).anomaly.mean()
        historical_range = historical_models.groupby("year").agg(
            ["median", "min", "max"]
        )
        years = np.arange(int(data.year.min()), 2015)
        historical_range = historical_range.reindex(years)
        ax.fill_between(
            years,
            historical_range["min"],
            historical_range["max"],
            color=MUTED,
            alpha=0.12,
            lw=0,
        )
        ax.plot(
            years, historical_range["median"], **time_series_style("historical", INK)
        )
        handles.append(
            Line2D([], [], label="Historical", **time_series_style("historical", INK))
        )
        for _, member in historical.groupby(["model", "member"]):
            member = member.set_index("year").sort_index()
            years = np.arange(member.index.min(), member.index.max() + 1)
            ax.plot(
                years,
                member.reindex(years).anomaly,
                color=MUTED,
                lw=0.5,
                alpha=0.13,
                zorder=0.5,
            )
        for (scenario, _, _), member in traces.loc[traces.year >= 2014].groupby(
            ["scenario", "model", "member"]
        ):
            member = member.set_index("year").sort_index()
            years = np.arange(member.index.min(), member.index.max() + 1)
            ax.plot(
                years,
                member.reindex(years).anomaly,
                color=_color(scenario),
                lw=0.5,
                alpha=0.13,
                zorder=0.5,
            )
    for s in scen:
        sub = data.loc[data.scenario == s].sort_values("year")
        if members is not None:
            sub = sub.loc[sub.year >= 2014]
        if sub.empty:
            continue
        years = np.arange(sub.year.min(), sub.year.max() + 1)
        sub = sub.set_index("year").reindex(years)
        ax.plot(years, sub["median"], **time_series_style(s, _color(s)))
        handles.append(
            Line2D([], [], label=_label(s), **time_series_style(s, _color(s)))
        )
        ax.fill_between(
            years,
            sub["min"].astype(float),
            sub["max"].astype(float),
            color=_color(s),
            alpha=0.12,
            lw=0,
        )
    for window in windows:
        a, b = window["used"]
        ax.axvspan(a - 0.5, b + 0.5, color="#d9d6d4", lw=0, zorder=0)
    ax.axvline(2014.5, color=MUTED, lw=LW_REF, ls="--", gid="scenario-handover")
    ax.axhline(0, color=MUTED, lw=LW_REF)
    ax.set(
        xlabel="Year",
        ylabel=f"Relative to {reference[0]}–{reference[1]} ({'%' if variable == 'precip' else '°C'})",
    )
    year_ticks(ax, np.arange(int(data.year.min()), int(data.year.max()) + 1))
    if data.year.max() - data.year.min() > 100:
        ax.set_xticks(
            np.arange(
                int(data.year.min()) // 20 * 20 + 20, int(data.year.max()) + 1, 20
            )
        )
        ax.set_xticks(_five_year_minor(data.year), minor=True)
        ax.set_xlim(data.year.min() - 0.5, data.year.max() + 0.5)
    ax.tick_params(axis="y", length=3)
    time_series_grid(ax)
    inside_legend(
        fig,
        ax,
        handles=handles,
        bands=ax.collections,
        lines=ax.lines,
    )
    return fig


def _five_year_minor(years):
    """Minor ticks on five-year multiples for century-long annual axes."""
    start, end = int(years.min()), int(years.max())
    return np.arange(-(-start // 5) * 5, end + 1, 5)


def annual_overview(
    members, *, variable, scenarios=None, reference=(1985, 2014), windows=()
):
    """Unsmoothed absolute values and anomalies; scenarios wrap in column pairs.

    Gray historical traces are deduplicated across scenarios, with their black
    member median. Scenario envelopes are member ranges and medians, never
    claimed to be equal-model reductions. Missing years remain gaps.
    """
    data = members.loc[members.variable == variable]
    scen = _scenarios(data, scenarios)
    ncols = min(2, len(scen))
    blocks = (len(scen) + ncols - 1) // ncols
    fig, axes = new_fig(
        H_STACK2 * blocks,
        nrows=2 * blocks,
        ncols=ncols,
        width_mm=W_FULL,
        sharex=True,
        sharey="row",
    )
    for block in range(1, blocks):
        for r in range(2):
            axes[2 * block + r, 0].sharey(axes[r, 0])
    for j in range(len(scen), blocks * ncols):
        for r in range(2):
            axes[2 * (j // ncols) + r, j % ncols].set_visible(False)
    hist = data.loc[data.year <= 2014].drop_duplicates(["model", "member", "year"])
    future = data.loc[data.year >= 2014]
    historical_alpha = 0.13
    labels = (
        "mm yr⁻¹" if variable == "precip" else "°C",
        f"Relative to {reference[0]}–{reference[1]} ({'%' if variable == 'precip' else '°C'})",
    )
    for r, column in enumerate(("value", "anomaly")):
        for j, s in enumerate(scen):
            ax = axes[2 * (j // ncols) + r, j % ncols]
            for _, member in hist.groupby(["model", "member"]):
                member = member.set_index("year").sort_index()
                years = np.arange(member.index.min(), member.index.max() + 1)
                ax.plot(
                    years,
                    member.reindex(years)[column],
                    color=MUTED,
                    lw=0.5,
                    alpha=historical_alpha,
                )
            median = hist.groupby("year")[column].median()
            if len(median):
                years = np.arange(median.index.min(), median.index.max() + 1)
                ax.plot(
                    years,
                    median.reindex(years),
                    **time_series_style("historical", "black"),
                    gid="historical-median",
                )
            sub = future.loc[future.scenario == s]
            member_alpha = 0.13
            for _, member in sub.groupby(["model", "member"]):
                member = member.set_index("year").sort_index()
                years = np.arange(member.index.min(), member.index.max() + 1)
                ax.plot(
                    years,
                    member.reindex(years)[column],
                    color=_color(s),
                    alpha=member_alpha,
                    lw=0.25,
                )
            env = sub.groupby("year")[column].agg(["min", "max", "median"])
            if not env.empty:
                years = np.arange(env.index.min(), env.index.max() + 1)
                env = env.reindex(years)
                ax.fill_between(
                    years, env["min"], env["max"], color=_color(s), alpha=0.25, lw=0
                )
                ax.plot(years, env["median"], **time_series_style(s, _color(s)))
            ax.axvline(2014.5, color=MUTED, lw=LW_REF, ls="--", gid="scenario-handover")
            for window in windows:
                a, b = window["used"]
                ax.axvspan(
                    a - 0.5,
                    b + 0.5,
                    color="#d9d6d4",
                    zorder=0,
                    gid=f"window:{window['window_id']}",
                )
            # Letters run in reading order over visible panels only, so a
            # short last block does not skip the hidden slot's letters.
            block, width = j // ncols, min(ncols, len(scen) - j // ncols * ncols)
            letter = chr(97 + 2 * ncols * block + r * width + j % ncols)
            ax.text(
                0.0,
                1.02,
                f"{letter}) {_label(s)} · {'Anomaly' if r else 'Annual'}",
                transform=ax.transAxes,
                ha="left",
                va="bottom",
                fontsize=FS_NOTE,
            )
            if r:
                ax.axhline(0, color=MUTED, lw=LW_REF)
                ax.set_xlabel("Year")
            year_ticks(ax, np.arange(int(data.year.min()), int(data.year.max()) + 1))
            if data.year.max() - data.year.min() > 100:
                ax.set_xticks(
                    np.arange(
                        int(data.year.min()) // 20 * 20 + 20,
                        int(data.year.max()) + 1,
                        20,
                    )
                )
                ax.set_xticks(_five_year_minor(data.year), minor=True)
                ax.set_xlim(data.year.min() - 0.5, data.year.max() + 0.5)
            ax.tick_params(axis="y", length=3)
            ax.tick_params(axis="x", labelbottom=bool(r))
            if j % ncols == 0:
                ax.set_ylabel(labels[r])
            time_series_grid(ax)
    return fig


def pooled_ratio_figure(members, summary, scenarios=None):
    """Member points with prepared geometric-member, equal-model summaries."""
    indicators = (
        ("temp", "std_detrended", "Temp. SD"),
        ("precip", "std_detrended", "Precip. SD"),
        ("precip", "cv_detrended", "Precip. CV"),
    )
    data = members.loc[(members.period == "annual") & np.isfinite(members.ratio)]
    if "variability_eligible" in data:
        data = data.loc[data.variability_eligible]
    scen = _scenarios(data, scenarios)
    fig, axes = new_fig(H_SINGLE, ncols=3, width_mm=W_FULL, sharey=True)
    shown = data.loc[
        ((data.variable == "temp") & (data.statistic == "std_detrended"))
        | (
            (data.variable == "precip")
            & data.statistic.isin(["std_detrended", "cv_detrended"])
        )
    ]
    values = np.r_[1.0, shown.ratio.to_numpy(float)]
    low, high = values.min(), values.max()
    pad = 0.06 * (high - low or 1)
    for i, (ax, (variable, statistic, title)) in enumerate(
        zip(axes.flat, indicators, strict=True)
    ):
        ax.set_title(f"{chr(97 + i)}) {title}", loc="left")
        ax.set_ylim(low - pad, high + pad)
        ax.axhline(1, color=MUTED, lw=LW_REF)
        ax.tick_params(axis="both", length=3)
        ygrid(ax)
        for j, scenario in enumerate(scen):
            color = _color(scenario)
            vals = np.sort(
                data.loc[
                    (data.variable == variable)
                    & (data.statistic == statistic)
                    & (data.scenario == scenario),
                    "ratio",
                ].to_numpy(float)
            )
            rng = np.random.default_rng(
                zlib.crc32(f"pooled:{variable}:{statistic}:{scenario}".encode())
            )
            jitter = rng.choice([-1.0, 1.0], len(vals)) * rng.uniform(
                0.09, 0.2, len(vals)
            )
            ax.scatter(
                j + jitter,
                vals,
                s=10,
                color=tuple(0.65 * c for c in to_rgb(color)),
                edgecolor="white",
                linewidth=0.4,
                alpha=0.4,
                zorder=5,
            )
            rows = summary.loc[
                (summary.period == "annual")
                & (summary.variable == variable)
                & (summary.statistic == statistic)
                & (summary.scenario == scenario)
            ]
            if rows.empty:
                continue
            row = rows.iloc[0]
            ax.plot(
                [j, j], [row["min"], row["max"]], color=color, lw=LW_RANGE, zorder=2
            )
            for end in (row["min"], row["max"]):
                ax.plot(
                    [j - 0.07, j + 0.07],
                    [end, end],
                    color=color,
                    lw=LW_RANGE,
                    solid_capstyle="butt",
                    zorder=2,
                )
            if row.iqr_shown:
                ax.add_patch(
                    Rectangle(
                        (j - 0.25, row.q25),
                        0.5,
                        row.q75 - row.q25,
                        facecolor="white",
                        edgecolor=color,
                        lw=0.9,
                        zorder=3,
                    )
                )
            ax.plot(
                [j - 0.25, j + 0.25], [row["median"]] * 2, color=color, lw=1.5, zorder=4
            )
        ax.set_xticks(range(len(scen)), [""] * len(scen))
        ax.set_xlim(-0.6, len(scen) - 0.4)
    axes.flat[0].set_ylabel("Future / reference")
    legend = fig.legend(
        handles=[Line2D([], [], color=_color(s), label=_label(s)) for s in scen],
        loc="upper right",
        bbox_to_anchor=(0.98, 0.99),
        ncols=max(1, len(scen)),
        frameon=False,
        borderaxespad=0,
    )
    legend.set_in_layout(False)
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.94))
    return fig


#: Numbered cloud markers: 5 pt numerals (one point below the preset, as in
#: the agreement matrix) inside circles just large enough for two digits.
NUMBER_SIZE = FS_NOTE - 1
NUMBER_AREA = 62.0
POINT_ALPHA = 0.8
#: Face opacity of the combined and seasonal clouds' markers (and the
#: combined cloud's arrows); their edges and numerals stay opaque.
FACE_ALPHA = 0.75
#: Combined-cloud markers: open earliest-window circle and the small dots of
#: windows between (areas, pt²), and the arrow into the latest window.
OPEN_AREA = 28.0
DOT_AREA = 8.0
ARROW_STYLE = "-|>,head_length=0.32,head_width=0.16"
ARROW_SCALE = 10.0
ARROW_WIDTH = 0.6
#: Model-key line pitch (pt) and the key width (mm) per column of models.
KEY_STEP = 1.55 * FS_NOTE
KEY_WIDTH_MM = 30
#: Narrowest plotting area (mm) the model key may leave a cloud panel, and the
#: width its tick labels and axis title take beside it. Mid width then allows
#: two key columns beside the annual cloud; full width two beside two panel
#: columns and four beside one.
MIN_PANEL_MM = 45
PANEL_LABELS_MM = 15
#: Canvas height (mm) the key column cannot use: the panel-title band above
#: the first panel's top, where the key starts, and the axis band below. It
#: sets the first estimate of the rows per key column only.
KEY_MARGIN_MM = 20
#: Rounds of growing the canvas until the key fits. Panels sit at the top of
#: their slots, so one round normally closes the shortfall.
KEY_FIT_ATTEMPTS = 4


def model_numbers(models):
    """Stable model numbers, ordered as the coverage table (case-insensitive id).

    Built from the whole model table, so a model keeps its number in every
    window and cloud, even where it has no paired change.
    """
    ids = models.drop_duplicates("model").set_index("model")
    labels = (
        ids.source_id.astype(str)
        if "source_id" in ids
        else pd.Series(ids.index.str.rsplit("/", n=1).str[-1], index=ids.index)
    )
    order = sorted(labels.index, key=lambda m: (labels[m].lower(), m))
    return {m: (i, labels[m]) for i, m in enumerate(order, start=1)}


def _paired(models, period="annual"):
    """Model mean temperature change against precipitation % change, per window."""
    data = models.loc[(models.period == period) & (models.statistic == "mean")]
    keys = ["model", "scenario", "window_id"]
    temp = data.loc[
        (data.variable == "temp") & (data.quantity == "change"), [*keys, "value"]
    ]
    precip = data.loc[
        (data.variable == "precip") & (data.quantity == "change_pct"), [*keys, "value"]
    ]
    return temp.merge(precip, on=keys, suffixes=("_temp", "_precip")).dropna()


def _noise_box(summary, period, scenarios):
    """Half-widths (precipitation %, temperature °C) of the variability box.

    The strips' band: the median ``noise_halfwidth`` across the shown
    scenarios, omitted where either variable has none or precipitation is
    mostly dry.
    """
    if summary is None or "noise_halfwidth" not in summary:
        return None
    rows = summary.loc[
        (summary.period == period)
        & (summary.statistic == "mean")
        & summary.scenario.isin(scenarios)
    ]
    halves = []
    for variable, quantity in (("precip", "change_pct"), ("temp", "change")):
        cell = rows.loc[(rows.variable == variable) & (rows.quantity == quantity)]
        if variable == "precip" and _mostly_dry(cell):
            return None
        halves.append(cell.noise_halfwidth.astype(float).median())
    return tuple(halves) if np.isfinite(halves).all() else None


#: Panels of the boxed clouds: product key -> periods with a variability box.
CLOUD_PERIODS = {
    "change-factor-cloud.png": ("annual",),
    "change-factor-cloud-seasonal.png": SEASONS,
}


def cloud_boxes(tables, window_id="", *, periods=("annual",), scenarios=None):
    """The variability box each cloud panel draws, by period (None if omitted).

    The artists and the caption both take the box from here, so a caption
    mentions the box only when a panel draws one.
    """

    def window(name):
        data = tables[name]
        return data.loc[data.window_id == window_id] if window_id else data

    models, summary = window("model_changes"), window("change_summary")
    return {
        period: _noise_box(
            summary, period, _scenarios(_paired(models, period), scenarios)
        )
        for period in periods
    }


def _luminance(rgb):
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return sum(c * w for c, w in zip(linear, (0.2126, 0.7152, 0.0722), strict=True))


def _numeral_color(face):
    """White or ink, whichever has the higher contrast ratio on ``face``."""
    light = _luminance(face)
    white = 1.05 / (light + 0.05)
    ink = (light + 0.05) / (_luminance(to_rgb(INK)) + 0.05)
    return "white" if white > ink else INK


def _numbered(ax, points, numbers, color, z=3.0, face_alpha=None):
    """Filled circles with each model's number inside; returns the next zorder.

    A point and its numeral share a zorder step, so an overlapping circle
    covers the numeral beneath it. With ``face_alpha`` only the face is
    translucent: edges and numerals stay opaque, and the numeral takes the
    colour contrasting more with the face over white. Without it the whole
    point takes ``POINT_ALPHA`` (the annual cloud).
    """
    rgb = to_rgb(color)
    edge = tuple(0.6 * c for c in rgb)
    if face_alpha is None:
        blend = [POINT_ALPHA * c + 1 - POINT_ALPHA for c in rgb]
        text = "white" if _luminance(blend) < 0.3 else INK
        style = {"facecolor": color, "edgecolor": edge, "alpha": POINT_ALPHA}
    else:
        text = _numeral_color([face_alpha * c + 1 - face_alpha for c in rgb])
        style = {"facecolor": (*rgb, face_alpha), "edgecolor": edge}
    for row in points.itertuples(index=False):
        ax.scatter(
            row.value_precip,
            row.value_temp,
            s=NUMBER_AREA,
            linewidth=0.55,
            zorder=z,
            **style,
        )
        ax.text(
            row.value_precip,
            row.value_temp,
            str(numbers[row.model][0]),
            ha="center",
            va="center_baseline",
            fontsize=NUMBER_SIZE,
            color=text,
            zorder=z + 0.0005,
        )
        z += 0.001
    return z


def _cloud_limits(paired, boxes=()):
    """Shared limits: data, zero and any variability box, padded 12%."""
    p = np.r_[paired.value_precip.to_numpy(float), 0]
    t = np.r_[paired.value_temp.to_numpy(float), 0]
    for half_p, half_t in boxes:
        p, t = np.r_[p, -half_p, half_p], np.r_[t, -half_t, half_t]
    pad_x = max(np.ptp(p) * 0.12, 1.0)
    pad_y = max(np.ptp(t) * 0.12, 0.2)
    return (p.min() - pad_x, p.max() + pad_x), (t.min() - pad_y, t.max() + pad_y)


def _cloud_axes(ax, xlim, ylim, box=None, xlabel=True, ylabel=True):
    """Square cloud panel with zero lines over the variability box."""
    if box is not None:
        half_p, half_t = box
        ax.add_patch(
            Rectangle(
                (-half_p, -half_t),
                2 * half_p,
                2 * half_t,
                facecolor=NOISE_FILL,
                lw=0,
                zorder=0.5,
            )
        )
    # A square panel narrower than its slot sits at the slot's top, where the
    # key column starts, so the key's room does not depend on the panel width.
    ax.set(xlim=xlim, ylim=ylim, box_aspect=1, anchor="N")
    if xlabel:
        ax.set_xlabel("Mean precipitation change (%)")
    if ylabel:
        ax.set_ylabel("Mean temperature change (°C)")
    ax.axhline(0, color=MUTED, lw=LW_REF, zorder=1)
    ax.axvline(0, color=MUTED, lw=LW_REF, zorder=1)
    ax.grid(axis="both")
    ax.tick_params(axis="both", length=3)


def _key_figure(height_mm, panels, width_mm, numbers, reserved=1):
    """Cloud panels (a mosaic of names) beside a full-height model-key column.

    The key column widens by one key width per further column of models, so
    long ensembles are listed in full rather than cut at the canvas edge,
    until a plotting area would fall below ``MIN_PANEL_MM``; from there the
    canvas grows taller instead. ``reserved`` key lines above the models (the key title and any legend)
    reduce the rows each column holds in this first estimate; :func:`_place_key`
    measures the drawn room and grows the canvas if the key still overflows.
    Returns the figure, its axes and the key's column count.
    """
    ncols = len(panels[0])
    rows = int((height_mm - KEY_MARGIN_MM) / (KEY_STEP / 72 * 25.4)) - reserved
    columns = -(-len(numbers) // max(1, rows))
    # The key never narrows a plotting area below MIN_PANEL_MM: it keeps fewer
    # columns, and _place_key grows the canvas to hold their longer lists.
    column = MIN_PANEL_MM + PANEL_LABELS_MM
    columns = min(columns, max(1, int((width_mm - ncols * column) // KEY_WIDTH_MM)))
    key = KEY_WIDTH_MM * columns
    fig, axes = plt.subplot_mosaic(
        [[*row, "key"] for row in panels],
        figsize=(width_mm * MM, height_mm * MM),
        gridspec_kw={"width_ratios": [1] * ncols + [key / ((width_mm - key) / ncols)]},
    )
    _constrained(fig)
    axes["key"].set_axis_off()
    return fig, axes, columns


def _constrained(fig):
    """Constrained layout with the preset's padding."""
    preset = active()
    fig.set_layout_engine(
        "constrained", w_pad=preset.padding["x"] * MM, h_pad=preset.padding["y"] * MM
    )


def _freeze_layout(fig):
    """Settle the constrained layout on the drawn panels, then fix it.

    Anything placed from measured positions (the model key, the period legend,
    the arrows) follows this, so the layout it measured is the one saved: with
    the engine left on, the key column's own text would re-run the layout at
    save time and move the panels away from those measurements.
    """
    fig.canvas.draw()
    fig.set_layout_engine("none")


def _place_key(fig, key, first, numbers, columns, handles=(), title=""):
    """Freeze the layout, then place the key column level with panel ``first``.

    A titled legend of ``handles`` (if any) sits at the top and the numbered
    model key below it. The room is measured on the frozen layout; where the
    model rows would run past the key's bottom, the canvas grows by the
    shortfall and the layout settles again, so every model is listed.
    """
    rows = -(-len(numbers) // columns)
    legend = None
    if handles:
        # Added before the layout settles, so the key column widens for it.
        legend = key.legend(
            handles=handles,
            loc="upper left",
            bbox_to_anchor=(0, 1),
            frameon=False,
            title=title,
            alignment="left",
            borderaxespad=0,
            title_fontproperties={"weight": "bold", "size": FS_NOTE},
            handler_map={FancyArrowPatch: HandlerPatch(patch_func=_arrow_handle)},
        )
        legend.get_title().set_color(INK)
    for _ in range(KEY_FIT_ATTEMPTS):
        _freeze_layout(fig)
        top = _key_top(fig, first, key)
        height = key.get_position().height * fig.get_size_inches()[1] * 72
        if legend is not None:
            legend.set_bbox_to_anchor((0, top), transform=key.transAxes)
            fig.canvas.draw()
            box = legend.get_window_extent().transformed(key.transAxes.inverted())
            top = box.y0 - 0.5 * KEY_STEP / height
        # The title line and the model rows, in points below ``top``.
        short = (rows + 1) * KEY_STEP - top * height
        if short <= 0:
            break
        width, tall = fig.get_size_inches()
        fig.set_size_inches(width, tall + (short + 1) / 72)
        _constrained(fig)
    _model_key(key, numbers, columns, top)


def _key_top(fig, ax, key):
    """``key``-axes fraction level with the top of panel ``ax``."""
    fig.canvas.draw()
    box = key.get_position()
    return (ax.get_position().y1 - box.y0) / box.height


def _model_key(ax, numbers, columns, top=1.0):
    """Numbered model key from ``top`` (axes fraction) down, every model listed.

    ``columns`` is the count :func:`_key_figure` made room for.
    """
    ax.text(
        0,
        top,
        "Models",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=FS_NOTE,
        color=INK,
        fontweight="bold",
    )
    height = ax.get_position().height * ax.figure.get_size_inches()[1] * 72
    step = KEY_STEP / height
    rows = -(-len(numbers) // columns)
    for i, (number, label) in enumerate(numbers.values()):
        x = (i // rows) / columns
        y = top - (i % rows + 1.1) * step
        for dx, text, ha in ((0.12, str(number), "right"), (0.17, label, "left")):
            ax.text(
                x + dx / columns,
                y,
                text,
                transform=ax.transAxes,
                ha=ha,
                va="top",
                fontsize=FS_NOTE,
                color=INK,
            )


def _point(label, size, face, edge=MUTED):
    return Line2D(
        [],
        [],
        linestyle="",
        marker="o",
        markersize=size,
        markerfacecolor=face,
        markeredgecolor=edge,
        label=label,
    )


def _scenario_handles(scenarios, face_alpha=None):
    """Scenario swatches drawn as the cloud draws its points (see `_numbered`)."""
    handles = []
    for s in scenarios:
        rgb = to_rgb(_color(s))
        handle = _point(
            _label(s),
            np.sqrt(NUMBER_AREA) * 0.75,
            rgb if face_alpha is None else (*rgb, face_alpha),
            tuple(0.6 * c for c in rgb),
        )
        if face_alpha is None:
            handle.set_alpha(POINT_ALPHA)
        handles.append(handle)
    return handles


def _marker_radius(area, edge_width=0.0):
    """Outer radius (pt) of a scatter marker of ``area`` pt² and its edge."""
    return np.sqrt(area) / 2 + edge_width / 2


def _arrow_handle(legend, orig_handle, xdescent, ydescent, width, height, fontsize):
    """Legend handler drawing the combined cloud's arrow across the handle box."""
    y = height / 2 - ydescent
    return FancyArrowPatch(
        (-xdescent, y),
        (width - xdescent, y),
        arrowstyle=ARROW_STYLE,
        mutation_scale=ARROW_SCALE,
        lw=ARROW_WIDTH,
        color=MUTED,
    )


def _draw_arrows(ax, segments, color):
    """Join each model's windows, stopping at the marker edges.

    ``segments`` holds ``(start, end, start radius, end radius, head)`` in
    data coordinates and points. Run after the layout is final: a segment
    whose markers overlap is left out (it has no readable direction), and the
    head is dropped where the gap is shorter than the head.
    """
    to_points = 72 / ax.figure.dpi
    head_length = 0.32 * ARROW_SCALE
    for start, end, r_start, r_end, head in segments:
        a, b = ax.transData.transform([start, end])
        gap = np.hypot(*(b - a)) * to_points - r_start - r_end
        if gap <= 0:
            continue
        ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle=ARROW_STYLE if head and gap > head_length else "-",
                mutation_scale=ARROW_SCALE,
                shrinkA=r_start,
                shrinkB=r_end,
                lw=ARROW_WIDTH,
                color=color,
                alpha=FACE_ALPHA,
                zorder=2,
            )
        )


def change_cloud(models, summary=None, *, scenarios=None, numbers=None):
    """Paired annual model mean changes of one window, numbered by model.

    Scenario colours share a circular marker holding the model's number; the
    model key sits beside the square plotting area. A grey box marks the 90%
    range of mean change that interannual variability alone gives.
    """
    numbers = numbers or model_numbers(models)
    paired = _paired(models)
    scen = _scenarios(paired, scenarios)
    box = _noise_box(summary, "annual", scen)
    fig, axes, columns = _key_figure(110, [["cloud"]], W_MID, numbers)
    ax = axes["cloud"]
    z = 3.0
    for s in scen:
        z = _numbered(ax, paired.loc[paired.scenario == s], numbers, _color(s), z)
    _cloud_axes(ax, *_cloud_limits(paired, [box] if box else []), box=box)
    _place_key(fig, axes["key"], ax, numbers, columns)
    inside_legend(fig, ax, _scenario_handles(scen))
    return fig


def _cloud_windows(models, paired):
    """The paired windows in time order, and a function giving each one's span."""
    spans = (
        models.loc[models.window_id.isin(set(paired.window_id))]
        .drop_duplicates("window_id")
        .set_index("window_id")
    )
    dated = {"future_start", "future_end"}.issubset(spans.columns)
    windows = sorted(
        set(paired.window_id),
        key=lambda w: (spans.future_start[w], w) if dated else (0, w),
    )

    def span(window):
        return (
            f"{spans.future_start[window]}–{spans.future_end[window]}"
            if dated
            else str(window)
        )

    return windows, span


def numbered_before_latest(models):
    """Whether the combined cloud numbers a model at a window before the latest.

    That happens where a model has paired changes under a scenario but none
    in the latest window; the caption then says how it is drawn.
    """
    paired = _paired(models)
    if paired.empty:
        return False
    windows, _ = _cloud_windows(models, paired)
    has_latest = paired.groupby(["scenario", "model"]).window_id.agg(
        lambda s: windows[-1] in set(s)
    )
    return bool((~has_latest).any())


def _numbered_early(ax, points, numbers, color, opening, z):
    """Number models at their latest window when it is not the last one.

    The marker keeps that window's style at the numbered size: the opening
    window an open circle with an ink numeral, a window between a filled,
    edgeless dot.
    """
    rgb = to_rgb(color)
    for row in points.itertuples(index=False):
        hollow = row.window_id == opening
        ax.scatter(
            row.value_precip,
            row.value_temp,
            s=NUMBER_AREA,
            facecolor=(1, 1, 1, FACE_ALPHA) if hollow else (*rgb, FACE_ALPHA),
            edgecolor=color if hollow else "none",
            linewidth=0.8 if hollow else 0,
            zorder=z,
        )
        ax.text(
            row.value_precip,
            row.value_temp,
            str(numbers[row.model][0]),
            ha="center",
            va="center_baseline",
            fontsize=NUMBER_SIZE,
            color=INK
            if hollow
            else _numeral_color([FACE_ALPHA * c + 1 - FACE_ALPHA for c in rgb]),
            zorder=z + 0.0005,
        )
        z += 0.001


def combined_change_cloud(models, *, scenarios=None, numbers=None):
    """One panel per scenario, an arrow taking each model across windows.

    The earliest window is an open circle and the latest a filled, numbered
    one; windows between are small dots. Lines stop at the marker edges and a
    small head on the last step points into the latest window. A model
    without the latest window is numbered at its latest one, in that window's
    style. Faces and arrows are slightly translucent. Panels share limits and
    wrap in two columns.
    """
    numbers = numbers or model_numbers(models)
    paired = _paired(models)
    windows, span = _cloud_windows(models, paired)
    scen = _scenarios(paired, scenarios)
    ncols = min(2, max(1, len(scen)))
    nrows = max(1, -(-len(scen) // ncols))
    names = [[f"p{r * ncols + c}" for c in range(ncols)] for r in range(nrows)]
    # The period key (title, up to three periods and the arrow) sits above
    # the models.
    reserved = 4 + min(len(windows), 3)
    fig, axes, columns = _key_figure(10 + 70 * nrows, names, W_FULL, numbers, reserved)
    limits = _cloud_limits(paired)
    radius = {
        w: _marker_radius(OPEN_AREA, 0.8)
        if w == windows[0]
        else _marker_radius(NUMBER_AREA, 0.55)
        if w == windows[-1]
        else _marker_radius(DOT_AREA)
        for w in windows
    }
    arrows = []
    for i, name in enumerate(n for row in names for n in row):
        ax = axes[name]
        if i >= len(scen):
            ax.set_visible(False)
            continue
        color = _color(scen[i])
        rgb = to_rgb(color)
        sub = paired.loc[paired.scenario == scen[i]]
        # A model without the latest window is numbered at its latest one.
        last = sub.groupby("model").window_id.transform(
            lambda s: max(s, key=windows.index)
        )
        early = (sub.window_id == last) & (sub.window_id != windows[-1])
        segments = []
        for _, group in sub.groupby("model"):
            group = group.set_index("window_id").reindex(windows).dropna()
            ends = list(zip(group.value_precip, group.value_temp, strict=True))
            final = group.index[-1]
            end = (
                radius[final]
                if final == windows[-1]
                else _marker_radius(NUMBER_AREA, 0.8 if final == windows[0] else 0)
            )
            # The head marks the last step only, and only into the latest window.
            for k in range(len(ends) - 1):
                segments.append(
                    (
                        ends[k],
                        ends[k + 1],
                        radius[group.index[k]],
                        end if k == len(ends) - 2 else radius[group.index[k + 1]],
                        k == len(ends) - 2 and final == windows[-1],
                    )
                )
        arrows.append((ax, segments, color))
        first = sub.loc[(sub.window_id == windows[0]) & ~early]
        ax.scatter(
            first.value_precip,
            first.value_temp,
            facecolor=(1, 1, 1, FACE_ALPHA),
            s=OPEN_AREA,
            edgecolor=color,
            linewidth=0.8,
            zorder=2.5,
        )
        middle = sub.loc[sub.window_id.isin(windows[1:-1]) & ~early]
        ax.scatter(
            middle.value_precip,
            middle.value_temp,
            facecolor=(*rgb, FACE_ALPHA),
            s=DOT_AREA,
            lw=0,
            zorder=2.5,
        )
        z = _numbered(
            ax,
            sub.loc[sub.window_id == windows[-1]],
            numbers,
            color,
            face_alpha=FACE_ALPHA,
        )
        _numbered_early(ax, sub.loc[early], numbers, color, windows[0], z)
        _cloud_axes(ax, *limits, xlabel=i + ncols >= len(scen), ylabel=i % ncols == 0)
        ax.set_title(f"{chr(97 + i)}) {_label(scen[i])}", loc="left")
    handles = [
        _point(span(windows[0]), 4, (1, 1, 1, FACE_ALPHA)),
        *(
            [
                _point(
                    ", ".join(span(w) for w in windows[1:-1]),
                    2.5,
                    (*to_rgb(MUTED), FACE_ALPHA),
                )
            ]
            if len(windows) > 2
            else []
        ),
        _point(
            f"{span(windows[-1])} (model no.)",
            np.sqrt(NUMBER_AREA) * 0.75,
            (*to_rgb(MUTED), FACE_ALPHA),
        ),
        # The legend copies colour and width from this handle onto the arrow.
        FancyArrowPatch(
            (0, 0),
            (1, 0),
            color=MUTED,
            lw=ARROW_WIDTH,
            label="Towards the latest period",
        ),
    ]
    _place_key(fig, axes["key"], axes[names[0][0]], numbers, columns, handles, "Period")
    # Gaps are measured on the frozen layout, which is the one saved.
    for ax, segments, color in arrows:
        _draw_arrows(ax, segments, color)
    return fig


def seasonal_change_cloud(models, summary=None, *, scenarios=None, numbers=None):
    """DJF/MAM/JJA/SON clouds of one window with shared limits.

    Each season panel draws its own variability box; marker faces are
    slightly translucent. The scenario legend and the model key share the
    right-hand column.
    """
    numbers = numbers or model_numbers(models)
    paired = {season: _paired(models, season) for season in SEASONS}
    scen = _scenarios(pd.concat(paired.values()), scenarios)
    boxes = {
        season: _noise_box(summary, season, _scenarios(data, scenarios))
        for season, data in paired.items()
    }
    names = [["DJF", "MAM"], ["JJA", "SON"]]
    fig, axes, columns = _key_figure(140, names, W_FULL, numbers, 3 + len(scen))
    limits = _cloud_limits(pd.concat(paired.values()), [b for b in boxes.values() if b])
    for i, season in enumerate(SEASONS):
        ax, data = axes[season], paired[season]
        z = 3.0
        for s in scen:
            z = _numbered(
                ax,
                data.loc[data.scenario == s],
                numbers,
                _color(s),
                z,
                face_alpha=FACE_ALPHA,
            )
        _cloud_axes(ax, *limits, box=boxes[season], xlabel=i >= 2, ylabel=i % 2 == 0)
        ax.set_title(f"{chr(97 + i)}) {season}", loc="left")
        if data.empty:
            ax.text(
                0.5,
                0.5,
                "No paired model changes",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=FS_NOTE,
                color=MUTED,
            )
    _place_key(
        fig,
        axes["key"],
        axes["DJF"],
        numbers,
        columns,
        _scenario_handles(scen, FACE_ALPHA),
        "Scenario",
    )
    return fig


def _standard_width(needed_mm):
    """Smallest standard figure width that fits `needed_mm` (full width at most)."""
    return next((w for w in (W_COL1, W_MID, W_FULL) if w >= needed_mm), W_FULL)


#: Robustness-class fills: robust cells saturated with a light sign, agreed-sign
#: cells in the agreement palette's paler 80–90% tint with a dark sign, cells
#: without robust change neutral grey, conflicting cells white and hatched.
ROBUST_FILLS = {"+": "#3d6fa5", "−": "#a8403f"}
AGREED_FILLS = {"+": "#8fb0d3", "−": "#d98f8f"}
NO_ROBUST_FILL = "#e3e7ea"
CONFLICT_HATCH = "#7a868e"
SIGN_DARK = "#173442"


def _conflict_cell(xy, width, height, **kw):
    """White, dark cross-hatched: models exceed variability but disagree in sign."""
    patch = Rectangle(
        xy,
        width,
        height,
        facecolor="white",
        edgecolor=CONFLICT_HATCH,
        hatch="xxx",
        lw=0,
        **kw,
    )
    patch.set_hatch_linewidth(0.6)
    return patch


def _robustness_handles(excluded=(), columns=2):
    """Legend swatches in class order, read row-wise in ``columns`` columns.

    Labels use the IPCC AR6 WGI Atlas wording; the CSV keeps its tokens.
    Each reason in ``excluded`` adds a hatched "Excluded (reason)" entry.
    """
    conflict = _conflict_cell((0, 0), 1, 1)
    # A thin hatch-coloured edge closes the swatch, so the hatch does not
    # read as clipped where it meets the handle box.
    conflict.set(lw=0.4)
    entries = [
        (
            (Patch(facecolor=ROBUST_FILLS["+"]), Patch(facecolor=ROBUST_FILLS["−"])),
            "Robust signal (+ / −)",
        ),
        (
            (Patch(facecolor=AGREED_FILLS["+"]), Patch(facecolor=AGREED_FILLS["−"])),
            "No robust signal, models agree on sign (+ / −)",
        ),
        (conflict, "Conflicting signals"),
        (Patch(facecolor=NO_ROBUST_FILL), "No change or no robust signal"),
    ]
    entries.extend(
        (_dry_cell((0, 0), 1, 1), f"Excluded ({reason})") for reason in excluded
    )
    # Matplotlib fills legend columns first; reorder so rows read in order.
    order = (
        [*range(0, len(entries), 2), *range(1, len(entries), 2)]
        if columns == 2
        else range(len(entries))
    )
    return [entries[i][0] for i in order], [entries[i][1] for i in order]


def agreement_matrix(agreement, scenarios=None):
    """Prepared robustness classes of mean change, one cell per period/scenario.

    The class (``robustness``) combines the share of models exceeding their
    own variability with the share sharing the median sign. Dry-excluded
    precipitation cells and cells without a class are hatched, with no sign.
    """
    data = agreement.loc[agreement.statistic == "mean"]
    scen = _scenarios(data, scenarios)
    quantities = (
        ("temp", "change", "Temperature"),
        ("precip", "change_pct", "Precipitation"),
    )
    periods = [p for p in STRIP_PERIODS if p in set(data.period)]
    # Cells carry only the median sign, under two-line scenario labels
    # ("SSP1" / "2.6"), annual then seasons. The canvas snaps to a standard
    # width and cells stretch to fill it, so text keeps the same proportion to
    # the figure whatever the number of scenarios. Text is one point below the
    # preset so it stays in proportion to the cells.
    small = FS_NOTE - 1
    width = _standard_width(24 + 2 * 7 * len(scen))
    cell = (width - 24) / (2 * len(scen))
    fig, axes = new_fig(
        24 + float(np.clip(0.45 * cell, 3.6, 6.0)) * len(periods),
        ncols=2,
        width_mm=width,
    )
    ys = [
        i + (0.45 if i and periods[0] == "annual" else 0) for i in range(len(periods))
    ]
    excluded = set()
    for b, (ax, (variable, quantity, title)) in enumerate(
        zip(axes.flat, quantities, strict=True)
    ):
        support = (
            data.loc[(data.variable == variable) & (data.quantity == quantity)]
            .groupby("scenario")
            .n.max()
        )
        for period, y in zip(periods, ys, strict=True):
            for j, s in enumerate(scen):
                rows = data.loc[
                    (data.variable == variable)
                    & (data.quantity == quantity)
                    & (data.period == period)
                    & (data.scenario == s)
                ]
                if rows.empty:
                    continue
                row = rows.iloc[0]
                category = row.get("robustness")
                category = category if isinstance(category, str) else ""
                # At most half the scenario's largest support: the dry rule left
                # too few precipitation models for agreement to mean much. It
                # takes precedence over the class.
                sparse = variable == "precip" and row.n <= 0.5 * support[s]
                ax.add_patch(
                    Rectangle((j, y), 1, 1, facecolor="white", edgecolor="white", lw=1)
                )
                reason = "too few models" if sparse else _unclassified(row)
                if reason:
                    # Excluded: hatched with no sign, so no direction is read
                    # into it, and not flat gray, which reads like no change.
                    excluded.add(reason)
                    ax.add_patch(_dry_cell((j + 0.04, y + 0.06), 0.92, 0.88))
                    continue
                if category == "conflicting":
                    ax.add_patch(_conflict_cell((j + 0.04, y + 0.06), 0.92, 0.88))
                    continue
                sign = row.median_sign if row.median_sign in ("+", "−") else ""
                fills = {"robust": ROBUST_FILLS, "agreed_sign": AGREED_FILLS}
                fill = fills.get(category, {}).get(sign, NO_ROBUST_FILL)
                ax.add_patch(
                    Rectangle((j, y), 1, 1, facecolor=fill, edgecolor="white", lw=1)
                )
                if fill != NO_ROBUST_FILL:
                    ax.text(
                        j + 0.5,
                        y + 0.5,
                        sign,
                        ha="center",
                        va="center",
                        fontsize=small,
                        color="white" if category == "robust" else SIGN_DARK,
                    )
        ax.set(xlim=(0, len(scen)), ylim=(ys[-1] + 1, 0))
        ax.set_xticks(
            np.arange(len(scen)) + 0.5,
            [_label(s).replace("-", "\n", 1) for s in scen],
            linespacing=1.0,
        )
        ax.xaxis.tick_top()
        ax.tick_params(axis="x", bottom=False, labelbottom=False)
        ax.set_yticks(
            np.array(ys) + 0.5,
            ["Annual" if p == "annual" else p for p in periods] if b == 0 else [],
        )
        ax.tick_params(axis="both", labelsize=small, pad=1.5)
        ax.tick_params(axis="x", length=2, width=0.6)
        ax.tick_params(axis="y", length=2 if b == 0 else 0, width=0.6)
        ax.set_title(f"{chr(97 + b)}) {title}", loc="left", fontsize=FS_TICK)
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
    reasons = [
        reason
        for reason in ("too few models", *UNCLASSIFIED_REASONS.values())
        if reason in excluded
    ]
    # Two columns, or one where two would run past a narrow canvas.
    for ncols in (2, 1):
        handles, labels = _robustness_handles(reasons, ncols)
        legend = fig.legend(
            handles,
            labels,
            handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)},
            loc="upper left",
            bbox_to_anchor=(0.01, 0.995),
            ncols=ncols,
            frameon=False,
            alignment="left",
            handlelength=3.0,
            handleheight=1.6,
            fontsize=small,
            title_fontsize=small,
            title="Robustness of the multi-model change",
        )
        legend.get_title().set_color(INK)
        # Reserve exactly the legend's height: the "outside" legend slot leaves
        # a wide band above titles that sit over top-side tick labels.
        legend.set_in_layout(False)
        fig.canvas.draw()
        if ncols == 1 or legend.get_window_extent().x1 <= fig.bbox.x1:
            break
        legend.remove()
    top = legend.get_window_extent().y0 / fig.bbox.height - 0.01
    fig.get_layout_engine().set(rect=(0, 0, 1, top))
    return fig


def availability_matrix(coverage, scenarios=None):
    """Resolved scenario member counts and unique loaded historical references."""
    identities = coverage[
        ["model", "source_id", "institution", "family", "family_source", "country"]
    ].drop_duplicates("model")
    identities = identities.sort_values("source_id", key=lambda s: s.str.lower())
    scen = _scenarios(coverage, scenarios)
    runs = ["historical", *scen]

    def counts_of(model):
        available = coverage.loc[(coverage.model == model) & coverage.available]
        return [
            available.reference_series_key.replace("", np.nan).nunique(),
            *(available.loc[available.scenario == s, "member"].nunique() for s in scen),
        ]

    counts_by_model = {model: counts_of(model) for model in identities.model}
    # Models with nothing loaded are left out instead of filling
    # rows with zeros; the caption gives their number and coverage.csv
    # names them.
    empty = identities.loc[[not any(counts_by_model[m]) for m in identities.model]]
    identities = identities.loc[~identities.model.isin(empty.model)]
    # One line per model (x in mm): model, family, institution, then one
    # column per run whose filled tile marks loaded members. The canvas snaps
    # to a standard width; text columns and run columns stretch to fill it, so
    # text keeps the same proportion to the figure for any ensemble size.
    total = _standard_width(68 + 9 * len(runs) + 4) - 4
    step = float(np.clip(0.3 * total / len(runs), 9, 14))
    scale = (total - step * len(runs)) / 68
    xs = [0, 25 * scale, 38 * scale, *[68 * scale + step * j for j in range(len(runs))]]
    n = len(identities)
    fig, axes = new_fig(12 + 4.2 * n, width_mm=total + 4)
    ax = axes[0, 0]
    ax.set_axis_off()
    ax.set(xlim=(0, total), ylim=(n + 0.5, -1.0))
    titles = [
        "Model",
        "Family",
        "Institution, country",
        "Hist.",
        *[_label(s) for s in scen],
    ]
    for j, (x, title) in enumerate(zip(xs, titles, strict=True)):
        ax.text(
            x + (step / 2 if j >= 3 else 0),
            -0.25,
            title.replace("-", "\n", 1) if j >= 3 else title,
            ha="center" if j >= 3 else "left",
            va="center",
            fontsize=FS_NOTE,
            fontweight="bold",
            color=INK,
            linespacing=1.0,
        )
    ax.axhline(0.5, color=INK, lw=0.8)
    for i, row in enumerate(identities.itertuples(index=False), start=1):
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, color="#f1f5f6", lw=0, zorder=0)
        family = (
            row.family
            if row.family_source == "listed"
            else (f"{row.family}*" if row.family_source == "provisional" else "–")
        )
        where = (
            f"{row.institution}, {row.country}"
            if pd.notna(row.country) and row.country
            else row.institution
        )
        for x, text in zip(xs[:3], (row.source_id, family, where), strict=True):
            ax.text(x, i, text, ha="left", va="center", fontsize=FS_NOTE, color=INK)
        for j, count in enumerate(counts_by_model[row.model]):
            if not count:
                continue
            ax.add_patch(
                Rectangle(
                    (xs[j + 3] + 1.5, i - 0.32),
                    step - 3,
                    0.64,
                    facecolor="#c6d6e8",
                    lw=0,
                )
            )
            if count > 1:
                ax.text(
                    xs[j + 3] + step / 2,
                    i,
                    str(count),
                    ha="center",
                    va="center",
                    fontsize=FS_NOTE,
                    color=INK,
                )
    ax.axhline(n + 0.5, color=INK, lw=0.8)
    return fig


def warming_level_figure(rows, scenarios=None, *, reference):
    from blueearth_cst.projections.atlas_diagnostics import LEVELS

    order = _scenarios(rows, scenarios)
    used = (
        rows.loc[rows.status.eq("used")]
        .groupby(["level", "scenario", "model"], as_index=False)[["temp", "precip"]]
        .mean()
    )
    fig, axes = new_fig(92, ncols=2, width_mm=W_FULL)
    for ax, var, units in zip(axes.flat, ("temp", "precip"), ("°C", "%"), strict=True):
        ax.set_title("a) Temp." if var == "temp" else "b) Precip.", loc="left")
        ax.axhline(0, color=MUTED, lw=0.5)
        for i, scenario in enumerate(order):
            for j, level in enumerate(LEVELS):
                values = used.loc[
                    used.scenario.eq(scenario) & used.level.eq(level), var
                ]
                if len(values):
                    x = j + (i - (len(order) - 1) / 2) * 0.65 / len(order)
                    ax.vlines(x, values.min(), values.max(), color=_color(scenario))
                    ax.plot(
                        x, values.median(), "o", color=_color(scenario), markersize=4
                    )
        ax.set_xticks(range(len(LEVELS)), [f"{level:g}" for level in LEVELS])
        ax.set(
            xlabel="Global warming above 1850–1900 (°C)",
            ylabel=f"Relative to {reference[0]}–{reference[1]} ({units})",
        )
    _legend(fig, order)
    return fig


def historical_cycle_figure(rows):
    fig, axes = new_fig(87, ncols=2, width_mm=W_FULL)
    observed = rows.loc[rows.source.eq("E-OBS")].set_index("month").sort_index()
    models = rows.loc[rows.source.eq("CMIP6")]
    for ax, var, label in zip(
        axes.flat,
        ("temp", "precip"),
        ("°C", "mm d⁻¹"),
        strict=True,
    ):
        values = models.groupby("month")[var].agg(["min", "median", "max"])
        ax.fill_between(
            values.index,
            values["min"],
            values["max"],
            color="#ccdfe8",
            label="Model range",
        )
        ax.plot(values.index, values["median"], color="#386888", label="Model median")
        ax.plot(
            observed.index,
            observed[var],
            color=INK,
            marker="o",
            markersize=3,
            label="E-OBS",
        )
        ax.set_title("a) Temp." if var == "temp" else "b) Precip.", loc="left")
        ax.set_xticks(range(1, 13), MONTHS)
        ax.set_ylabel(label)
    fig.legend(
        *axes.flat[0].get_legend_handles_labels(), loc="outside upper center", ncols=3
    )
    return fig


def spread_partition_figure(data):
    """Draw the balanced ensemble variance shares for each horizon."""
    variables = ("temp", "precip")
    labels = ("a) Temp.", "b) Precip.")
    groups = sorted(data.window_id.unique())
    fig, axes = new_fig(max(80, 35 + 9 * len(groups)), ncols=2, width_mm=W_FULL)
    for ax, variable, label in zip(axes.flat, variables, labels, strict=True):
        panel = data.loc[data.variable.eq(variable)]
        names = ("Model", "Scenario", "Interaction")
        for y, window in enumerate(groups):
            cell = panel.loc[panel.window_id.eq(window)]
            if cell.empty:
                continue
            row = cell.iloc[0]
            left = 0
            for component, color in zip(
                names, ("#48769a", "#d8a34c", "#87858e"), strict=True
            ):
                share = row[f"{component.lower()}_pct"]
                ax.barh(y, share, left=left, color=color, height=0.45)
                left += share
            support = f"{int(row.n_models)} models × {int(row.n_scenarios)} scenarios"
            if np.isfinite(row.within_sd):
                units = "°C" if variable == "temp" else "%"
                support += f", SD {row.within_sd:.2g} {units}"
            ax.text(0, y - 0.27, support, fontsize=FS_NOTE, va="bottom")
        ax.set_title(label, loc="left")
        ax.set(xlabel="Share of ensemble variance (%)", xlim=(0, 100))
        ax.set_yticks(range(len(groups)), groups)
        ax.set_ylim(len(groups) - 0.4, -0.75)
        if panel.empty:
            ax.text(
                0.5, 0.5, "No eligible estimates", transform=ax.transAxes, ha="center"
            )
    fig.legend(
        handles=[
            Patch(color=c, label=n)
            for c, n in zip(("#48769a", "#d8a34c", "#87858e"), names, strict=True)
        ],
        loc="outside upper center",
        ncols=3,
    )
    return fig


def render_product(filename, tables, record, *, window_id="", scenarios=None):
    """Dispatch one available product inside the shared WF0 style context."""

    filename = figure_key(filename)

    def table(name):
        data = tables[name]
        return (
            data.loc[data.window_id == window_id]
            if window_id and "window_id" in data
            else data
        )

    with use_preset(CST_PRESET):
        if filename == "warming-levels.png":
            return warming_level_figure(
                table("warming_levels"), scenarios, reference=record["reference"]
            )
        if filename == "historical-cycle.png":
            return historical_cycle_figure(table("historical_cycle"))
        if filename == "spread-partition.png":
            return spread_partition_figure(table("spread_partition"))
        if filename == "availability.png":
            return availability_matrix(table("coverage"), scenarios)
        variable = "temp" if "temperature" in filename else "precip"
        if filename.startswith("trajectory-"):
            return ipcc_trajectory(
                table("trajectory_range"),
                variable=variable,
                scenarios=scenarios,
                members=table("member_anomalies"),
                windows=record["windows"],
                reference=record["reference"],
            )
        if filename.startswith("annual-"):
            return annual_overview(
                table("member_anomalies"),
                variable=variable,
                scenarios=scenarios,
                reference=record["reference"],
                windows=record["windows"],
            )
        if filename.startswith("seasonal-cycle-"):
            return seasonal_figure(
                table("climatology_summary"),
                table("model_changes"),
                table("change_summary"),
                variable=variable,
                scenarios=scenarios,
            )
        if filename.startswith("monthly-change-"):
            return monthly_change_figure(
                table("model_changes"),
                table("change_summary"),
                variable=variable,
                scenarios=scenarios,
            )
        if filename == "variability-member-ratios.png":
            return pooled_ratio_figure(
                table("variability_member_ratios"),
                pd.DataFrame(
                    [
                        row
                        for row in record["variability_model_summary"]
                        if row["window_id"] == window_id
                    ]
                ),
                scenarios,
            )
        if filename == "sign-agreement.png":
            return agreement_matrix(table("sign_agreement"), scenarios)
        if filename.startswith("change-factor-cloud"):
            numbers = model_numbers(tables["model_changes"])
            if filename == "change-factor-cloud-combined.png":
                return combined_change_cloud(
                    table("model_changes"), scenarios=scenarios, numbers=numbers
                )
            if filename == "change-factor-cloud-seasonal.png":
                return seasonal_change_cloud(
                    table("model_changes"),
                    table("change_summary"),
                    scenarios=scenarios,
                    numbers=numbers,
                )
            return change_cloud(
                table("model_changes"),
                table("change_summary"),
                scenarios=scenarios,
                numbers=numbers,
            )
        if filename in GRID_PRODUCTS:
            name, variable, quantity, statistic = GRID_PRODUCTS[filename]
            with_amounts = (quantity, statistic) in (
                ("change_pct", "mean"),
                ("value", "total"),
            )
            return season_grid(
                table(name),
                table(SUMMARIES[name]),
                variable=variable,
                quantity=quantity,
                statistic=statistic,
                scenarios=scenarios,
                amounts=reference_amounts(table("climatology_summary"), scenarios)
                if with_amounts
                else None,
            )
    raise ValueError(f"unknown suite product: {filename}")
