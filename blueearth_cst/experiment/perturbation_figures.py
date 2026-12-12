"""Compare the unperturbed and perturbed weather of one stochastic scenario set.

One group of levels per stress axis: the levels of that axis, with the other
axis held at its level nearest to no change. Each figure shows the precipitation
levels in panel a) and the temperature levels in panel b). weathergenr draws the
panels (``weathergen/plot_perturbations.R``); this module chooses the members.
It is presentation only and no part of the generator's method.
"""

import csv
import json
import tempfile
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from blueearth_cst.shared.run_log_core import log_row, plural

#: weathergenr's palette has this many distinct scenario colours.
MAX_SCENARIOS = 8

#: Figures weathergenr always returns. The return-level figure needs at least
#: ten complete years, so it is never a declared output.
FIGURES = ("seasonal_cycle", "annual_series")


@dataclass(frozen=True)
class Scenario:
    """One perturbation level: its legend label, its run per realization and
    its mean change along the axis, which places its colour."""

    label: str
    run_ids: tuple[str, ...]
    change: float = 0.0


@dataclass(frozen=True)
class FigureGroup:
    """The levels of one stress axis, drawn together in that axis's panel."""

    axis: str
    scenarios: tuple[Scenario, ...]
    omitted: tuple[str, ...] = ()


def read_rows(path: Path) -> list[dict[str, str]]:
    """Read a lookup CSV as text, keeping the zero padding of its identifiers."""
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _mean(values: Iterable[float]) -> float:
    values = tuple(values)
    return sum(values) / len(values)


def _size(values: Iterable[float]) -> float:
    return _mean(abs(value) for value in values)


def _change(values: tuple[float, ...], unit: str, digits: int) -> str:
    value = round(_mean(values), digits) + 0.0  # + 0.0 turns -0.0 into 0.0
    text = f"{value:+.{digits}f}{unit}"
    return text if max(values) - min(values) < 1e-6 else f"mean {text}"


def _labels(levels: list[tuple[float, ...]], unit: str) -> list[str]:
    for digits in (0, 1, 2):
        labels = [_change(level, unit, digits) for level in levels]
        exact = all(
            abs(_mean(level) - round(_mean(level), digits)) < 1e-4 for level in levels
        )
        if exact and len(set(labels)) == len(labels):
            break
    return labels


def _spread(count: int, limit: int) -> list[int]:
    """Positions of at most ``limit`` evenly spaced items, both ends included."""
    if count <= limit:
        return list(range(count))
    return [round(i * (count - 1) / (limit - 1)) for i in range(limit)]


def baseline_runs(scenario_rows: Iterable[Mapping[str, str]]) -> tuple[str, ...]:
    """The unperturbed run of every realization, in realization order."""
    roots = [row for row in scenario_rows if not row["st_id"]]
    return tuple(row["run_id"] for row in sorted(roots, key=lambda r: int(r["rlz"])))


def figure_groups(
    perturbation_rows: Iterable[Mapping[str, str]],
    scenario_rows: Iterable[Mapping[str, str]],
) -> tuple[FigureGroup, ...]:
    """Choose the members of each axis figure; an axis without a change has none."""
    scenario_rows = list(scenario_rows)
    months: dict[str, dict[int, tuple[float, float, float]]] = {}
    for row in perturbation_rows:
        months.setdefault(row["st_id"], {})[int(row["month"])] = (
            float(row["temp_change"]),
            float(row["precip_change"]),
            float(row["precip_variance_change"]),
        )
    temp, precip = {}, {}
    for st_id, by_month in months.items():
        if sorted(by_month) != list(range(1, 13)):
            raise ValueError(f"grid point {st_id} does not cover twelve months")
        values = [by_month[month] for month in range(1, 13)]
        temp[st_id] = tuple(value[0] for value in values)
        # Mean and variance change together along the precipitation axis.
        precip[st_id] = tuple(value[1] for value in values) + tuple(
            value[2] for value in values
        )
    runs: dict[str, dict[int, str]] = {}
    for row in scenario_rows:
        if row["st_id"]:
            runs.setdefault(row["st_id"], {})[int(row["rlz"])] = row["run_id"]
    realizations = sorted(int(row["rlz"]) for row in scenario_rows if not row["st_id"])

    groups = []
    for axis, own, other, unit in (
        ("temp", temp, precip, " °C"),
        ("precip", precip, temp, "%"),
    ):
        if not own:
            continue
        held = min(other.values(), key=_size)
        # The point without any change repeats the baseline.
        members = sorted(
            (
                st_id
                for st_id in own
                if other[st_id] == held and (any(own[st_id]) or any(held))
            ),
            key=lambda st_id: (_mean(own[st_id][:12]), st_id),
        )
        if not members:
            continue
        labels = _labels([own[st_id][:12] for st_id in members], unit)
        if any(held):
            # Neither axis level is neutral, so the legend names the held one.
            name, held_unit = ("P", "%") if axis == "temp" else ("T", " °C")
            suffix = f", {name} {_labels([held[:12]], held_unit)[0]}"
            labels = [label + suffix for label in labels]
        if len(set(labels)) != len(labels):
            labels = [f"{label} ({st_id})" for label, st_id in zip(labels, members)]
        kept = _spread(len(members), MAX_SCENARIOS)
        groups.append(
            FigureGroup(
                axis,
                tuple(
                    Scenario(
                        labels[i],
                        tuple(runs[members[i]][rlz] for rlz in realizations),
                        _mean(own[members[i]][:12]),
                    )
                    for i in kept
                ),
                tuple(labels[i] for i in range(len(members)) if i not in kept),
            )
        )
    return tuple(groups)


def declared_figures(
    groups: Iterable[FigureGroup], output_dir: Path
) -> tuple[Path, ...]:
    """Figures every draw of ``groups`` writes; return levels come on top."""
    if not tuple(groups):
        return ()
    return tuple(Path(output_dir) / f"perturbation_{figure}.png" for figure in FIGURES)


def _execute(command: list[str], log_path: Path) -> None:
    from blueearth_cst.experiment.scenario_provider import _execute as execute

    execute(command, log_path)


def draw_perturbation_figures(
    groups: Iterable[FigureGroup],
    baseline: Iterable[str],
    series: Mapping[str, Path],
    *,
    basin_cells: Path,
    output_dir: Path,
    log_path: Path,
    execute: Callable[[list[str], Path], None] = _execute,
) -> None:
    """Draw ``groups`` from retained daily series, averaged over the basin cells."""
    groups = tuple(groups)
    for group in groups:
        if group.omitted:
            log_row(
                f"{group.axis} figures show {plural(len(group.scenarios), 'level')} "
                f"of {len(group.scenarios) + len(group.omitted)}; "
                f"not drawn: {', '.join(group.omitted)}",
                module="generation",
            )
    request = {
        "basin_cells": Path(basin_cells).as_posix(),
        "output_dir": Path(output_dir).as_posix(),
        "baseline": [Path(series[run_id]).as_posix() for run_id in baseline],
        "groups": [
            {
                "axis": group.axis,
                "scenarios": [
                    {
                        "label": scenario.label,
                        "change": scenario.change,
                        "series": [
                            Path(series[run_id]).as_posix()
                            for run_id in scenario.run_ids
                        ],
                    }
                    for scenario in group.scenarios
                ],
            }
            for group in groups
        ],
    }
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "perturbation_figures.json"
        path.write_text(json.dumps(request, indent=1), encoding="utf-8")
        execute(
            [
                "Rscript",
                "--vanilla",
                "blueearth_cst/weathergen/plot_perturbations.R",
                path.as_posix(),
            ],
            Path(log_path),
        )
    missing = [
        path.name for path in declared_figures(groups, output_dir) if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError(f"perturbation figures missing: {', '.join(missing)}")
