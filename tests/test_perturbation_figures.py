"""Member choice and drawing of the WF3 perturbation figures."""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from blueearth_cst.experiment.perturbation_figures import (
    baseline_runs,
    declared_figures,
    draw_perturbation_figures,
    figure_groups,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _rows(temps, precips, realizations=2):
    """Lookup rows as WF3 writes them: temperature outermost, months innermost."""
    grid, runs = [], []
    points = [(t, p) for t in temps for p in precips]
    for index, (temp, precip) in enumerate(points, start=1):
        for month in range(12):
            grid.append(
                {
                    "st_id": f"{index:02d}",
                    "month": str(month + 1),
                    "temp_change": str(temp[month] if np.ndim(temp) else temp),
                    "precip_change": str(precip),
                    "precip_variance_change": "0.0",
                }
            )
    for rlz in range(1, realizations + 1):
        for st_id in ["", *(f"{i:02d}" for i in range(1, len(points) + 1))]:
            runs.append(
                {"run_id": f"run_{len(runs) + 1:03d}", "rlz": str(rlz), "st_id": st_id}
            )
    return grid, runs


def _drawn(groups):
    return {group.axis: [s.label for s in group.scenarios] for group in groups}


def test_each_axis_varies_alone_and_the_unchanged_point_is_left_out():
    grid, runs = _rows([0.0, 1.0, 2.0, 3.0], [-30.0, -15.0, 0.0, 15.0, 30.0])
    groups = figure_groups(grid, runs)
    assert _drawn(groups) == {
        "temp": ["+1 °C", "+2 °C", "+3 °C"],
        "precip": ["-30%", "-15%", "+15%", "+30%"],
    }
    by_id = {row["run_id"]: row for row in runs}
    # +1 °C at unchanged precipitation is grid point 8, in realization order.
    members = [by_id[run] for run in groups[0].scenarios[0].run_ids]
    assert [(m["rlz"], m["st_id"]) for m in members] == [("1", "08"), ("2", "08")]
    assert [by_id[run]["st_id"] for run in baseline_runs(runs)] == ["", ""]


def test_a_grid_without_a_neutral_level_names_the_level_it_holds():
    groups = figure_groups(*_rows([0.0, 2.0], [-30.0, -10.0, 10.0001, 30.0]))
    assert _drawn(groups)["temp"] == ["+0 °C, P -10%", "+2 °C, P -10%"]
    assert _drawn(groups)["precip"] == ["-30%", "-10%", "+10%", "+30%"]


def test_single_level_axes_draw_only_what_changes():
    assert figure_groups(*_rows([0.0], [0.0])) == ()
    assert _drawn(figure_groups(*_rows([0.0], [0.0, 20.0]))) == {"precip": ["+20%"]}


def test_monthly_patterns_are_labelled_by_their_mean():
    warm = [0.0] * 6 + [3.0] * 6
    assert _drawn(figure_groups(*_rows([0.0, warm], [0.0])))["temp"] == ["mean +1.5 °C"]


def test_more_levels_than_colours_keep_the_ends_and_report_the_rest():
    levels = [float(i) for i in range(12)]
    (group,) = figure_groups(*_rows(levels, [0.0]))
    labels = [scenario.label for scenario in group.scenarios]
    assert len(labels) == 8
    assert (labels[0], labels[-1]) == ("+1 °C", "+11 °C")
    assert len(group.omitted) == 3


def test_a_missing_figure_fails_the_step(tmp_path):
    grid, runs = _rows([0.0, 1.0], [0.0])
    with pytest.raises(FileNotFoundError, match="perturbation_seasonal_cycle"):
        draw_perturbation_figures(
            figure_groups(grid, runs),
            baseline_runs(runs),
            {row["run_id"]: tmp_path / f"{row['run_id']}.nc" for row in runs},
            basin_cells=tmp_path / "basin_cells.csv",
            output_dir=tmp_path / "plots",
            log_path=tmp_path / "plot.log",
            execute=lambda command, log: None,
        )


def _weathergenr_available() -> bool:
    if shutil.which("Rscript") is None:
        return False
    probe = "quit(status=as.integer(!requireNamespace('weathergenr', quietly=TRUE)))"
    result = subprocess.run(
        ["Rscript", "--vanilla", "-e", probe], capture_output=True, timeout=60
    )
    return result.returncode == 0


# Two years and one changed axis draw one panel; ten years and both axes draw
# both panels, return levels included.
@pytest.mark.parametrize(("years", "precips"), [(2, [0.0]), (10, [0.0, 20.0])])
@pytest.mark.skipif(
    not _weathergenr_available(), reason="Rscript with weathergenr is required"
)
def test_figures_are_drawn_and_return_levels_need_ten_years(
    tmp_path, monkeypatch, years, precips
):
    monkeypatch.chdir(REPO_ROOT)
    grid, runs = _rows([0.0, 2.0], precips)
    change = {
        row["st_id"]: (float(row["temp_change"]), float(row["precip_change"]))
        for row in grid
    }
    time = xr.date_range(
        "2040-01-01", periods=365 * years, calendar="noleap", use_cftime=True
    )
    draws = np.random.default_rng(1).gamma(0.5, 8, (2, 2, 2, time.size))
    series = {}
    for row in runs:
        warming, wetting = change.get(row["st_id"], (0.0, 0.0))
        precip = draws[int(row["rlz"]) - 1].astype("float32") * (1 + wetting / 100)
        temp = np.full_like(precip, 20.0 + warming) + precip / 50
        dims = ("longitude", "latitude", "time")
        path = tmp_path / f"{row['run_id']}.nc"
        xr.Dataset(
            {"precip": (dims, precip), "temp": (dims, temp), "spatial_ref": ((), 0)},
            coords={"longitude": [9.5, 9.75], "latitude": [0.5, 0.25], "time": time},
        ).to_netcdf(path)
        series[row["run_id"]] = path
    cells = tmp_path / "basin_cells.csv"
    cells.write_text("latitude,longitude\n0.5,9.5\n", encoding="utf-8")
    groups = figure_groups(grid, runs)
    output = tmp_path / "plots"
    draw_perturbation_figures(
        groups,
        baseline_runs(runs),
        series,
        basin_cells=cells,
        output_dir=output,
        log_path=tmp_path / "plot.log",
    )
    expected = {path.name for path in declared_figures(groups, output)}
    if years >= 10:
        expected.add("perturbation_return_levels.png")
    assert {path.name for path in output.iterdir()} == expected
