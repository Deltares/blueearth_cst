"""Annual viewer input contracts where a plausible plot can hide a bad join."""

import csv
from pathlib import Path

import pytest

from blueearth_cst.plotting.annual_viewer import annual_design, projections
from blueearth_cst.projections.change_factor_table import TABLE_COLUMNS_ANNUAL


def test_seasonal_design_is_refused(tmp_path: Path):
    lookup = tmp_path / "lookup.csv"
    rows = [f"01,{month},2,10,0" for month in range(1, 13)]
    header = "st_id,month,temp_change,precip_change,precip_variance_change\n"
    lookup.write_text(header + "\n".join(rows), encoding="utf-8")
    assert annual_design(lookup) == {"01": (10.0, 2.0)}
    rows[-1] = "01,12,3,10,0"
    lookup.write_text(header + "\n".join(rows), encoding="utf-8")
    with pytest.raises(ValueError, match="identical monthly settings"):
        annual_design(lookup)


def test_projection_pairing_preserves_members_and_effective_windows(tmp_path: Path):
    csv_path = tmp_path / "annual.csv"
    base = dict(
        model="A",
        member="r1",
        scenario="ssp245",
        horizon="mid",
        reference_window="1995–2014",
        horizon_window="2040–2059",
        statistic="mean",
        status="ok",
    )
    precip = dict(base, variable="precip", relative_value="11", relative_units="%")
    temp = dict(base, variable="temp", relative_value="2", relative_units="degC")
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=TABLE_COLUMNS_ANNUAL)
        writer.writeheader()
        writer.writerows(
            [
                precip,
                temp,
                dict(precip, member="r2"),
                dict(temp, member="r2", horizon_window="2041–2059"),
            ]
        )
    points, omitted = projections(csv_path)
    assert len(points) == 1
    assert (points[0]["member"], points[0]["precip"], points[0]["temp"]) == (
        "r1",
        11,
        2,
    )
    assert omitted == 2
