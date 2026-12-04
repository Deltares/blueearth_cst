import numpy as np
import pandas as pd

from blueearth_cst.projections import atlas_diagnostics as diag
from blueearth_cst.projections.gcm_diagnostic_figures import _cmap
from blueearth_cst.shared.plot_colors import IPCC_DIVERGING_COLORS


def test_exact_crossing_identity_window_and_audit(tmp_path):
    atlas = tmp_path / "atlas.csv"
    atlas.write_text(
        "model_run,1.5_ssp245,2_ssp245,3_ssp245,4_ssp245\nM_r1,2009,2010,NA,9999\n"
    )
    annual = pd.DataFrame(
        [
            dict(
                model="I/M",
                source_id="M",
                member=member,
                scenario="ssp245",
                year=year,
                variable=v,
                anomaly=year - 2000 if v == "temp" else 2,
            )
            for year in range(2000, 2020)
            for v in ("temp", "precip")
            for member in ("r1", "r2")
        ]
    )
    table = diag.warming_levels(annual, atlas).set_index(["member", "level"])
    row = table.loc[("r1", 1.5)]
    assert (row["first"], row["last"], row.temp, row.precip) == (2000, 2019, 9.5, 2)
    assert list(table.loc["r1"].status) == [
        "used",
        "incomplete local window",
        "level not reached",
        "scenario unavailable in Atlas",
    ]
    assert table.loc["r2"].status.eq("no matching Atlas series").all()


def test_cycle_uses_complete_paired_years_and_equal_member_means(tmp_path):
    dates = pd.date_range("2000-01-01", periods=24, freq="MS")
    obs = pd.DataFrame(
        dict(
            date=dates,
            source="eobs",
            temp_mean=3,
            total=dates.days_in_month * 2,
            usable_temp=True,
            usable_precip=True,
        )
    )
    obs.loc[0, "usable_temp"] = False
    path = tmp_path / "monthly.csv"
    obs.to_csv(path, index=False)
    a = pd.DataFrame(
        dict(
            model="A",
            member="r1",
            year=dates.year,
            month=dates.month,
            temp=10,
            precip=3,
        )
    )
    out = diag.historical_cycle(
        [a, a.assign(member="r2", temp=20), a.assign(model="B", temp=9)], [path]
    )
    assert len(out) == 36 and out.years.eq("2001").all()
    assert out.loc[out.model.eq("A"), "temp"].eq(15).all()
    assert out.loc[out.source.eq("E-OBS"), "precip"].eq(2).all()
    assert diag.historical_cycle([a], []).empty


def test_native_maps_use_both_ends_of_ar6_ramps():
    from matplotlib.colors import to_rgba

    for var, anchors in IPCC_DIVERGING_COLORS.items():
        np.testing.assert_allclose(
            _cmap(var)([0.0, 1.0]), [to_rgba(anchors[0]), to_rgba(anchors[-1])]
        )
