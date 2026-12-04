"""Synthetic suite render and recoverable-caption contract falsifiers."""

import json
from copy import deepcopy
from fnmatch import fnmatch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from matplotlib.colors import to_hex

from blueearth_cst.projections import projection_analysis as analysis
from blueearth_cst.projections import projection_figures as contract
from blueearth_cst.projections import projection_trajectories as trajectories
from blueearth_cst.projections.plot_proj_timeseries import figure_counts, render_suite
from blueearth_cst.projections.projection_captions import SUITE_NOTE, caption
from blueearth_cst.projections.projection_suite_figures import render_product


@pytest.fixture(scope="module")
def _suite_template():
    def series(start, scenario, offset):
        time = pd.date_range(f"{start}-01-01", periods=360, freq="MS")
        wave = np.repeat(np.sin(np.arange(30)), 12)
        return xr.Dataset(
            {
                "temp": ("time", 10 + offset + wave, {"units": "degC"}),
                "precip": ("time", 2 + offset / 10 + wave / 10, {"units": "mm/day"}),
            },
            coords={"time": time},
            attrs={"cst_calendar": "360_day"},
        ).expand_dims(
            model=["TEST/A"], scenario=[scenario], member=["r1"], clim_project=["cmip6"]
        )

    hist, future = series(1985, "historical", 0), series(2036, "ssp245", 2)
    identity = {"model": "TEST/A", "scenario": "ssp245", "member": "r1"}
    change = analysis.analysis_change_table(
        hist,
        future,
        identity=identity,
        window_id="2036-2065",
        reference_window=(1985, 2014),
        future_window=(2036, 2065),
    )
    changes = pd.concat(
        [
            change.assign(model=model, member=member)
            for model in ("TEST/A", "TEST/B")
            for member in ("r1", "r2")
        ],
        ignore_index=True,
    )
    models = analysis.model_changes(changes, statistic=None)
    ratios = analysis.member_null_bands(analysis.member_ratios(changes))
    anomalies = trajectories.member_anomalies(
        hist, future, identity=identity, reference_window=(1985, 2014)
    )
    tables = {
        "coverage": pd.DataFrame(
            [
                dict(
                    model=model,
                    source_id=model.split("/")[-1],
                    institution="TEST",
                    family="TEST",
                    family_source="listed",
                    country="",
                    reference_series_key=f"{model}/{member}",
                    scenario="ssp245",
                    member=member,
                    available=True,
                )
                for model in ("TEST/A", "TEST/B")
                for member in ("r1", "r2")
            ]
        ),
        "model_changes": models,
        "change_summary": analysis.ensemble_summary(models),
        "sign_agreement": analysis.sign_agreement(
            models, analysis.model_variability(changes)
        ),
        "climatology": analysis.climatology(changes),
        "climatology_summary": analysis.climatology_summary(
            analysis.climatology(changes)
        ),
        "variability_member_ratios": ratios,
        "variability_model_ratios": analysis.model_ratios(ratios, include_null=False),
        "variability_summary": analysis.ratio_summary(ratios),
        "member_anomalies": anomalies,
        "trajectory_range": trajectories.trajectory_range(
            trajectories.model_trajectories(anomalies)
        ),
    }
    tables["seasonal_values"] = analysis.seasonal_values(tables["climatology"], changes)
    tables["seasonal_values_summary"] = analysis.ensemble_summary(
        tables["seasonal_values"]
    )
    from blueearth_cst.projections.horizon_summaries import prepare

    tables["changes"] = changes
    tables["spread_partition"] = prepare(tables)
    tables["availability"] = analysis.product_availability(
        {
            "coverage": tables["coverage"],
            "trajectories": anomalies,
            "models": models,
            "spread_partition": tables["spread_partition"],
            "climatology": tables["climatology"],
            "member_ratios": ratios,
            "model_ratios": tables["variability_model_ratios"],
        }
    )
    record = {
        "models": [{"model": "TEST/A"}, {"model": "TEST/B"}],
        "reference": [1985, 2014],
        "windows": [
            {
                "window_id": "2036-2065",
                "used": [2036, 2065],
                "reference": [1985, 2014],
                "configured": {
                    "mid": {"reference": [1990, 2010], "future": [2046, 2054]}
                },
                "horizons": ["mid"],
                "requested": [2036, 2065],
                "shifted": False,
                "joined": False,
            }
        ],
    }
    logs = tables["variability_model_ratios"].copy()
    logs["value"] = logs.log_value
    summary = analysis.ensemble_summary(logs)
    for column in ("median", "min", "max", "q25", "q75"):
        summary[column] = np.exp(summary[column])
    record["variability_model_summary"] = summary.to_dict("records")
    return tables, record


@pytest.fixture
def suite(_suite_template):
    """Reuse analysis, but keep each test's table and record mutations isolated."""
    tables, record = _suite_template
    return {name: table.copy(deep=True) for name, table in tables.items()}, deepcopy(
        record
    )


def test_seasonal_grid_explains_unavailable_seasons(suite):
    tables, record = suite
    models = tables["model_changes"].copy()
    models.loc[models.period.isin(["DJF", "MAM", "JJA", "SON"]), "value"] = np.nan
    tables = {
        **tables,
        "model_changes": models,
        "change_summary": analysis.ensemble_summary(models),
    }
    fig = render_product(
        "cmip6_temp_seasonal_change_basin.png",
        tables,
        record,
        window_id="2036-2065",
    )
    assert len(fig.axes) == 4  # one panel per season, no annual panel
    for ax in fig.axes:
        assert [text.get_text() for text in ax.texts] == [
            "No eligible\nmodel estimates"
        ]
    plt.close(fig)


def test_seasonal_grid_drops_sparse_scenarios_beside_full_ones():
    from blueearth_cst.projections.projection_suite_figures import shown_scenarios

    rows = [
        dict(model=f"M/{i}", scenario=s, value=1.0)
        for s, n in (("ssp245", 12), ("ssp460", 4))
        for i in range(n)
    ]
    assert shown_scenarios(pd.DataFrame(rows)) == (["ssp245"], {"ssp460": 4})
    small = pd.DataFrame([r for r in rows if r["model"] in ("M/0", "M/1")])
    assert shown_scenarios(small) == (["ssp245", "ssp460"], {})


def test_each_artist_renders_with_units_and_without_cloud_labels(suite):
    tables, record = suite
    for row in tables["availability"].to_dict("records"):
        if not row["available"]:
            continue
        fig = render_product(
            row["filename"], tables, record, window_id=row["window_id"]
        )
        fig.canvas.draw()
        assert all(not ax.get_title(loc="center") for ax in fig.axes)
        if row["filename"] == "cmip6_precip_temp_sign_agreement_basin.png":
            legend = fig.legends[0].get_window_extent(fig.canvas.get_renderer())
            assert legend.x0 >= 0 and legend.x1 <= fig.bbox.width
        if row["filename"] == "cmip6_precip_temp_change_cloud_basin.png":
            assert {t.get_text() for t in fig.axes[0].texts} == {"1", "2"}
            assert fig.axes[0].get_box_aspect() == 1
        plt.close(fig)


@pytest.mark.parametrize("annotation", ["none", "caption", "title"])
def test_manifest_bijection_unavailable_and_annotation_mode(
    suite, tmp_path, annotation, capsys
):
    tables, record = suite
    # Keep one real available product to exercise selected-mode export.
    tables["availability"].loc[
        tables["availability"].filename != "cmip6_temp_seasonal_change_basin.png",
        "available",
    ] = False
    tables["availability"].loc[~tables["availability"].available, "reason"] = (
        "synthetic unavailable product"
    )
    plots = tmp_path / "plots"
    manifest, skipped = render_suite(tables, record, plots, annotation=annotation)
    assert len(manifest) == 1 and len(skipped) == 21
    console = capsys.readouterr().out
    assert "projection_plots - Rendering windows:" in console
    assert "; reference: " in console
    assert "Wrote 1 figure; 21 skipped; reasons → figure_captions.md" in console
    assert set(manifest) == {"period_2036_2065/cmip6_temp_seasonal_change_basin.png"}
    assert (plots / next(iter(manifest))).is_file()
    assert not (plots / "captioned").exists()
    assert (
        json.loads((tmp_path / "_engine/plots/figure_captions.json").read_text())
        == manifest
    )
    titles = json.loads(
        (tmp_path / "_engine/plots/figure_titles.json").read_text(encoding="utf-8")
    )["figures"]
    assert set(titles) == set(manifest)
    assert all(item["title"] for item in titles.values())
    assert "2036–2065 relative to" in next(iter(titles.values()))["title"]
    assert (plots / "figure_titles.md").is_file()
    assert not (plots / "_engine").exists()
    assert "Not produced" in (plots / "figure_captions.md").read_text()
    stale = plots / "full_period/stale.png"
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_bytes(b"stale")
    with pytest.raises(RuntimeError, match="owned PNGs differ"):
        render_suite(tables, record, plots, annotation=annotation)


def test_captions_and_distinct_folder_contract(suite):
    _, record = suite
    text = caption(
        "cmip6_precip_temp_variability_ratio_basin.png",
        record,
        "2036-2065",
        {"n_excluded": 3},
    )
    for phrase in (
        "2036–2065",
        "1985–2014",
        "precipitation (standard deviation, b;",
        "3 degenerate ratios are excluded.",
    ):
        assert phrase in text
    assert "zero future" not in text  # exclusion counts appear only when nonzero
    assert "not a confidence interval" in SUITE_NOTE
    horizons = {"far": [2071, 2100], "later": [2081, 2100]}
    assert contract.suite_folders(horizons) == [
        "full_period",
        "period_2071_2100",
        "period_2081_2100",
    ]
    assert sum(len(p["filenames"]) for p in contract.SUITE_PRODUCTS.values()) == 22


def test_rerender_retires_previously_owned_names_and_preserves_the_rest(
    suite, tmp_path
):
    tables, record = suite
    tables["availability"]["available"] = False
    plots = tmp_path / "plots"
    old_folder = plots / "period_2036_2065"
    retired = [
        plots / "full_period" / "cmip6_precip_temp_change_horizons_basin.png",
        plots / "full_period" / "cmip6_pet_water_balance_change_basin.png",
        plots / "full_period" / "cmip6_precip_temp_anomaly_running_mean_basin.png",
        plots / "full_period" / "cmip6_temp_annual_anomaly_ts_basin_avg.png",
        old_folder / "cmip6_pet_monthly_clim_basin_avg.png",
    ]
    preserved = [
        old_folder / "cmip6_tdew_monthly_clim_basin_avg.png",  # never listed
        old_folder / "unrelated.png",
        tmp_path / "outside" / "escape.png",
        tmp_path / "raw" / "source.nc",
    ]
    for path in retired + preserved:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"previous render")
    manifest_path = tmp_path / "_engine/plots/figure_captions.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    previous = [str(p.relative_to(plots)).replace("\\", "/") for p in retired]
    previous.append("../outside/escape.png")  # untrusted entry must not escape root
    manifest_path.write_text(json.dumps(dict.fromkeys(previous, {})))

    record["windows"][0].update(window_id="2071-2100", used=[2071, 2100])
    period = tables["availability"].folder.eq("period_2036_2065")
    tables["availability"].loc[period, "folder"] = "period_2071_2100"
    tables["availability"].loc[period, "window_id"] = "2071-2100"
    refreshed, _ = render_suite(tables, record, plots)
    assert refreshed == {}
    assert not any(path.exists() for path in retired)
    assert all(path.read_bytes() == b"previous render" for path in preserved)


def test_unplotted_statistics_do_not_enable_mean_figures(suite):
    tables, _ = suite
    models = tables["model_changes"].loc[tables["model_changes"].statistic != "mean"]
    result = analysis.product_availability({"models": models}, ["2036-2065"])
    mean_products = result.loc[
        result.filename.isin(
            [
                "cmip6_temp_seasonal_change_basin.png",
                "cmip6_precip_seasonal_change_basin.png",
                "cmip6_precip_temp_sign_agreement_basin.png",
                "cmip6_precip_temp_change_cloud_basin.png",
            ]
        )
    ]
    assert not mean_products.available.any()


def test_driver_csv_roundtrip_normalizes_full_period_window(
    suite, tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from blueearth_cst.projections import plot_proj_timeseries as driver

    tables, record = suite
    files = []
    for name, table in tables.items():
        path = tmp_path / f"{name}.csv"
        table.to_csv(path, index=False)
        files.append(str(path))
    record_path = tmp_path / "analysis_record.json"
    record_path.write_text(json.dumps(record), encoding="utf-8")
    plots = tmp_path / "plots"
    captured = {}
    monkeypatch.setattr(
        driver,
        "render_suite",
        lambda tables, *args, **kwargs: captured.update(tables=tables, kwargs=kwargs),
    )
    driver.run(
        SimpleNamespace(
            input=SimpleNamespace(
                tables=files,
                record=str(record_path),
                gridded_changes=str(tmp_path / "gridded_changes"),
                map_geoms=[],
            ),
            output=SimpleNamespace(
                captions_md=str(plots / "figure_captions.md"),
                captions_json=str(tmp_path / "_engine/figure_captions.json"),
                folders=[str(plots / "full_period"), str(plots / "period_2036_2065")],
            ),
            params=SimpleNamespace(annotation="title"),
        )
    )
    available = captured["tables"]["availability"]
    assert captured["kwargs"]["annotation"] == "title"
    assert captured["kwargs"]["gridded_changes"] == str(tmp_path / "gridded_changes")
    assert captured["kwargs"]["map_geoms"] == []
    assert captured["kwargs"]["captions_json"] == str(
        tmp_path / "_engine/figure_captions.json"
    )
    assert available.loc[available.folder == "full_period", "window_id"].eq("").all()
    assert available.available.dtype == bool


def test_precipitation_cycle_percentage_and_two_row_annual_content(suite):
    tables, record = suite
    cycle = render_product(
        "cmip6_precip_monthly_cycle_basin.png", tables, record, window_id="2036-2065"
    )
    change = (
        tables["change_summary"]
        .loc[
            (tables["change_summary"].variable == "precip")
            & (tables["change_summary"].statistic == "mean")
            & (tables["change_summary"].quantity == "change_pct")
        ]
        .set_index("period")
    )
    assert len(cycle.axes) == 1
    assert cycle.axes[0].get_ylabel() == "mm d⁻¹"
    monthly = render_product(
        "cmip6_precip_monthly_change_basin.png",
        tables,
        record,
        window_id="2036-2065",
    )
    medians = [
        line.get_ydata()[0]
        for line in monthly.axes[0].lines
        if len(line.get_xdata()) == 2 and np.isclose(np.ptp(line.get_xdata()), 0.6)
    ]
    np.testing.assert_allclose(medians, change.loc[list(analysis.MONTHS), "median"])
    plt.close(cycle)
    plt.close(monthly)
    annual = render_product("cmip6_precip_annual_basin.png", tables, record)
    assert len(annual.axes) == 2
    assert "mm yr" in annual.axes[0].get_ylabel()
    assert "1985–2014 (%)" in annual.axes[1].get_ylabel()
    assert all(
        any(p.get_gid() == "window:2036-2065" for p in ax.patches) for ax in annual.axes
    )
    assert all(
        any(line.get_gid() == "scenario-handover" for line in ax.lines)
        for ax in annual.axes
    )
    assert any(line.get_gid() == "historical-median" for line in annual.axes[0].lines)
    plt.close(annual)


def test_cloud_pairs_derived_models_independent_of_member_labels(suite):
    tables, record = suite
    models = tables["model_changes"].copy()
    models.loc[models.model == "TEST/A", "members"] = "r1"
    models.loc[models.model == "TEST/B", "members"] = "r9 r10"
    unpaired = models.loc[
        (models.model == "TEST/A") & (models.variable == "temp")
    ].assign(model="TEST/unpaired")
    tables["model_changes"] = pd.concat([models, unpaired], ignore_index=True)
    fig = render_product(
        "cmip6_precip_temp_change_cloud_basin.png",
        tables,
        record,
        window_id="2036-2065",
    )
    # One numbered point per paired model; the unpaired model keeps number 3.
    assert len(fig.axes[0].collections) == 2
    assert sorted(t.get_text() for t in fig.axes[0].texts) == ["1", "2"]
    assert "3" in [t.get_text() for t in fig.axes[1].texts]
    plt.close(fig)


def test_historical_only_trajectory_preserves_historical_data(suite):
    tables, record = suite
    for name in ("member_anomalies", "trajectory_range"):
        tables[name] = tables[name].loc[tables[name].year < 2014]
    fig = render_product("cmip6_temp_annual_anomaly_basin.png", tables, record)
    assert any(np.isfinite(line.get_ydata()).any() for line in fig.axes[0].lines)
    plt.close(fig)


def test_caption_counts_exclude_unplotted_variability_and_monthly_strips():
    rows = pd.DataFrame(
        [
            dict(
                model="TEST/A",
                scenario="ssp245",
                window_id="2036-2065",
                period="Jan",
                variable="temp",
                statistic="std_detrended",
                quantity="change",
                value=2.0,
                ratio=2.0,
                variability_eligible=True,
            ),
            dict(
                model="TEST/B",
                scenario="ssp245",
                window_id="2036-2065",
                period="annual",
                variable="precip",
                statistic="std_detrended",
                quantity="change",
                value=2.0,
                ratio=2.0,
                variability_eligible=True,
            ),
        ]
    )
    tables = {
        "variability_member_ratios": rows,
        "variability_model_ratios": rows,
        "model_changes": rows.assign(statistic="mean"),
    }
    assert (
        figure_counts("cmip6_temp_seasonal_change_basin.png", tables, "2036-2065")[
            "n_models"
        ]
        == 0
    )
    assert (
        figure_counts(
            "cmip6_precip_temp_variability_ratio_basin.png",
            tables,
            "2036-2065",
        )["n_models"]
        == 1
    )
    tables["variability_member_ratios"] = rows.assign(period="annual")
    assert (
        figure_counts(
            "cmip6_precip_temp_variability_ratio_basin.png",
            tables,
            "2036-2065",
        )["n_models"]
        == 2
    )


@pytest.mark.parametrize(
    "period,variable,quantity",
    [
        ("Jan", "temp", "change"),
        ("annual", "kin", "change"),
        ("annual", "temp", "change_pct"),
    ],
)
def test_agreement_requires_a_plotted_cell(period, variable, quantity):
    rows = pd.DataFrame(
        [
            dict(
                model=model,
                scenario="ssp245",
                window_id="2036-2065",
                period=period,
                variable=variable,
                quantity=quantity,
                statistic="mean",
                value=2.0,
            )
            for model in ("TEST/A", "TEST/B")
        ]
    )
    available = analysis.product_availability({"models": rows}, ["2036-2065"])
    assert not available.set_index("filename").loc[
        "cmip6_precip_temp_sign_agreement_basin.png", "available"
    ]
    assert (
        figure_counts(
            "cmip6_precip_temp_sign_agreement_basin.png",
            {"model_changes": rows},
            "2036-2065",
        )["n_models"]
        == 0
    )


def test_mostly_dry_periods_are_shaded_and_captioned():
    from blueearth_cst.projections.projection_suite_figures import dry_shading

    def summary(kept, excluded):
        return pd.DataFrame(
            [
                dict(
                    window_id="2036-2065",
                    variable="precip",
                    statistic="mean",
                    quantity="change_pct",
                    period=period,
                    scenario="ssp245",
                    n_models=kept if period == "JJA" else 10,
                    n_models_excluded=excluded if period == "JJA" else 0,
                )
                for period in ("annual", "DJF", "MAM", "JJA", "SON")
            ]
        )

    pct = "cmip6_precip_seasonal_change_basin.png"
    record = {"reference": [1985, 2014], "windows": []}
    assert dry_shading(pct, {"change_summary": summary(5, 5)}, record, "2036-2065")
    assert not dry_shading(pct, {"change_summary": summary(6, 4)}, record, "2036-2065")
    temperature = "cmip6_temp_seasonal_change_basin.png"
    assert not dry_shading(
        temperature, {"change_summary": summary(1, 9)}, record, "2036-2065"
    )
    window = {"window_id": "2036-2065", "used": [2036, 2065], "reference": [1985, 2014]}
    record["windows"] = [window]
    text = caption(pct, record, "2036-2065", {"n_models": 10, "mostly_dry": True})
    assert "Hatched panels: seasons" in text
    assert "Gray" not in caption(pct, record, "2036-2065", {"n_models": 10})


def test_variability_band_scales_reference_noise_and_takes_model_medians():
    base = dict(
        scenario="ssp245",
        window_id="2036-2065",
        reference_start=1985,
        reference_end=2014,
        future_start=2036,
        future_end=2065,
        period="annual",
        variable="precip",
        statistic="mean",
        n_reference=20,
        n_future=21,
        mean_change_eligible=True,
    )
    rows = []
    for model, sd, mean in (("A/a", 0.1, 1.0), ("B/b", 0.2, 1.0), ("C/c", 0.3, 1.0)):
        for quantity, units in (("change", "mm/day"), ("change_pct", "%")):
            rows.append(
                dict(
                    base,
                    model=model,
                    quantity=quantity,
                    units=units,
                    null_reference_sd=sd,
                    null_reference_mean=mean,
                )
            )
    band = analysis.variability_band(pd.DataFrame(rows)).set_index("quantity")
    expected = 1.6448536 * 0.2 * np.sqrt(1 / 20 + 1 / 21)  # median model, sd 0.2
    assert band.loc["change", "noise_halfwidth"] == pytest.approx(expected)
    assert band.loc["change_pct", "noise_halfwidth"] == pytest.approx(expected * 100)


def _cloud_rows(n_models, scenarios, windows):
    return pd.DataFrame(
        [
            {
                "model": f"INST/m{i:02d}",
                "source_id": f"{'ab'[i % 2]}m{i:02d}",
                "scenario": scenario,
                "window_id": f"{start}-{start + 19}",
                "future_start": start,
                "future_end": start + 19,
                "period": "annual",
                "statistic": "mean",
                "variable": variable,
                "quantity": quantity,
                "value": value * (1 + i / 10) * (k + 1) + j,
            }
            for i in range(n_models)
            for j, scenario in enumerate(scenarios)
            for k, start in enumerate(windows)
            for variable, quantity, value in (
                ("temp", "change", 1.0),
                ("precip", "change_pct", 5.0),
            )
        ]
    )


def _heads(ax):
    """Combined-cloud arrows on ``ax``: (with a head, without one)."""
    from matplotlib.patches import ArrowStyle, FancyArrowPatch

    arrows = [p for p in ax.patches if isinstance(p, FancyArrowPatch)]
    headed = [
        a for a in arrows if isinstance(a.get_arrowstyle(), ArrowStyle.CurveFilledB)
    ]
    return len(headed), len(arrows) - len(headed)


def test_combined_change_cloud_opens_the_earlier_period_and_labels_ssps():
    """Row 74: the earliest period is hollow and an arrow points to the latest."""
    from blueearth_cst.projections.projection_figures import scenario_label
    from blueearth_cst.projections.projection_suite_figures import (
        FACE_ALPHA,
        combined_change_cloud,
    )

    rows = _cloud_rows(2, ["ssp126"], [2081, 2041])
    fig = combined_change_cloud(rows)
    panel, key = fig.axes[0], fig.axes[-1]
    faces = {tuple(c.get_facecolor()[0]) for c in panel.collections}
    assert (1.0, 1.0, 1.0, FACE_ALPHA) in faces
    # Translucent faces, opaque edges.
    edged = [c for c in panel.collections if c.get_linewidths()[0] > 0]
    assert edged and all(c.get_edgecolor()[0][3] == 1 for c in edged)
    # Two windows: one headed arrow per model.
    assert _heads(panel) == (2, 0)
    assert panel.get_title(loc="left") == "a) SSP1-2.6"
    labels = [t.get_text() for t in key.get_legend().get_texts()]
    assert labels == [
        "2041–2060",
        "2081–2100 (model no.)",
        "Towards the latest period",
    ]
    assert scenario_label("ssp585") == "SSP5-8.5"
    plt.close(fig)


def test_combined_cloud_numbers_models_missing_the_latest_window(suite, cst_preset):
    """A model is numbered at its latest window, in that window's style."""
    from blueearth_cst.projections.projection_suite_figures import (
        FACE_ALPHA,
        INK,
        NUMBER_AREA,
        combined_change_cloud,
        model_numbers,
        numbered_before_latest,
    )

    rows = _cloud_rows(3, ["ssp370"], [2021, 2041, 2081])
    numbers = model_numbers(rows)
    first, second = (m for m, (n, _) in numbers.items() if n in (1, 2))
    kept = rows.loc[
        ~((rows.model == first) & rows.window_id.isin(["2041-2060", "2081-2100"]))
        & ~((rows.model == second) & (rows.window_id == "2081-2100"))
    ]
    assert numbered_before_latest(kept) and not numbered_before_latest(rows)
    fig = combined_change_cloud(kept, numbers=numbers)
    panel = next(ax for ax in fig.axes if ax.axison)
    numerals = {t.get_text(): t for t in panel.texts}
    assert set(numerals) == {"1", "2", "3"}
    # Model 1 has only the opening window: an open circle, numbered in ink.
    assert to_hex(numerals["1"].get_color()) == to_hex(INK)
    big = [c for c in panel.collections if c.get_sizes()[0] == NUMBER_AREA]
    faces = [tuple(c.get_facecolor()[0]) for c in big]
    assert (1.0, 1.0, 1.0, FACE_ALPHA) in faces
    # Model 2 ends between: a filled, edgeless dot at the numbered size.
    assert any(c.get_linewidths()[0] == 0 for c in big)
    # Model 3 keeps its two steps, the head on the last; model 2's one step
    # has none, because it does not reach the latest window.
    assert _heads(panel) == (1, 2)
    plt.close(fig)
    tables, record = suite
    name = "cmip6_precip_temp_change_cloud_periods_basin.png"
    window_free = {"numbered_earlier": True}
    assert "numbered at its latest available period" in caption(
        name, record, "", window_free
    )
    assert "latest available period" not in caption(name, record, "", {})


@pytest.fixture
def cst_preset():
    """The production plotting preset, which sets the sizes being checked."""
    from blueearth_cst.plotting.preset import use_preset
    from blueearth_cst.shared.plot_preset import CST_PRESET

    with use_preset(CST_PRESET):
        yield


def _assert_full_key(fig, numbers, panels, points):
    """Every model keyed and every point numbered; key text inside the canvas,
    without overlaps, and no plotting area narrower than ``MIN_PANEL_MM``.
    """
    from blueearth_cst.projections.projection_suite_figures import MIN_PANEL_MM

    fig.canvas.draw()
    drawn = [ax for ax in fig.axes if ax.get_visible() and ax.axison]
    assert len(drawn) == panels
    key = next(ax for ax in fig.axes if ax.get_visible() and not ax.axison)
    assert {label for _, label in numbers.values()} <= {t.get_text() for t in key.texts}
    canvas = fig.bbox
    if key.get_legend():
        assert canvas.contains(*key.get_legend().get_window_extent().p1)
    boxes = [text.get_window_extent() for text in key.texts]
    for i, box in enumerate(boxes):
        assert canvas.x0 <= box.x0 and box.x1 <= canvas.x1
        assert canvas.y0 <= box.y0 and box.y1 <= canvas.y1
        assert not any(box.overlaps(other) for other in boxes[i + 1 :])
    for ax in drawn:
        assert ax.get_window_extent().width / fig.dpi * 25.4 >= MIN_PANEL_MM
    numerals = [t.get_text() for ax in drawn for t in ax.texts]
    assert len(numerals) == points


@pytest.mark.parametrize(
    ("cloud", "n_scenarios", "n_models"),
    [
        *(("combined", k, n) for k in (1, 2) for n in (29, 43, 57, 71)),
        ("annual", 1, 85),
        ("annual", 1, 113),
        ("seasonal", 4, 40),
    ],
)
def test_large_ensembles_keep_panels_and_grow_the_canvas(
    cloud, n_scenarios, n_models, cst_preset
):
    """Up to 113 models: no raise, every model keyed, no panel squeezed."""
    from blueearth_cst.projections.projection_suite_figures import (
        change_cloud,
        combined_change_cloud,
        model_numbers,
        seasonal_change_cloud,
    )

    scenarios = ["ssp126", "ssp245", "ssp370", "ssp585"][:n_scenarios]
    rows = _cloud_rows(n_models, scenarios, [2041, 2081])
    numbers = model_numbers(rows)
    latest = rows.loc[rows.window_id == "2081-2100"]
    if cloud == "combined":
        fig, panels, points = combined_change_cloud(rows), n_scenarios, n_models
        points *= n_scenarios
    elif cloud == "annual":
        fig, panels, points = change_cloud(latest), 1, n_models
    else:
        fig = seasonal_change_cloud(_seasonal_rows(latest))
        panels, points = 4, 4 * n_scenarios * n_models
    _assert_full_key(fig, numbers, panels, points)
    plt.close(fig)


def test_change_clouds_number_and_key_every_model_at_scale(cst_preset):
    """20+ models, five scenarios and three windows: nothing dropped or clipped.

    Two scenarios leave one short panel row, so the key wraps into a second
    column below the period key; its columns must not overlap.
    """
    from blueearth_cst.projections.projection_suite_figures import (
        change_cloud,
        combined_change_cloud,
        model_numbers,
    )

    scenarios = ["ssp119", "ssp126", "ssp245", "ssp370", "ssp585"]
    rows = _cloud_rows(24, scenarios, [2021, 2041, 2081])
    numbers = model_numbers(rows)
    # Case-insensitive source_id order, independent of the model key.
    assert [label for _, label in numbers.values()][:3] == ["am00", "am02", "am04"]
    two = rows.loc[rows.scenario.isin(["ssp245", "ssp585"])]
    for fig, panels, points, canvas_mm in (
        (change_cloud(rows.loc[rows.window_id == "2041-2060"]), 1, 24 * 5, (140, 110)),
        (combined_change_cloud(rows), len(scenarios), 24 * 5, (180, 220)),
        (combined_change_cloud(two), 2, 24 * 2, (180, 80)),
    ):
        # These fit their standard canvas, which therefore does not grow.
        assert fig.get_size_inches() * 25.4 == pytest.approx(canvas_mm)
        _assert_full_key(fig, numbers, panels, points)
        plt.close(fig)
    fig = combined_change_cloud(rows)
    key = next(ax for ax in fig.axes if ax.get_visible() and not ax.axison)
    labels = [t.get_text() for t in key.get_legend().get_texts()]
    assert labels == [
        "2021–2040",
        "2041–2060",
        "2081–2100 (model no.)",
        "Towards the latest period",
    ]
    # Three windows: the head sits on the last step only.
    drawn = [ax for ax in fig.axes if ax.get_visible() and ax.axison]
    assert all(_heads(ax) == (24, 24) for ax in drawn)
    plt.close(fig)


def _seasonal_rows(rows):
    return pd.concat(
        [rows.assign(period=season) for season in ("DJF", "MAM", "JJA", "SON")]
    )


@pytest.mark.parametrize("annotation", ["none", "title"])
def test_cloud_key_and_arrows_hold_their_place_through_the_save(annotation, tmp_path):
    """The layout measured for the key and arrows is the one written to disk.

    Positions are compared in inches from the canvas bottom, which a title
    band above the canvas leaves unchanged.
    """
    from blueearth_cst.plotting.preset import use_preset
    from blueearth_cst.projections.projection_suite_figures import (
        change_cloud,
        combined_change_cloud,
        seasonal_change_cloud,
    )
    from blueearth_cst.shared.plot_preset import CST_PRESET
    from blueearth_cst.shared.snake_utils import save_figure

    def physical(fig):
        height = fig.get_size_inches()[1]
        renderer = fig.canvas.get_renderer()
        key = next(ax for ax in fig.axes if ax.get_visible() and not ax.axison)
        anchor = key.get_legend() or key.texts[0]  # period legend, or "Models"
        panel = next(ax for ax in fig.axes if ax.get_visible() and ax.axison)
        return (
            [
                np.array(ax.get_position().bounds) * [1, height, 1, height]
                for ax in fig.axes
            ],
            anchor.get_window_extent(renderer).y1 / fig.dpi,
            panel.get_position().y1 * height,
        )

    rows = _cloud_rows(12, ["ssp126", "ssp245", "ssp370", "ssp585"], [2021, 2041, 2081])
    with use_preset(CST_PRESET):
        figures = {
            "annual": change_cloud(rows.loc[rows.window_id == "2041-2060"]),
            "combined": combined_change_cloud(rows),
            "seasonal": seasonal_change_cloud(
                _seasonal_rows(rows.loc[rows.window_id == "2041-2060"])
            ),
        }
        for name, fig in figures.items():
            fig.canvas.draw()
            positions, anchor, top = physical(fig)
            # The key starts level with the top of the first panel.
            assert anchor == pytest.approx(top, abs=0.002), name
            save_figure(
                tmp_path / f"{name}.png",
                module="test",
                fig=fig,
                annotation=annotation,
                title="Title",
                caption="Caption",
                dpi=150,
                facecolor="white",
            )
            saved, saved_anchor, saved_top = physical(fig)
            for before, after in zip(positions, saved, strict=True):
                assert after[[0, 2]] == pytest.approx(before[[0, 2]], abs=1e-9), name
                assert after[[1, 3]] == pytest.approx(before[[1, 3]], abs=1e-6), name
            assert (saved_anchor, saved_top) == pytest.approx((anchor, top), abs=0.002)
            plt.close(fig)


def test_cloud_variability_box_and_caption_follow_the_band(suite):
    tables, record = suite
    name = "cmip6_precip_temp_change_cloud_basin.png"
    summary = tables["change_summary"]
    summary["noise_halfwidth"] = np.where(summary.quantity == "change_pct", 4.0, 0.3)
    fig = render_product(name, tables, record, window_id="2036-2065")
    (box,) = fig.axes[0].patches
    assert (box.get_width(), box.get_height()) == pytest.approx((8.0, 0.6))
    # The annual cloud keeps whole-point transparency.
    assert {c.get_alpha() for c in fig.axes[0].collections} == {0.8}
    plt.close(fig)
    text = caption(name, record, "2036-2065", {"variability_band": True})
    assert "Numbers identify models" in text and "Grey box: 90% range" in text
    tables["change_summary"]["noise_halfwidth"] = np.nan
    fig = render_product(name, tables, record, window_id="2036-2065")
    assert not fig.axes[0].patches
    plt.close(fig)
    assert "Grey box" not in caption(name, record, "2036-2065", {})


def test_seasonal_change_cloud_shares_limits_and_boxes_each_season(suite):
    from blueearth_cst.projections.projection_suite_figures import cloud_boxes

    tables, record = suite
    name = "cmip6_precip_temp_change_cloud_seasonal_basin.png"
    available = tables["availability"].set_index("filename")
    assert available.loc[name, "available"]
    summary = tables["change_summary"]
    summary["noise_halfwidth"] = np.where(summary.quantity == "change_pct", 4.0, 0.3)
    # A season without a band keeps its points but draws no box.
    summary.loc[summary.period == "JJA", "noise_halfwidth"] = np.nan
    fig = render_product(name, tables, record, window_id="2036-2065")
    panels = [ax for ax in fig.axes if ax.axison]
    assert [ax.get_title(loc="left") for ax in panels] == [
        "a) DJF",
        "b) MAM",
        "c) JJA",
        "d) SON",
    ]
    assert len({(ax.get_xlim(), ax.get_ylim()) for ax in panels}) == 1
    assert [len(ax.patches) for ax in panels] == [1, 1, 0, 1]
    assert all({t.get_text() for t in ax.texts} == {"1", "2"} for ax in panels)
    face = panels[0].collections[0]
    assert face.get_facecolor()[0][3] == 0.75 and face.get_edgecolor()[0][3] == 1
    plt.close(fig)
    boxes = cloud_boxes(tables, "2036-2065", periods=("DJF", "MAM", "JJA", "SON"))
    assert boxes["JJA"] is None and boxes["DJF"] == pytest.approx((4.0, 0.3))
    text = caption(name, record, "2036-2065", {"variability_band": True})
    assert text.startswith("Seasonal temperature change")
    assert "Grey boxes: 90% range" in text and "per season" in text


def test_spatial_maps_are_omitted_for_basins_few_native_cells_cover(suite, tmp_path):
    import geopandas as gpd
    from shapely.geometry import box

    from blueearth_cst.projections.gcm_diagnostic_figures import (
        MIN_MAP_CELLS,
        basin_cells,
    )

    basin = box(5.2, 50.2, 6.8, 51.8)  # inside four 2-degree cells
    coarse = xr.DataArray(
        np.zeros((3, 3)),
        coords={"lat": [49.0, 51.0, 53.0], "lon": [4.0, 6.0, 8.0]},
        dims=("lat", "lon"),
    )
    assert basin_cells(coarse, basin) == 1
    fine = coarse.interp(lat=np.arange(49.0, 53.5, 0.5), lon=np.arange(4, 8.5, 0.5))
    assert basin_cells(fine, basin) >= MIN_MAP_CELLS

    tables, record = suite
    tables["availability"]["available"] = False
    tables["availability"]["reason"] = "synthetic unavailable product"
    grids = tmp_path / "gridded_changes"
    grids.mkdir()
    members = []
    for i, model in enumerate(("TEST/A", "TEST/B", "TEST/C")):
        path = grids / f"member_{i}.nc"
        (coarse + 1).to_dataset(name="temp_annual").to_netcdf(path)
        members.append(
            {
                "model": model,
                "scenario": "ssp245",
                "member": "r1",
                "window_id": "2036-2065",
                "path": path.name,
            }
        )
    (grids / "inventory.json").write_text(json.dumps({"members": members}))
    geoms = tmp_path / "basins.geojson"
    gpd.GeoDataFrame(geometry=[basin], crs=4326).to_file(geoms)
    plots = tmp_path / "plots"
    manifest, skipped = render_suite(
        tables, record, plots, gridded_changes=grids, map_geoms=[geoms]
    )
    # The agreement map is drawn although the native-grid maps are omitted,
    # and the omission's pattern does not name it.
    agreement = "period_2036_2065/cmip6_temp_annual_agreement_map_basin.png"
    assert list(manifest) == [agreement]
    assert (plots / agreement).exists()
    assert manifest[agreement]["model_counts"] == {"ssp245": [3, 3]}
    text = manifest[agreement]["caption"]
    assert "common 1° latitude–longitude grid" in text
    assert "can differ from the basin-mean classes of the robustness matrix" in text
    pattern = "period_2036_2065/cmip6_*_change_map_*.png"
    assert not fnmatch(agreement, pattern)
    reason = (
        "median model has 1 native cell intersecting the basin, fewer than the 4 "
        "native-grid change maps require"
    )
    assert {"path": pattern, "reason": reason} in skipped
    assert f"- {pattern}: {reason}" in (plots / "figure_captions.md").read_text(
        encoding="utf-8"
    )


def _cells_over_loop(xs, ys, basin):
    """The native-cell count's former per-box loop, kept as the parity reference."""
    from shapely.geometry import box

    mask = np.zeros((len(ys) - 1, len(xs) - 1), dtype=bool)
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            cell = box(
                min(xs[i], xs[i + 1]),
                min(ys[j], ys[j + 1]),
                max(xs[i], xs[i + 1]),
                max(ys[j], ys[j + 1]),
            )
            mask[j, i] = basin.intersection(cell).area > 1e-9 * cell.area
    return mask


def test_basin_cells_match_the_per_box_overlap_rule():
    """Drawn boxes with positive overlap: touching boxes, holes, any order."""
    from shapely.geometry import MultiPolygon, Polygon, box

    from blueearth_cst.projections.gcm_diagnostic_figures import (
        _cells_over,
        basin_cells,
    )
    from blueearth_cst.projections.grid_weights import midpoint_edges

    # Edges at whole degrees: the basin's west and north sides lie on box
    # edges, so the boxes beyond them only touch it.
    touching = box(6.0, 50.3, 7.4, 52.0)
    ring = Polygon(
        [(4.2, 48.1), (9.7, 48.4), (9.1, 53.6), (4.6, 53.2)],
        [[(6.1, 50.1), (7.9, 50.2), (7.6, 51.8), (6.3, 51.7)]],
    )
    islands = MultiPolygon([box(4.05, 49.05, 4.6, 49.4), box(8.2, 52.1, 9.9, 53.9)])
    grids = [
        (np.arange(3.0, 11.0), np.arange(47.0, 55.0)),  # whole-degree edges
        (np.arange(3.5, 11.0, 1.875), np.array([47.6, 49.4, 51.3, 53.1, 54.9])),
        (np.arange(3.25, 11.0, 0.5), np.arange(54.75, 47.0, -0.5)),  # N->S
    ]
    for basin in (touching, ring, islands):
        for lon, lat in grids:
            xs, ys = midpoint_edges(lon), midpoint_edges(lat)
            expected = _cells_over_loop(xs, ys, basin)
            assert np.array_equal(_cells_over(xs, ys, basin), expected)
            field = _field(lon, lat, np.zeros((len(lat), len(lon))))
            assert basin_cells(field, basin) == expected.sum()
    # The touching case is exercised: boxes sharing only an edge drop out.
    xs, ys = np.arange(3.0, 11.0), np.arange(47.0, 55.0)
    assert _touches_a_box(touching, xs, ys) and _cells_over(xs, ys, touching).sum() == 4


def _touches_a_box(basin, xs, ys):
    """Whether some box between the edges touches ``basin`` without overlapping."""
    from shapely.geometry import box

    return any(
        basin.touches(box(xs[i], ys[j], xs[i + 1], ys[j + 1]))
        for i in range(len(xs) - 1)
        for j in range(len(ys) - 1)
    )


def _field(lon, lat, values):
    return xr.DataArray(
        np.asarray(values, dtype=float),
        coords={"lat": lat, "lon": lon},
        dims=("lat", "lon"),
    )


def test_agreement_remap_weights_by_spherical_overlap_and_cover():
    from blueearth_cst.projections.gcm_diagnostic_figures import remap_by_overlap

    # Native rows 58–60° (0) and 60–62° (10); the target cell spans 59–61°.
    field = _field([0.0, 2.0], [59.0, 61.0], [[0.0, 0.0], [10.0, np.nan]])
    sin = np.sin(np.deg2rad([59.0, 60.0, 61.0]))
    spherical = 10 * (sin[2] - sin[1]) / (sin[2] - sin[0])  # a planar mean gives 5
    lat = np.array([59.0, 61.0])
    for native in (field, field.isel(lat=slice(None, None, -1))):
        (value,) = remap_by_overlap(native, np.array([0.0, 1.0]), lat)[0]
        assert value == pytest.approx(spherical, rel=1e-12)
    # The missing native cell leaves its half uncovered: about half the area
    # stays, so the cell keeps the finite part's value.
    (value,) = remap_by_overlap(field, np.array([1.0, 2.0]), lat)[0]
    assert value == pytest.approx(0.0)
    # Native cells cover 56% (kept) or 40% (dropped) of a cell's longitudes.
    (half,) = remap_by_overlap(field, np.array([-1.8, 0.0]), lat)[0]
    (less,) = remap_by_overlap(field, np.array([-2.2, -0.2]), lat)[0]
    assert np.isfinite(half) and np.isnan(less)


def test_agreement_marks_cells_where_fewer_than_80_percent_share_the_sign():
    from blueearth_cst.projections.gcm_diagnostic_figures import (
        model_agreement,
        remap_by_overlap,
    )

    lon_edges, lat_edges = np.array([0.0, 1.0, 2.0]), np.array([50.0, 51.0])
    half = [50.25, 50.75]
    models = [
        _field([0.5, 1.5], half, [[1, 2], [1, 2]]),
        _field([0.25, 0.75, 1.25, 1.75], half, [[2, 2, -1, -1]] * 2),
        _field([1.0, 3.0], [50.5, 52.5], [[3, 3], [3, 3]]),  # one 2° cell
        _field([0.5, 1.5], half, [[1, -2], [1, -2]]),
        # Edges 0.05, 0.65, 1.25: a quarter of the right cell, so it drops out.
        _field([0.35, 0.95], half, [[1, 1], [1, 1]]),
    ]
    stack = [remap_by_overlap(m, lon_edges, lat_edges) for m in models]
    count, median, agree = model_agreement(stack)
    # Left: five models, all positive. Right: four models, two of each sign.
    assert count.tolist() == [[5, 4]]
    assert median[0, 0] == pytest.approx(1.0) and median[0, 1] == pytest.approx(0.5)
    assert agree.tolist() == [[True, False]]
    count, median, agree = model_agreement(stack[:2])
    assert np.isnan(median).all() and not agree.any()


def test_robustness_matrix_draws_classes_and_hatches_unclassified(suite):
    from blueearth_cst.projections.projection_suite_figures import (
        AGREED_FILLS,
        NO_ROBUST_FILL,
        ROBUST_FILLS,
        _robustness_handles,
        unclassified_cells,
    )

    tables, record = suite
    name = "cmip6_precip_temp_sign_agreement_basin.png"
    agreement = tables["sign_agreement"]
    shown = agreement.statistic.eq("mean") & agreement.period.isin(
        ["annual", "DJF", "MAM", "JJA", "SON"]
    )
    temp = shown & agreement.variable.eq("temp") & agreement.quantity.eq("change")
    precip = (
        shown & agreement.variable.eq("precip") & agreement.quantity.eq("change_pct")
    )
    classes = ["robust", "agreed_sign", "conflicting", "no_robust_change", ""]
    agreement.loc[temp, "robustness"] = classes
    agreement.loc[temp, "median_sign"] = "+"
    # The unclassified temperature cell has no model change at all.
    no_change = agreement.index[temp][-1]
    agreement.loc[no_change, "n"] = 0
    agreement.loc[precip, "robustness"] = "robust"
    agreement.loc[precip, "median_sign"] = "−"
    # A dry-excluded cell is hatched whatever its class, under the dry
    # wording, although it has neither a class nor a model.
    dry, unknown = agreement.index[precip][:2]
    agreement.loc[dry, ["n", "robustness"]] = [0, ""]
    # Models with changes, at most half of them with a variability estimate.
    agreement.loc[unknown, "robustness"] = ""
    reasons = ["no model change", "too few models with a variability estimate"]
    assert unclassified_cells(tables, "2036-2065") == reasons
    fig = render_product(name, tables, record, window_id="2036-2065")
    panel_temp, panel_precip = fig.axes
    fills = [
        to_hex(p.get_facecolor())
        for p in panel_temp.patches
        if to_hex(p.get_facecolor()) != "#ffffff"
    ]
    assert fills == [ROBUST_FILLS["+"], AGREED_FILLS["+"], NO_ROBUST_FILL]
    assert [t.get_text() for t in panel_temp.texts] == ["+", "+"]
    assert [t.get_text() for t in panel_precip.texts] == ["−"] * 3
    labels = [t.get_text() for t in fig.legends[0].get_texts()]
    ordered = [
        "Robust signal (+ / −)",
        "No robust signal, models agree on sign (+ / −)",
        "Conflicting signals",
        "No change or no robust signal",
        "Excluded (too few models)",
        "Excluded (no model change)",
        "Excluded (too few models with a variability estimate)",
    ]
    # Two columns would run past this one-scenario canvas: one column, in
    # class order, the excluded reasons after the classes.
    assert labels == ordered
    # Two columns, where they fit, read row-wise in the same order.
    _, two = _robustness_handles(["too few models", *reasons], 2)
    assert two == [ordered[i] for i in (0, 2, 4, 6, 1, 3, 5)]
    fig.canvas.draw()
    assert fig.bbox.contains(*fig.legends[0].get_window_extent().p1)
    plt.close(fig)
    text = caption(
        name, record, "2036-2065", {"mostly_dry": True, "unclassified": reasons}
    )
    for phrase in (
        "Robust signal: at least 66% of models exceed",
        "Cross-Chapter Box Atlas.1 approach C",
        "simple approach (approach B)",
        "1985–2014 interannual standard deviation",
        "Hatched cells: too few models above the dry threshold or no model change "
        "or too few models with a variability estimate.",
    ):
        assert phrase in text
    # The dry rule takes precedence: its cell adds no "no model change".
    agreement.loc[no_change, ["n", "robustness"]] = [3, "no_robust_change"]
    assert unclassified_cells(tables, "2036-2065") == [
        "too few models with a variability estimate"
    ]


def test_agreement_scale_uses_one_half_of_the_ar6_map_when_one_sign_occurs():
    from blueearth_cst.projections.gcm_diagnostic_figures import _agreement_scale

    warming = _agreement_scale("temp", [0.3, 1.7, 2.2])
    assert warming.boundaries[0] == 0 and warming.boundaries[-1] >= 2.2
    # Every class is on the warm (red) half of temp_div.
    assert all(r > b for r, _, b, _ in warming.colors)
    drying = _agreement_scale("precip", [-6.0, -0.5])
    assert drying.boundaries[-1] == 0 and drying.boundaries[0] <= -6.0
    assert all(r > g > b for r, g, b, _ in drying.colors)  # prec_div browns
    mixed = _agreement_scale("precip", [-1.0, 3.0])
    assert mixed.boundaries[0] == -mixed.boundaries[-1] and 0 in mixed.boundaries
    # Both halves: brown below zero, teal above.
    assert mixed.colors[0][0] > mixed.colors[0][2]
    assert mixed.colors[-1][1] > mixed.colors[-1][0]


def test_agreement_panels_wrap_in_two_columns():
    from blueearth_cst.plotting.prepared_maps import RasterMap, draw_raster_panels
    from blueearth_cst.plotting.preset import use_preset
    from blueearth_cst.projections.gcm_diagnostic_figures import (
        _agreement_preset,
        _agreement_scale,
    )
    from blueearth_cst.shared.map_frames import frame_from_extent
    from blueearth_cst.shared.plot_preset import CST_PRESET

    frame = frame_from_extent((6.0, 9.0, 50.0, 52.0))
    lon, lat = np.arange(6.0, 10.0), np.arange(50.0, 53.0)
    with use_preset(CST_PRESET):
        for panels, shape in ((1, (1, 1)), (4, (2, 2)), (5, (3, 2))):
            raster = RasterMap(np.ones((2, 3)), lon, lat)
            with use_preset(_agreement_preset(frame, panels), rcparams=False):
                (fig,) = draw_raster_panels(
                    [raster] * panels,
                    [f"p{i}" for i in range(panels)],
                    frame,
                    _agreement_scale("temp", [1.0]),
                    {},
                )
            maps = [ax for ax in fig.axes if np.allclose(ax.get_xlim(), (6.0, 9.0))]
            assert len(maps) == panels
            rows = {round(ax.get_position().y0, 4) for ax in maps}
            columns = {round(ax.get_position().x0, 4) for ax in maps}
            assert (len(rows), len(columns)) == shape
            plt.close(fig)
        # A tall frame narrows the canvas so each map stays at most 70 mm tall.
        tall = frame_from_extent((6.0, 7.0, 40.0, 50.0))
        assert _agreement_preset(tall, 4).map_panels["width_mm"] < 100
