"""Canonical WF0 declaration, missing-data and table round-trip contracts."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from blueearth_cst.climate_analysis.diagnostic_outputs import (
    TABLES,
    diagnostic_comparison_outputs,
    diagnostic_source_outputs,
)
from blueearth_cst.climate_analysis.diagnostic_render import load_result, render
from blueearth_cst.climate_analysis.diagnostic_settings import parse_settings
from blueearth_cst.climate_analysis.diagnostic_tables import compute, write_tables
from blueearth_cst.climate_analysis.table_files import FILES


@pytest.mark.parametrize(
    "typical,bands,step",
    [(76.077, 5, 40), (129, 5, 60), (55, 7, 20), (51, 9, 12), (0, 5, 0.4)],
)
def test_monthly_anomaly_uses_round_equal_width_bands(typical, bands, step):
    import matplotlib.pyplot as plt

    from blueearth_cst.climate_analysis.diagnostic_figures import View, anomaly

    years = np.array([2000, 2001])
    grid = pd.DataFrame(typical, index=np.arange(1, 13), columns=years)
    view = View(
        sources=["chirps"],
        labels={"chirps": "CHIRPS"},
        styles={},
        results={"chirps": {"anomaly": grid}},
        years=years,
        m0=1,
        reference=(2000, 2001),
        wet_mm=1,
        agreement=pd.DataFrame(),
        common_years=years,
    )
    fig = anomaly(view)
    try:
        mesh = fig.axes[0].collections[0]
        boundaries = mesh.norm.boundaries
        assert mesh.cmap.N == len(boundaries) - 1 == bands
        assert boundaries[-1] >= typical
        np.testing.assert_allclose(boundaries, -boundaries[::-1])
        np.testing.assert_allclose(np.diff(boundaries), step)
        np.testing.assert_array_equal(fig.axes[-1].get_yticks(), boundaries)
        np.testing.assert_array_equal(
            mesh.to_rgba([-step / 4, 0, step / 4]), np.ones((3, 4))
        )
    finally:
        plt.close(fig)


def test_short_record_acf_confidence_limits_fit_inside_axes():
    import matplotlib.pyplot as plt

    from blueearth_cst.climate_analysis.diagnostic_figures import View, acf

    view = View(
        sources=["chirps"],
        labels={"chirps": "CHIRPS"},
        styles={"chirps": ("#bf6a3c", "o")},
        results={
            "chirps": {
                "acf": pd.DataFrame(
                    {"r": [0.0, np.nan], "pairs": [10, 0]}, index=[1, 2]
                )
            }
        },
        years=np.array([2000]),
        m0=1,
        reference=(2000, 2000),
        wet_mm=1,
        agreement=pd.DataFrame(),
        common_years=np.array([2000]),
    )
    fig = acf(view)
    low, high = fig.axes[0].get_ylim()
    assert low <= -1.96 / np.sqrt(10) and high >= 1.96 / np.sqrt(10)
    plt.close(fig)


@pytest.mark.parametrize("stale", [False, True])
def test_render_checks_inputs_before_export_then_uses_loaded_snapshot(
    tmp_path, monkeypatch, stale
):
    from blueearth_cst.climate_analysis import diagnostic_render as dr

    settings = parse_settings(None, {"start": 2000, "end": 2005}, ["chirps"])
    daily = pd.DataFrame(
        {"precip": np.nan, "temp": np.nan},
        index=pd.date_range("2000-01-01", "2005-12-31"),
    )
    _, tables = compute(daily, settings, 1, (2000, 2005))
    paths = diagnostic_source_outputs(tmp_path, "chirps", settings)
    write_tables(paths, {"chirps": tables}, settings, 1, (2000, 2005), {})
    paths["figures"] = {
        key: value
        for key, value in paths["figures"].items()
        if key in {"seasonal", "anomaly"}
    }
    checks = []

    def load_once(*args, **kwargs):
        assert not checks, "Rendering must not repeat the input check for each PNG"
        checks.append(True)
        if stale:
            raise ValueError("Historical reference is stale")
        return {}

    monkeypatch.setattr(dr, "load_reference", load_once)
    params = dict(
        source_specs=[], selected="chirps", m0=1, completeness={}, shared_inputs={}
    )
    arguments = dict(map_reference="reference.json", map_reference_params=params)
    if stale:
        with pytest.raises(ValueError, match="reference is stale"):
            render(paths, settings, 1, ["chirps"], [tmp_path], **arguments)
        assert not list(tmp_path.rglob("*.png"))
    else:
        records = render(paths, settings, 1, ["chirps"], [tmp_path], **arguments)
        assert len(records) == 2
        assert all(Path(filename).is_file() for filename in paths["figures"].values())
    assert len(checks) == 1


def test_source_summary_preserves_extracted_metadata_and_readiness(tmp_path):
    import xarray as xr

    from blueearth_cst.climate_analysis.diagnostic_source_summary import (
        summarize_sources,
        write_comparison_table,
    )

    stores = {}
    for source, step in (("era5", 0.25), ("chirps", 0.05)):
        ds = xr.Dataset(
            {"precip": (("time", "latitude", "longitude"), np.ones((2, 2, 2)))},
            coords={
                "time": pd.date_range("2001-02-03", periods=2),
                "latitude": [0, step],
                "longitude": [10, 10 + step],
            },
            attrs={"paper_ref": "Source paper", "notes": "Extraction note"},
        )
        stores[source] = tmp_path / f"{source}.nc"
        ds.to_netcdf(stores[source])
    table = summarize_sources(stores)
    assert list(table.columns) == [
        "source",
        "temporal_resolution",
        "time_window",
        "spatial_resolution",
        "reference",
        "remarks",
        "wg1_status",
        "wg1_diffs",
    ]
    assert table.source.tolist() == ["era5", "chirps"]
    assert table.temporal_resolution.tolist() == ["daily", "daily"]
    # The days the stamps 2001-02-03 and 2001-02-04 describe.
    assert table.time_window.tolist() == ["2001-02-02 → 2001-02-03"] * 2
    assert table.spatial_resolution.tolist() == ["0.25°", "0.05°"]
    assert table.reference.tolist() == ["Source paper"] * 2
    assert table.remarks.tolist() == [
        "Extraction note",
        "Extraction note; precipitation only; no ERA5 companion fields; promotion requires re-extraction",
    ]
    assert table.wg1_status.tolist() == ["not ready"] * 2
    assert "expected data variable 'temp' absent" in table.wg1_diffs.iloc[1]
    csv, md = write_comparison_table(table, tmp_path / "comparison")
    pd.testing.assert_frame_equal(pd.read_csv(csv), table)
    text = md.read_text(encoding="utf-8")
    assert text.startswith("# Gridded climate datasets compared\n\n")
    assert "## WG-1 readiness of extracted stores" in text
    assert (
        "not a check of record length, missing values or scientific suitability" in text
    )
    assert "precipitation only; no ERA5 companion fields" in text
    with pytest.raises(ValueError, match="two sources"):
        summarize_sources({"era5": stores["era5"]})


def test_canonical_inventory_and_one_source_refusal():
    settings = parse_settings(None, {"start": 2000, "end": 2016}, ["era5", "chirps"])
    era5 = diagnostic_source_outputs("era5", "era5", settings)
    chirps = diagnostic_source_outputs("chirps", "chirps", settings)
    comparison = diagnostic_comparison_outputs(
        "comparison", ["era5", "chirps"], settings
    )
    for name, paths in (("era5", era5), ("chirps", chirps), ("comparison", comparison)):
        plot_root = Path(name) / "plots"
        table_root = Path(name) / "tables"
        if name == "comparison":
            plot_root /= "basin_average"
            table_root /= "basin_average"
        assert Path(paths["root"]) == Path(name)
        assert all(Path(p).parent == plot_root for p in paths["figures"].values())
        assert Path(paths["compute"]["monthly"]).parent == table_root
        assert Path(paths["compute"]["homogeneity"]).parent == table_root / "supporting"
        assert Path(paths["compute"]["pt_anomalies"]).parent == (
            Path(name) / "_engine/figure_data"
        )
        assert Path(paths["compute"]["metadata"]).parent == Path(name) / "_engine"
        assert Path(paths["render"]["captions_md"]) == plot_root / "figure_captions.md"
    assert comparison["source_summary"] == {
        "dataset_comparison_csv": str(Path("comparison/dataset_comparison.csv")),
        "dataset_comparison_md": str(Path("comparison/dataset_comparison.md")),
    }
    # 2000-2016 holds three trend start years, fewer than the sensitivity figure
    # needs, so the comparison declares one figure fewer.
    assert [len(x["figures"]) for x in (era5, chirps, comparison)] == [17, 13, 13]
    for paths in (era5, chirps, comparison):
        assert "extreme-intensity" in paths["figures"]
        assert (
            not {"spi-checks", "extreme-Rx1day", "extreme-Rx5day", "extreme-SDII"}
            & paths["figures"].keys()
        )
    assert all("coverage" not in x["figures"] for x in (era5, chirps, comparison))
    assert all("percentile" not in x["figures"] for x in (era5, chirps, comparison))
    assert all(
        p.endswith(".png")
        for x in (era5, chirps, comparison)
        for p in x["figures"].values()
    )
    assert "_engine/plots/figure_captions.json" in era5["render"][
        "captions_json"
    ].replace("\\", "/")
    with pytest.raises(ValueError, match="two sources"):
        diagnostic_comparison_outputs("comparison", ["era5"], settings)
    with pytest.raises(ValueError, match="registered"):
        parse_settings(
            {"subbasin_figures": True}, {"start": 2000, "end": 2016}, ["era5"]
        )


@pytest.mark.parametrize("kind", ["zero", "constant", "missing", "no_overlap"])
def test_unavailable_records_keep_table_headers_and_round_trip(tmp_path, kind, capsys):
    idx = pd.date_range("2000-01-01", "2005-12-31")
    p = np.zeros(len(idx)) if kind == "zero" else np.ones(len(idx))
    if kind == "missing":
        p[:] = np.nan
    daily = pd.DataFrame({"precip": p, "temp": np.nan}, index=idx)
    settings = parse_settings(None, {"start": 2000, "end": 2005}, ["chirps"])
    period = (1990, 1995) if kind == "no_overlap" else (2000, 2005)
    _, tables = compute(daily, settings, 1, period)
    assert set(tables) == set(TABLES)
    assert all(len(t.columns) for t in tables.values())
    paths = diagnostic_source_outputs(tmp_path, "chirps", settings)
    write_tables(paths, {"chirps": tables}, settings, 1, period, {})
    assert all(Path(paths["compute"][k]).is_file() for k in FILES)
    loaded = load_result(paths["root"], "chirps")
    assert loaded["tclim"] is None
    if kind in {"missing", "no_overlap"}:
        paths["figures"].pop("map-precip")
        records = render(paths, settings, 1, ["chirps"], [paths["root"]])
        assert len(records) == 12
        titles = json.loads(
            (tmp_path / "_engine/plots/figure_titles.json").read_text(encoding="utf-8")
        )["figures"]
        assert set(titles) == set(records)
        assert all("CHIRPS" in entry["title"] for entry in titles.values())
        assert (tmp_path / "plots/figure_titles.md").is_file()
        assert not any("monthly_percentile" in path for path in records)
        assert all((Path(paths["root"]) / p).is_file() for p in records)
        series = next(r for r in records.values() if r["encoding"] == "series")
        assert series["availability"].startswith("Unavailable")
        assert "no usable data or reference fit" in series["caption"]
        output = capsys.readouterr().out
        # The figure folder, not the engine captions JSON.
        assert "Wrote 12 diagnostic figures for chirps → " in output
        row = next(line for line in output.splitlines() if "diagnostic figures" in line)
        assert row.endswith("/plots") and "figure_captions.json" not in row
        assert "no native temperature" in output


@pytest.mark.parametrize("compared, expected", [(True, True), (False, False)])
def test_sensitivity_omission_is_left_to_the_comparison(compared, expected):
    """A same-period comparison states the omission once for every source."""
    from blueearth_cst.climate_analysis.diagnostic_render import (
        _reported_by_comparison,
    )

    period = {"start": 2006, "end": 2021}
    settings = {
        "source_period": period,
        "comparison_period": period,
        "compared": compared,
    }
    assert _reported_by_comparison(settings, ["era5"]) is expected
    assert _reported_by_comparison(settings, ["era5", "eobs"]) is False
    # A different source period is a different fact, so it is still stated.
    shorter = settings | {"source_period": {"start": 2008, "end": 2021}}
    assert _reported_by_comparison(shorter, ["era5"]) is False


@pytest.mark.parametrize("rainfall_source", ["chirps", "radar_qpe"])
def test_comparison_split_tables_and_single_temperature_carrier_render(
    tmp_path, rainfall_source
):
    sources = ["era5", rainfall_source]
    settings = parse_settings(None, {"start": 2000, "end": 2002}, sources)
    dates = pd.date_range("2000-01-01", "2002-12-31")
    results = {}
    stores = []
    for source in sources:
        daily = pd.DataFrame(
            {"precip": 3.0, "temp": 20.0 if source == "era5" else np.nan},
            index=dates,
        )
        _, tables = compute(daily, settings, 1, (2000, 2002))
        results[source] = tables
        store = tmp_path / source
        source_paths = diagnostic_source_outputs(store, source, settings)
        write_tables(source_paths, {source: tables}, settings, 1, (2000, 2002), {})
        stores.append(store)
    paths = diagnostic_comparison_outputs(tmp_path / "comparison", sources, settings)
    write_tables(paths, results, settings, 1, (2000, 2002), {})
    # Agreement is written by the comparison adapter, independently of diagnostic tables.
    visible = {
        key
        for key, path in paths["compute"].items()
        if Path(path).parent == tmp_path / "comparison/tables/basin_average"
    }
    assert visible == {
        "annual",
        "monthly",
        "climatology",
        "spi",
        "drought_events",
        "trends",
        "agreement",
    }
    assert all(Path(paths["compute"][key]).is_file() for key in FILES)
    paths["figures"] = {
        key: paths["figures"][key] for key in ("seasonal", "temperature")
    }
    records = render(paths, settings, 1, sources, stores)
    assert len(records) == 2
    records_by_name = {Path(path).name: record for path, record in records.items()}
    temperature = records_by_name["temp_monthly_cycle_basin.png"]
    assert temperature["sources"] == ["era5"]
    assert (
        "ERA5" in temperature["title"]
        and rainfall_source.upper() not in temperature["title"]
    )
    assert temperature["availability"] == "available"
    rainfall = records_by_name[Path(paths["figures"]["seasonal"]).name]
    assert rainfall["sources"] == sources
    assert rainfall_source.upper() in rainfall["title"]
    assert rainfall["availability"] == "available"


def test_an_omitted_sensitivity_figure_removes_a_stale_earlier_render(tmp_path):
    """A figure from an earlier, longer period must not survive as if current."""
    sources = ["era5", "chirps"]
    settings = parse_settings(None, {"start": 2000, "end": 2002}, sources)
    dates = pd.date_range("2000-01-01", "2002-12-31")
    results, stores = {}, []
    for source in sources:
        daily = pd.DataFrame({"precip": 3.0, "temp": 20.0}, index=dates)
        _, results[source] = compute(daily, settings, 1, (2000, 2002))
        stores.append(tmp_path / source)
        source_paths = diagnostic_source_outputs(stores[-1], source, settings)
        write_tables(
            source_paths, {source: results[source]}, settings, 1, (2000, 2002), {}
        )
    paths = diagnostic_comparison_outputs(tmp_path / "comparison", sources, settings)
    write_tables(paths, results, settings, 1, (2000, 2002), {})
    assert "sensitivity" not in paths["figures"]
    plots = Path(paths["render"]["captions_md"]).parent
    stale = plots / "precip_trend_sensitivity_basin.png"
    kept = plots / "unrelated.png"
    for path in (stale, kept):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"png")
    paths["figures"] = {"temperature": paths["figures"]["temperature"]}
    render(paths, settings, 1, sources, stores)
    assert not stale.exists()
    assert kept.exists()


@pytest.mark.parametrize("legacy_folder", ["tables", "tables/basin-average"])
def test_comparison_rerender_reads_legacy_table_layout(
    tmp_path, monkeypatch, legacy_folder
):
    from blueearth_cst.climate_analysis import diagnostic_rerender as retained

    root = tmp_path / "data/climate/historical/comparison"
    sources = ["era5", "chirps"]
    settings = parse_settings(None, {"start": 2000, "end": 2002}, sources)
    metadata = root / "_engine/diagnostics.json"
    metadata.parent.mkdir(parents=True)
    metadata.write_text(
        json.dumps(
            {
                "sources": sources,
                "settings": settings,
                "water_year_start": 1,
            }
        ),
        encoding="utf-8",
    )
    folder = root / legacy_folder
    folder.mkdir(parents=True)
    for name in TABLES:
        (folder / f"{name}.csv").write_text("source\nera5\n", encoding="utf-8")
    monkeypatch.setattr(retained, "load_retained_reference", lambda _: {})
    monkeypatch.setattr(
        retained, "source_stores", lambda *args: {s: tmp_path / s for s in sources}
    )
    calls = []
    monkeypatch.setattr(retained, "render", lambda *args, **kwargs: calls.append(args))
    retained.rerender_comparisons(tmp_path, tmp_path / "preview")
    # load_result reads the per-table files of schema 1-2 itself.
    assert len(calls) == 1


def test_opt_in_subbasin_tables_pngs_and_caption_inventory(tmp_path):
    import json
    from types import SimpleNamespace

    from blueearth_cst.climate_analysis.diagnostic_subbasins import render_subbasins
    from blueearth_cst.climate_analysis.diagnostic_tables import write_json

    settings = parse_settings({}, {"start": 2000, "end": 2016}, ["era5", "chirps"])
    settings["subbasin_figures"] = True
    folders = []
    idx = pd.date_range("2000-01-01", "2016-12-31")
    rng = np.random.default_rng(3)
    for source in ("era5", "chirps"):
        folder = tmp_path / source / "tables" / "subbasins"
        folders.append(str(folder))
        sub = folder / "subbasin_101"
        sub.mkdir(parents=True)
        frame = pd.DataFrame(
            {
                "precip": rng.gamma(0.6, 8, len(idx)),
                "temp": rng.normal(25, 2, len(idx)) if source == "era5" else np.nan,
            },
            index=idx,
        )
        frame.index.name = "date"
        frame.to_csv(sub / "daily_basin.csv")
        _, tables = compute(frame, settings, 1, (2000, 2016))
        for name in (
            "precip_climatology",
            "temp_climatology",
            "annual_indices",
            "trends",
        ):
            tables[name].to_csv(sub / f"{name}.csv", index=False)
    for sources in (["era5"], ["chirps"]):
        root = tmp_path / sources[0]
        write_json(
            root / "plots" / "_engine" / "figure_captions.json",
            {"schema_version": 1, "figures": {}},
        )
        output = SimpleNamespace(
            subbasin_figures=str(root / "plots" / "subbasins"),
            subbasin_tables=str(root / "tables" / "subbasins"),
        )
        sm = SimpleNamespace(
            params=SimpleNamespace(
                subbasin_table_dirs=[folders[0 if sources[0] == "era5" else 1]],
                m0=1,
                annotation="caption",
            ),
            output=output,
        )
        render_subbasins(sm, settings, sources)
        assert (root / "plots" / "figure_captions.md").is_file()
        assert not (root / "figure_captions.md").exists()
        records = json.loads(
            (root / "_engine" / "plots" / "figure_captions.json").read_text()
        )["figures"]
        assert len(records) == (3 if sources == ["era5"] else 2)
        assert all(
            (root / path).is_file() and r["captioned_path"] is None
            for path, r in records.items()
        )
        assert (
            root / "tables" / "subbasins" / "subbasin_101" / "annual_indices.csv"
        ).is_file()


def test_exact_basin_mask_and_unresolved_temperature_units(tmp_path):
    import xarray as xr

    from blueearth_cst.climate_analysis.diagnostic_tables import daily_series

    ds = xr.Dataset(
        {
            "precip": (("time", "latitude", "longitude"), np.ones((3, 2, 2))),
            "temp": (("time", "latitude", "longitude"), np.full((3, 2, 2), 300.0)),
        },
        coords={
            "time": pd.date_range("2000-01-01", periods=3),
            "latitude": [0.0, 1.0],
            "longitude": [10.0, 11.0],
        },
    )
    ds.temp.attrs["units"] = "K"
    nc = tmp_path / "climate.nc"
    ds.to_netcdf(nc)
    cells = tmp_path / "basin_cells.csv"
    pd.DataFrame({"latitude": [0.0], "longitude": [10.0]}).to_csv(cells, index=False)
    frame, lineage = daily_series(nc, cells, "era5")
    assert frame.precip.eq(1.0).all() and frame.temp.isna().all()
    assert "era5: temperature diagnostics unavailable" in lineage["warnings"][0]
    pd.DataFrame({"latitude": [0.0, 3.0], "longitude": [10.0, 10.0]}).to_csv(
        cells, index=False
    )
    with pytest.raises(ValueError, match="every declared cell"):
        daily_series(nc, cells, "era5")


@pytest.mark.parametrize(
    "attrs,spacing",
    [
        ({"latitude_resolution": 0.25, "longitude_resolution": 0.25}, "0.25°"),
        (
            {"latitude_resolution": 0.25, "longitude_resolution": 0.5},
            "0.5° longitude × 0.25° latitude",
        ),
        ({"latitude_resolution": 0.25}, None),
        ({"latitude_resolution": 0.0, "longitude_resolution": 0.25}, None),
        ({"latitude_resolution": True, "longitude_resolution": 0.25}, None),
    ],
)
def test_climatology_caption_spacing_comes_from_the_field_or_is_omitted(attrs, spacing):
    import xarray as xr

    from blueearth_cst.climate_analysis.diagnostic_render import native_spacing

    assert native_spacing(xr.DataArray([1.0], attrs=attrs)) == spacing


@pytest.mark.parametrize("cells,few", [(0, False), (6, True), (12, True), (13, False)])
def test_climatology_caption_is_a_caption_not_a_title(cells, few):
    from blueearth_cst.climate_analysis.diagnostic_render import (
        climatology_map_caption_parts,
    )
    from blueearth_cst.shared.map_frames import map_caption

    lead, notes = climatology_map_caption_parts(
        "precip",
        [1991, 2020],
        "0.25°",
        cells,
        ["2 cells fall below and 0 above the colour scale"],
    )
    text = map_caption(lead, "era5", notes)
    assert text.startswith(
        "Mean annual precipitation (mm/year) for 1991–2020 on the native 0.25° grid "
        "from ERA5 (Hersbach et al., 2019). 2 cells fall below"
    )
    assert text.endswith("Each colour block is one grid cell.") is few
    lead, _ = climatology_map_caption_parts("temp", [1991, 2020], None, cells, [])
    assert lead.endswith("on the native source grid")
    lead, _ = climatology_map_caption_parts(
        "temp", [2006, 2021], "0.1°", cells, [], grid_dataset="E-OBS"
    )
    assert lead.endswith("on the 0.1° E-OBS grid")
