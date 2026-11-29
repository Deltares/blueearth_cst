"""Observation files are read as given in every trial; grid mappings are not reused.

The same station, rain-gauge and discharge files serve two trials whose region
polygon or model grid differ. Station identity, units and time labels come from
the files unchanged. Native-cell sampling, basin membership, gauge snapping and
the ``wflow_id`` registry are recomputed from the current trial, never carried
over. Discharge columns are ``wflow_id`` values, so they stay valid only while
the current delineation assigns the same ids; a renumbering is refused rather
than re-keyed.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from shapely.geometry import LineString, Point, box

from blueearth_cst.climate_analysis.location_comparison import evaluate
from blueearth_cst.climate_analysis.rain_gauges import parse_rain_gauges
from blueearth_cst.model.historical_comparison import read_observations
from blueearth_cst.model.observation_validation import (
    validate_observation_station_ids,
)
from blueearth_cst.shared.provenance import file_sha256
from blueearth_cst.spatial import products as products_module
from tests.test_spatial_products import (
    _config,
    _FakeCatalog,
    _source_dataset,
    _units_kwargs,
)

AXIS = pd.date_range("2000-01-02", "2001-01-01")


def _gauge_files(root: Path) -> dict:
    """Stations with leading-zero IDs and interval-start daily precipitation."""
    root.mkdir()
    stations = root / "stations.csv"
    stations.write_text("id,name,x,y\n001,Valley,0.2,0.2\n002,Hill,1.2,1.2\n")
    days = pd.date_range("2000-01-01", "2000-12-31")
    precip = root / "precip.csv"
    pd.DataFrame(
        {"001": np.arange(len(days)) * 0.1, "002": np.arange(len(days)) * 0.3},
        index=pd.Index(days.strftime("%Y-%m-%d"), name="time"),
    ).to_csv(precip)
    return parse_rain_gauges(
        {
            "stations_path": str(stations),
            "precip_path": str(precip),
            "time_label": "interval_start",
        }
    )


def _gauge_trial(
    root: Path, gauges: dict, region: tuple, lats, lons, out: Path | None = None
) -> Path:
    """One trial: its own region, spatial location and native store grid.

    ``out`` is the comparison root, ``root / "comparison"`` unless given.
    """
    root.mkdir()
    for name, columns in (("region", {}), ("subbasins", {"subbasin_id": [101]})):
        gpd.GeoDataFrame(columns, geometry=[box(*region)], crs=4326).to_file(
            root / f"{name}.geojson"
        )
    gpd.GeoDataFrame(
        {
            "wflow_id": [1010],
            "station_name": ["Outlet"],
            "location_id": [1],
            "location_code": ["B001-S01-L01"],
            "location_role": ["automatic_outlet"],
            "subbasin_id": [101],
            "original_x": [-0.4],
            "original_y": [-0.4],
        },
        geometry=[Point(-0.4, -0.4)],
        crs=4326,
    ).to_file(root / "locations.geojson")
    store = xr.Dataset(
        {"precip": (("time", "latitude", "longitude"), np.ones((len(AXIS), 4, 4)))},
        coords={"time": AXIS, "latitude": lats, "longitude": lons},
    )
    store.precip.attrs["units"] = "mm/day"
    store.raster.set_crs(4326)
    store.to_netcdf(root / "era5.nc")
    out = out or root / "comparison"
    evaluate(
        out,
        {"era5": str(root / "era5.nc")},
        str(root / "locations.geojson"),
        str(root / "subbasins.geojson"),
        str(root / "region.geojson"),
        {"start": 2000, "end": 2000},
        {"start": 2000, "end": 2000},
        1,
        gauges,
    )
    return out


def test_rain_gauges_are_read_as_given_while_native_cells_follow_each_trial(
    tmp_path,
):
    gauges = _gauge_files(tmp_path / "shared_observations")
    observation_files = [Path(gauges[key]) for key in ("stations_path", "precip_path")]
    before = {path: path.read_bytes() for path in observation_files}
    # Trial B: a smaller region inside A's basin and a finer store grid.
    domains = {
        "a": ((-1, -1, 4, 4), [2.0, 1.0, 0.0, -1.0], [-1.0, 0.0, 1.0, 2.0]),
        "b": ((-1, -1, 1, 1), [0.75, 0.25, -0.25, -0.75], [-0.75, -0.25, 0.25, 0.75]),
    }
    trials = {
        name: _gauge_trial(tmp_path / name, gauges, *domain)
        for name, domain in domains.items()
    }
    assert {path: path.read_bytes() for path in observation_files} == before

    expected = (
        pd.read_csv(gauges["precip_path"], dtype={"time": str}).set_index("time")["001"]
    ).to_numpy()
    observed, cells, excluded = {}, {}, {}
    for name, root in trials.items():
        registry = pd.read_csv(
            root / "locations.csv", dtype={"gauge_id": str}, keep_default_na=False
        ).set_index("id")
        # Literal station IDs, leading zeros included.
        assert registry.loc["station_001", "gauge_id"] == "001"
        assert registry.loc["station_002", "gauge_id"] == "002"
        with xr.open_dataset(root / "_engine/locations/daily.nc") as daily:
            assert daily.precip.attrs == {
                "units": "mm/day",
                "time_label": "interval_end",
            }
            observed[name] = daily.precip.sel(
                location="station_001", source="observed"
            ).to_series()
        record = json.loads((root / "_engine/locations/evaluation.json").read_text())
        assert record["gauges"]["time_label"] == "interval_start"
        assert {
            Path(path): digest
            for path, digest in record["input_sha256"].items()
            if Path(path) in before
        } == {path: file_sha256(path) for path in observation_files}
        table = pd.read_csv(root / "tables/locations/native_cells.csv")
        cells[name] = tuple(
            table.loc[table.location_id == "station_001", ["cell_x", "cell_y"]].iloc[0]
        )
        exclusions = pd.read_csv(root / "_engine/locations/exclusions.csv")
        excluded[name] = set(exclusions.loc[exclusions.id == "station_002", "reason"])

    # Interval-start labels move to the interval end identically in both trials,
    # with the file's values in millimetres per day unchanged.
    for series in observed.values():
        assert series.index.equals(AXIS)
        np.testing.assert_array_equal(series.to_numpy(), expected)
    # The containing native cell and basin membership follow each trial.
    assert cells == {"a": (0.0, 0.0), "b": (0.25, 0.25)}
    assert excluded == {"a": set(), "b": {"outside_basin"}}

    # One project before and after the region change: rerunning A's comparison
    # root with B's region and grid leaves exactly what a fresh B run writes.
    _gauge_trial(tmp_path / "a_after", gauges, *domains["b"], out=trials["a"])

    def products(root: Path) -> dict:
        files = [
            root / "locations.csv",
            root / "_engine/locations/exclusions.csv",
            *(root / "tables/locations").glob("*.csv"),
        ]
        return {path.relative_to(root): path.read_bytes() for path in files}

    assert products(trials["a"]) == products(trials["b"])
    with (
        xr.open_dataset(trials["a"] / "_engine/locations/daily.nc") as after,
        xr.open_dataset(trials["b"] / "_engine/locations/daily.nc") as fresh,
    ):
        xr.testing.assert_identical(after, fresh)


def _delineate(gauge_points: Path, source, region_box, resolution, monkeypatch):
    region = gpd.GeoDataFrame(
        {"basin_name": ["synthetic"]}, geometry=[box(*region_box)], crs=3857
    )
    rivers = gpd.GeoDataFrame(
        {"river_name": ["synthetic"]},
        geometry=[LineString([(0, 6000), (6000, 0)])],
        crs=3857,
    )
    monkeypatch.setattr(products_module, "_region_geometry", lambda *_: region)
    config = dataclasses.replace(
        _config(),
        gauge_points_path=str(gauge_points),
        resolution=resolution,
        gauge_snap_tolerance_m=3000,
    )
    units = products_module.prepare_spatial_units(
        _FakeCatalog(source, rivers), "region.geojson", **_units_kwargs(config)
    )
    units.maps.close()
    return units.location_registry


def _finer_source() -> xr.Dataset:
    """The same 6 km square at 500 m: another model grid for one basin."""
    coarse, _ = _source_dataset(12)
    fine = coarse.assign_coords(x=np.arange(250, 6000, 500), y=np.arange(5750, 0, -500))
    fine["uparea"] = fine["uparea"] / 4  # 0.25 km2 cells
    fine.raster.set_crs(3857)
    return fine


def test_discharge_is_read_as_given_while_snapping_and_wflow_ids_are_recomputed(
    tmp_path, monkeypatch
):
    station = gpd.GeoDataFrame(
        geometry=gpd.points_from_xy([2500.0], [2500.0]), crs=3857
    ).to_crs(4326)
    gauge_points = tmp_path / "gauge_points.csv"
    pd.DataFrame(
        {
            "station_name": ["Mid"],
            "x": station.geometry.x,
            "y": station.geometry.y,
            "location_role": ["observation"],
        }
    ).to_csv(gauge_points, index=False)
    coarse, _ = _source_dataset()
    registries = {
        "coarse": _delineate(
            gauge_points, coarse, (0, 0, 6000, 6000), 1000, monkeypatch
        ),
        "fine": _delineate(
            gauge_points, _finer_source(), (0, 0, 6000, 6000), 500, monkeypatch
        ),
        "smaller_region": _delineate(
            gauge_points, coarse, (0, 0, 6000, 5000), 1000, monkeypatch
        ),
    }
    mid = {
        name: registry.set_index("station_name").loc["Mid"]
        for name, registry in registries.items()
    }
    for row in mid.values():
        assert row.location_role == "observation"
        assert (row.original_x, row.original_y) == pytest.approx(
            (station.geometry.x.iloc[0], station.geometry.y.iloc[0]), abs=1e-12
        )
    # Snapping is recomputed on each trial's grid.
    assert (mid["coarse"].snapped_row, mid["coarse"].snapped_col) != (
        mid["fine"].snapped_row,
        mid["fine"].snapped_col,
    )

    wflow_id = int(mid["coarse"].wflow_id)
    assert int(mid["fine"].wflow_id) == wflow_id
    observed = tmp_path / "observed_discharge.csv"
    observed.write_text(
        f"time;{wflow_id}\n2000-01-01;1.25\n2000-01-02;0.5\n2000-01-03;3.75\n",
        encoding="utf-8",
    )
    before = observed.read_bytes()
    series = {}
    for name in ("coarse", "fine"):
        path = tmp_path / f"{name}_registry.csv"
        registries[name].to_csv(path, index=False)
        registry = validate_observation_station_ids(observed, path)
        series[name] = read_observations(
            observed, set(registry.wflow_id.astype(int).astype(str))
        )
    # Station columns and m3/s values exactly as written, in both trials.
    for frame in series.values():
        assert list(frame.columns) == [str(wflow_id)]
        assert frame[str(wflow_id)].tolist() == [1.25, 0.5, 3.75]
    pd.testing.assert_frame_equal(series["coarse"], series["fine"])

    # The smaller region renumbers the station; the file is refused, not re-keyed.
    renumbered = int(mid["smaller_region"].wflow_id)
    assert renumbered != wflow_id, "fixture no longer renumbers the station"
    path = tmp_path / "smaller_region_registry.csv"
    registries["smaller_region"].to_csv(path, index=False)
    with pytest.raises(
        ValueError, match=rf"missing=\[{renumbered}\].*unexpected=\[{wflow_id}\]"
    ):
        validate_observation_station_ids(observed, path)
    assert observed.read_bytes() == before
