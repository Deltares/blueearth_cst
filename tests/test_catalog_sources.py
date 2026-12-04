"""Historical precipitation from a project-catalog entry (catalog source).

A radar-like daily precipitation product is written here, not by a toolbox
writer, and added to the project catalog under its own name. The entry
declares ``metadata.time_label: interval_end`` and supplies ``precip`` in
mm/day after its adapter; the store job extracts it through the recipe route
with ERA5 companions, admits it by the canonical daily contract and labels
the record external. Each broken feature fails a named check.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import hydromt
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from blueearth_cst.shared import data_reuse
from blueearth_cst.shared.config_composition import catalog_sources
from blueearth_cst.shared.forcing_recipe import (
    is_default_extraction,
    normalize_forcing_recipe,
    resolve_climate_forcing,
)
from tests.test_historical_footprints import TIME, build_sources
from tests.test_historical_store_job import LARGE, SMALL, _job, _run

ENTRY = "radar_qpe"


def radar(path: Path, *, time=TIME, units="mm/day", west=9.0, name="rain", extra=None):
    """Daily radar-like precipitation on a 0.02 degree grid, labelled by ``units``."""
    res = 0.02
    # Offset so no region box edge of the shared fixtures falls on a centre.
    lon = np.arange(west + 0.007, west + 3.0, res)
    lat = np.arange(51.993, 49.0, -res)
    rng = np.random.default_rng(7)
    values = rng.gamma(0.8, 4.0, (time.size, lat.size, lon.size)).astype("float32")
    fields = {name: (("time", "lat", "lon"), values, {"units": units})}
    if extra is not None:
        fields[extra] = (("time", "lat", "lon"), values, {"units": "1"})
    xr.Dataset(fields, coords={"time": time, "lat": lat, "lon": lon}).to_netcdf(path)
    return values


def with_entry(
    catalog: Path, root: Path, *, adapter=None, metadata=None, name="project_catalog"
) -> Path:
    """The toolbox-style test catalog plus the user's radar entry."""
    metadata = {"crs": 4326, "time_label": "interval_end"} | (metadata or {})
    entry = {
        "data_type": "RasterDataset",
        "driver": {"name": "raster_xarray"},
        "uri": (root / "radar.nc").as_posix(),
        "metadata": metadata,
        "data_adapter": adapter or {"rename": {"rain": "precip"}},
    }
    import yaml

    path = root / f"{name}.yml"
    text = catalog.read_text(encoding="utf-8")
    path.write_text(text + yaml.safe_dump({ENTRY: entry}), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def catalog(tmp_path_factory):
    return build_sources(tmp_path_factory.mktemp("sources"))


@pytest.fixture
def reads(monkeypatch):
    calls = []
    original = hydromt.DataCatalog.get_rasterdataset

    def counted(self, data_like, *args, **kwargs):
        calls.append(data_like)
        return original(self, data_like, *args, **kwargs)

    monkeypatch.setattr(hydromt.DataCatalog, "get_rasterdataset", counted)
    return calls


def _radar_job(project, catalog, bbox=SMALL, **kwargs):
    return _job(project, catalog, bbox, clim_source=ENTRY, **kwargs)


def test_a_declared_entry_is_admitted_by_composition_only(tmp_path, catalog):
    radar(tmp_path / "radar.nc")
    declared = with_entry(catalog, tmp_path)
    undeclared = with_entry(
        catalog, tmp_path, metadata={"time_label": None}, name="undeclared"
    )

    assert ENTRY in catalog_sources([declared.as_posix()])
    assert ENTRY not in catalog_sources([undeclared.as_posix(), "deltares_data"])
    # Built-in names never become catalog sources, whatever their metadata.
    assert "era5" not in catalog_sources([declared.as_posix()])
    climate = {"sources": [ENTRY, "era5"], "forcing": {"precip_source": ENTRY}}
    resolved, recipe = resolve_climate_forcing(
        climate, required=True, catalog_sources={ENTRY}
    )
    assert resolved["selected"] == ENTRY and recipe.is_mixed
    assert not is_default_extraction(recipe)
    assert is_default_extraction(normalize_forcing_recipe("chirps"))
    with pytest.raises(ValueError, match="unsupported climate dataset 'radar_qpe'"):
        resolve_climate_forcing(climate, required=True, catalog_sources=set())


def test_catalog_comparison_extracts_native_precipitation_only(
    tmp_path, catalog, reads
):
    radar(tmp_path / "radar.nc")
    project_catalog = with_entry(catalog, tmp_path)
    job = _radar_job(tmp_path / "trial" / "outputs", project_catalog)
    job.params.forcing_required = False
    del job.output.oro_nc
    store = _run(job)

    assert reads == [ENTRY]
    assert not (store / "orography.nc").exists()
    with xr.open_dataset(store / "extract_historical.nc") as data:
        assert set(data.data_vars) - {"spatial_ref"} == {"precip"}
        assert data.precip.attrs["units"] == "mm/day"
        source = xr.open_dataset(tmp_path / "radar.nc")
        expected = source.rain.sel(time=data.time).sel(
            lat=data.latitude, lon=data.longitude, method="nearest"
        )
        np.testing.assert_allclose(data.precip.values, expected.values)
        source.close()


@pytest.mark.parametrize("pet_mode", ["computed", "direct"])
def test_catalog_temperature_and_pet_share_daily_admission_and_reuse(
    tmp_path, catalog, reads, pet_mode
):
    import yaml

    document = yaml.safe_load(catalog.read_text(encoding="utf-8"))
    temp_name = "regional_weather"
    temp_file = tmp_path / "regional_weather.nc"
    with xr.open_dataset(catalog.parent / "era5.nc") as weather:
        weather = weather.assign(temp=xr.full_like(weather.temp, 12.0))
        weather.to_netcdf(temp_file)
    document[temp_name] = {**document["era5"], "uri": temp_file.as_posix()}
    project_catalog = tmp_path / "project.yml"
    project_catalog.write_text(yaml.safe_dump(document), encoding="utf-8")
    forcing = {
        "temp_pet_source": temp_name,
        "orography_source": "era5_orography",
        "temp_correction": False,
    }
    external = [temp_name]
    if pet_mode == "direct":
        forcing["pet"] = {"mode": "direct", "source": "pet_source"}
        external.insert(0, "pet_source")
    first = tmp_path / "first" / "outputs"
    store = _run(_job(first, project_catalog, LARGE, forcing=forcing))
    with xr.open_dataset(store / "extract_historical.nc") as data:
        np.testing.assert_allclose(data.temp, 12.0)
        if pet_mode == "direct":
            with xr.open_dataset(catalog.parent / "pet.nc") as pet:
                expected = pet.pet.sel(time=data.time).sel(
                    latitude=data.latitude, longitude=data.longitude, method="nearest"
                )
                np.testing.assert_allclose(data.pet, expected)
    record = json.loads((store / data_reuse.RECORD_RELPATH).read_text())
    assert record["external"] == {"catalog_sources": external}
    assert all(record["bindings"][source]["external_files"] for source in external)

    reads.clear()
    _run(
        _job(
            tmp_path / "same" / "outputs",
            project_catalog,
            SMALL,
            forcing=forcing,
            reuse_from=[first],
        )
    )
    assert reads == []
    stat = temp_file.stat()
    os.utime(temp_file, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    _run(
        _job(
            tmp_path / "edited" / "outputs",
            project_catalog,
            SMALL,
            forcing=forcing,
            reuse_from=[first],
        )
    )
    assert temp_name in reads


def test_the_entry_is_extracted_with_companions_and_recorded_external(
    tmp_path, catalog, reads
):
    values = radar(tmp_path / "radar.nc")
    project_catalog = with_entry(catalog, tmp_path)

    store = _run(_radar_job(tmp_path / "trial" / "outputs", project_catalog))

    assert ENTRY in reads and "era5" in reads
    with xr.open_dataset(store / "extract_historical.nc") as ds:
        assert set(ds.data_vars) >= {"precip", "temp", "kin", "kout"}
        assert ds.precip.attrs["units"] == "mm/day"
        # Precipitation keeps the entry's own grid and values.
        assert np.isclose(float(np.diff(ds.longitude.values).mean()), 0.02)
        source = xr.open_dataset(tmp_path / "radar.nc")
        # The store holds the stamps of the window's days (each one day later).
        expected = source.rain.sel(time=ds.time).sel(
            lat=ds.latitude, lon=ds.longitude, method="nearest"
        )
        np.testing.assert_allclose(ds.precip.values, expected.values, rtol=1e-6)
        source.close()
        profiles = json.loads(ds.attrs["forcing_unit_profiles"])
    assert profiles["precipitation"] == {
        "source": ENTRY,
        "variables": ["precip"],
        "profile": "canonical-daily/1",
    }
    assert (store / "orography.nc").is_file()
    record = json.loads((store / data_reuse.RECORD_RELPATH).read_text())
    assert record["external"] == {"catalog_sources": [ENTRY]}
    assert record["method"]["producer"] == "historical-extraction"
    (signature,) = record["bindings"][ENTRY]["external_files"]
    assert signature["size_bytes"] == (tmp_path / "radar.nc").stat().st_size
    del values


def test_a_changed_entry_file_or_adapter_is_not_reused(tmp_path, catalog, reads):
    radar(tmp_path / "radar.nc")
    project_catalog = with_entry(catalog, tmp_path)
    first = tmp_path / "first" / "outputs"
    _run(_radar_job(first, project_catalog, LARGE))

    reads.clear()
    _run(_radar_job(tmp_path / "same" / "outputs", project_catalog, reuse_from=[first]))
    assert reads == [], "an unchanged entry is served by the covering store"

    # Edited in place: the same locator, a newer file.
    stat = (tmp_path / "radar.nc").stat()
    os.utime(tmp_path / "radar.nc", ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    reads.clear()
    _run(
        _radar_job(tmp_path / "edited" / "outputs", project_catalog, reuse_from=[first])
    )
    assert ENTRY in reads

    scaled = with_entry(
        catalog,
        tmp_path,
        adapter={"rename": {"rain": "precip"}, "unit_mult": {"precip": 1.0}},
    )
    reads.clear()
    _run(_radar_job(tmp_path / "adapter" / "outputs", scaled, reuse_from=[first]))
    assert ENTRY in reads


@pytest.mark.parametrize(
    ("change", "check"),
    [
        # Two fields, neither of them precipitation. (HydroMT names a lone
        # field after the requested variable, so one field cannot be missing.)
        ({"name": "rr", "extra": "quality"}, "variables not found"),
        ({"units": "mm/h"}, "UnverifiedForcingUnits: radar_qpe.precip requires mm/day"),
        (
            {"adapter": {"rename": {"rain": "precip"}, "unit_mult": {"precip": 24}}},
            "UnverifiedForcingUnits: radar_qpe has unreviewed unit_mult",
        ),
        (
            {"time": pd.date_range("2000-01-01", "2000-01-12", freq="12h")},
            "expected unique, contiguous daily midnight dates",
        ),
        ({"west": 20.0}, "No data left after bbox clipping"),
    ],
    ids=[
        "missing-variable",
        "wrong-units",
        "unreviewed-arithmetic",
        "sub-daily",
        "outside-extent",
    ],
)
def test_a_broken_entry_fails_a_named_check(tmp_path, catalog, change, check):
    adapter = change.pop("adapter", None)
    radar(tmp_path / "radar.nc", **change)
    project_catalog = with_entry(catalog, tmp_path, adapter=adapter)

    with pytest.raises(Exception, match=check):
        _run(_radar_job(tmp_path / "trial" / "outputs", project_catalog))


def test_a_short_entry_fails_the_forcing_record_floor(tmp_path, catalog, monkeypatch):
    """A short product is narrowed like any source and then meets the floor."""
    from blueearth_cst.shared import climate_window

    # Ten days stand in for the forcing floor: the full fixture holds twelve.
    monkeypatch.setattr(
        climate_window,
        "meets_min_historical_years",
        lambda start, end: (end - start).days >= 10,
    )
    full_data, short_data = tmp_path / "full_data", tmp_path / "short_data"
    for folder in (full_data, short_data):
        folder.mkdir()
    radar(full_data / "radar.nc")
    full = _radar_job(tmp_path / "full" / "outputs", with_entry(catalog, full_data))
    full.params.enforce_min_years = True
    _run(full)

    radar(short_data / "radar.nc", time=pd.date_range("2000-01-01", "2000-01-06"))
    short = _radar_job(tmp_path / "short" / "outputs", with_entry(catalog, short_data))
    short.params.enforce_min_years = True
    with pytest.raises(ValueError, match="forcing requirement"):
        _run(short)
