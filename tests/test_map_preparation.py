"""Numerical preparation survives display changes and rejects stale/corrupt fields."""

import hashlib
import os
from pathlib import Path
from types import SimpleNamespace

import hydromt  # noqa: F401 -- registers the raster accessor
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from blueearth_cst.climate_analysis.source_map_fields import SourceMapSpec
from blueearth_cst.shared import map_preparation as mp
from blueearth_cst.shared import map_reference as mr


def _qualified(versions=None):
    """A qualified map environment; ``versions`` overrides package versions."""
    versions = versions or {}
    return {
        "packages": {
            name: {"version": versions.get(name, "1.0"), "build": "fixture"}
            for name in (*mp.KEY_PACKAGES, "matplotlib-base")
        },
        "locks": [],
    }


def test_direct_diagnostics_keep_supplied_pet_and_masked_outside_domain(
    tmp_path, monkeypatch
):
    from blueearth_cst.climate_analysis.source_map_fields import (
        prepare_source_map_fields,
    )
    from blueearth_cst.shared.forcing_recipe import normalize_forcing_recipe

    monkeypatch.setattr(mp, "environment_identity", _qualified)
    raw = xr.Dataset(
        {
            name: (("time", "latitude", "longitude"), np.full((365, 2, 2), value))
            for name, value in (("precip", 2.0), ("temp", 20.0), ("pet", 7.0))
        },
        coords={
            # interval_end stamps of the days of 2001
            "time": pd.date_range("2001-01-02", periods=365),
            "latitude": [1.5, 1.0],
            "longitude": [2.0, 2.5],
        },
    )
    raw.temp.attrs["units"] = "degC"
    raw.pet.attrs["units"] = "mm/day"
    raw.pet.values[:, :, 1] = np.nan
    raw.raster.set_crs(4326)
    climate = tmp_path / "direct.nc"
    raw.to_netcdf(climate)
    cells = tmp_path / "basin_cells.csv"
    cells.write_text("latitude,longitude\n1.5,2.0\n1.0,2.0\n", encoding="utf-8")
    recipe = normalize_forcing_recipe(
        "era5", {"pet": {"mode": "direct", "source": "fixture_pet"}}
    )
    spec = SourceMapSpec(
        "era5", climate, cells, (), ("2001-01-01", "2001-12-31"), recipe=recipe
    )
    result = prepare_source_map_fields(spec, 1, mp.resolve_map_completeness())
    np.testing.assert_allclose(result.fields.pet.sel(longitude=2.0), 2555)
    assert result.fields.pet.sel(longitude=2.5).isnull().all()
    assert result.preparation_identity["forcing_recipe"] == recipe.to_dict()


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    from blueearth_cst.climate_analysis.prepare_source_map_fields import run

    monkeypatch.setattr(mp, "environment_identity", _qualified)
    monkeypatch.setattr(mr, "environment_identity", _qualified)
    climate = tmp_path / "chirps/extract_historical.nc"
    climate.parent.mkdir()
    raw = xr.Dataset(
        {"precip": (("time", "latitude", "longitude"), np.full((365, 2, 2), 2.0))},
        coords={
            # interval_end stamps of the days of 2001
            "time": pd.date_range("2001-01-02", "2002-01-01"),
            "latitude": [1.5, 1.0],
            "longitude": [2.0, 2.5],
        },
    )
    raw.precip.attrs["units"] = "mm/day"
    raw.raster.set_crs(4326)
    raw.to_netcdf(climate)
    cells = climate.parent / "basin_cells.csv"
    cells.write_text(
        "latitude,longitude\n1.5,2.0\n1.5,2.5\n1.0,2.0\n1.0,2.5\n", encoding="utf-8"
    )
    spec = SourceMapSpec("chirps", climate, cells, (), ("2001-01-01", "2001-12-31"))
    policy = mp.resolve_map_completeness()
    run(
        SimpleNamespace(
            params=SimpleNamespace(
                source_spec=mp.source_spec_dict(spec), m0=1, completeness=policy
            ),
            output=SimpleNamespace(fields=str(mp.source_fields_path(spec))),
        )
    )
    return spec, policy


@pytest.mark.parametrize(
    "changed",
    [
        "shared/map_reference.py",
        "plotting/prepared_maps.py",
        "climate_analysis/diagnostic_maps.py",
        "climate_analysis/plot_climate_source.py",
        "shared/climate_parity.py",
    ],
)
def test_code_edits_are_provenance_and_rerun_through_declared_inputs(
    prepared, monkeypatch, changed
):
    """Code bytes never gate a read; the rule's declared inputs recompute."""
    spec, policy = prepared
    before = mp.preparation_identity(spec, 1, policy)
    path = mp.source_fields_path(spec)
    saved = path.read_bytes()
    original = mp.code_digest
    changed_path = Path(__file__).resolve().parents[1] / "blueearth_cst" / changed

    def edited_digest(source):
        source = Path(source)
        if source.resolve() == changed_path:
            return hashlib.sha256(source.read_bytes() + b"\n# edit\n").hexdigest()
        return original(source)

    monkeypatch.setattr(mp, "code_digest", edited_digest)
    assert mp.preparation_identity(spec, 1, policy) == before
    fields, _ = mp.read_source_fields(spec, 1, policy)
    np.testing.assert_array_equal(fields.precip.values, np.full((2, 2), 730.0))
    assert path.read_bytes() == saved
    declared = mp.source_map_inputs(spec)["preparation_code"]
    for item in mp.PREPARATION_FILES:
        assert (mp._repo_root() / item).as_posix() in declared


def test_package_versions_key_fields_and_the_environment_is_recorded(
    prepared, monkeypatch
):
    spec, policy = prepared
    with xr.open_dataset(mp.source_fields_path(spec)) as opened:
        recorded = opened.attrs["map_preparation_provenance"]
    assert '"environment"' in recorded and '"code"' in recorded
    monkeypatch.setattr(
        mp, "environment_identity", lambda: _qualified({"matplotlib-base": "9.9"})
    )
    mp.read_source_fields(spec, 1, policy)
    monkeypatch.setattr(
        mp, "environment_identity", lambda: _qualified({"xarray": "9.9"})
    )
    with pytest.raises(ValueError, match="stale preparation"):
        mp.read_source_fields(spec, 1, policy)


def _write_catalog(path, root, *, temp_offset=-273.15, other_uri="chirps/{year}.nc"):
    driver = "  data_type: RasterDataset\n  driver: {name: raster_xarray}\n"
    path.write_text(
        f"meta:\n  root: {Path(root).as_posix()}\n"
        f"era5:\n{driver}  uri: meteo/era5.zarr\n"
        f"  data_adapter:\n    unit_add: {{temp: {temp_offset}}}\n"
        f"era5_orography:\n{driver}  uri: era5_orography.nc\n"
        f"chirps:\n{driver}  uri: {other_uri}\n",
        encoding="utf-8",
    )
    return path


@pytest.fixture
def catalog_spec(tmp_path, monkeypatch):
    """A temperature carrier whose catalog DEM is read through the catalog."""
    monkeypatch.setattr(mp, "environment_identity", _qualified)
    climate = tmp_path / "era5/extract_historical.nc"
    climate.parent.mkdir()
    raw = xr.Dataset(
        {
            name: (("time", "latitude", "longitude"), np.full((365, 2, 2), value))
            for name, value in (("precip", 2.0), ("temp", 20.0))
        },
        coords={
            # interval_end stamps of the days of 2001
            "time": pd.date_range("2001-01-02", periods=365),
            "latitude": [1.5, 1.0],
            "longitude": [2.0, 2.5],
        },
    )
    raw.raster.set_crs(4326)
    raw.to_netcdf(climate)
    cells = climate.parent / "basin_cells.csv"
    cells.write_text("latitude,longitude\n1.5,2.0\n", encoding="utf-8")
    data = tmp_path / "data_a"
    data.mkdir()
    dem = xr.Dataset(
        {"z": (("latitude", "longitude"), np.full((2, 2), 100.0))},
        coords={"latitude": [1.5, 1.0], "longitude": [2.0, 2.5]},
    )
    dem.raster.set_crs(4326)
    dem.to_netcdf(data / "era5_orography.nc")
    catalog = _write_catalog(tmp_path / "catalog.yml", data)

    def spec(catalogs=(catalog,)):
        return SourceMapSpec(
            "era5",
            climate,
            cells,
            catalogs,
            ("2001-01-01", "2001-12-31"),
            orography_inputs=mp.resolve_source_orography(catalogs),
        )

    return tmp_path, catalog, spec


def test_map_identity_keys_on_the_bindings_of_the_entries_read(catalog_spec):
    import shutil

    from blueearth_cst.experiment.catalog_identity import bindings_from_catalog_files

    tmp_path, catalog, spec = catalog_spec
    policy = mp.resolve_map_completeness()
    before = mp.preparation_identity(spec(), 1, policy)
    assert sorted(before["catalog_bindings"]) == ["era5", "era5_orography"]
    assert "catalogs" not in before

    # An entry preparation does not read is not a key.
    _write_catalog(catalog, tmp_path / "data_a", other_uri="other/{year}.nc")
    assert mp.preparation_identity(spec(), 1, policy) == before

    # A data-root move between identical files keeps the identity, although the
    # resolved locators (the historical store's binding) differ.
    shutil.copytree(tmp_path / "data_a", tmp_path / "data_b")
    moved = _write_catalog(tmp_path / "moved.yml", tmp_path / "data_b")
    assert mp.preparation_identity(spec((moved,)), 1, policy) == before
    assert bindings_from_catalog_files([moved], ["era5"]) != (
        bindings_from_catalog_files([catalog], ["era5"])
    )

    # A different file behind the same entry changes it.
    with xr.open_dataset(tmp_path / "data_b/era5_orography.nc") as opened:
        changed_dem = opened.load()
    (changed_dem.z + 1).to_dataset(name="z").to_netcdf(
        tmp_path / "data_b/era5_orography.nc"
    )
    assert mp.preparation_identity(spec((moved,)), 1, policy) != before

    # So does a changed binding of a read entry.
    _write_catalog(catalog, tmp_path / "data_a", temp_offset=-273.0)
    assert mp.preparation_identity(spec(), 1, policy) != before


@pytest.mark.parametrize("selected", ["chirps", None])
def test_display_reference_reuses_fields_without_scientific_execution(
    prepared, monkeypatch, selected
):
    from blueearth_cst.climate_analysis import source_map_fields

    spec, policy = prepared

    def refuse(*args, **kwargs):
        raise AssertionError("Display must consume sealed fields, not recompute them")

    monkeypatch.setattr(source_map_fields, "prepare_source_map_fields", refuse)
    target = mp.source_fields_path(spec)
    before = target.read_bytes()
    reference = mr.build_reference([spec], selected, 1, policy, {})
    mr.validate_reference(reference, [spec], selected, 1, policy, {})
    assert reference["identity"]["selected"] == selected
    assert reference["frame"]["selected_source"] == selected
    assert reference["variables"]["precip"]["finite_pool_count"] == 4
    np.testing.assert_array_equal(
        mp.read_source_fields(spec, 1, policy)[0].precip_valid_years, np.ones((2, 2))
    )
    assert target.read_bytes() == before


def test_code_identity_ignores_lock_file_line_endings(tmp_path):
    lock = tmp_path / "Manifest.toml"
    lock.write_bytes(b"version = 1\n")
    before = mp.code_digest(lock)
    lock.write_bytes(b"version = 1\r\n")
    assert mp.code_digest(lock) == before
    lock.write_bytes(b"version = 2\n")
    assert mp.code_digest(lock) != before


def test_changed_input_and_corrupt_payload_are_refused(prepared):
    spec, policy = prepared
    target = mp.source_fields_path(spec)
    with xr.open_dataset(target) as opened:
        corrupted = opened.load()
    corrupted.precip.values[0, 0] += 1
    corrupted.to_netcdf(target)
    with pytest.raises(ValueError, match="payload corruption"):
        mp.read_source_fields(spec, 1, policy)
    with xr.open_dataset(spec.climate_nc) as opened:
        changed = opened.load()
    changed.precip.values[0, 0, 0] += 1
    changed.to_netcdf(spec.climate_nc)
    with pytest.raises(ValueError, match="stale preparation"):
        mp.read_source_fields(spec, 1, policy)


def test_environment_checks_read_current_lock_bytes_with_reused_yaml(
    tmp_path, monkeypatch
):
    import yaml

    from blueearth_cst.shared import yaml_documents

    lock = tmp_path / "pixi.lock"
    data = (
        b"version: 7\nenvironments: {default: {packages: {win-64: [], linux-64: []}}}\n"
    )
    lock.write_bytes(data)
    stamp = lock.stat()
    monkeypatch.setattr(mp, "_repo_root", lambda: tmp_path)
    yaml_documents._parse.cache_clear()
    parsed = []
    safe_load = yaml.safe_load

    def counted(raw):
        parsed.append(raw)
        return safe_load(raw)

    monkeypatch.setattr(yaml, "safe_load", counted)
    try:
        for _ in range(2):
            # Only parsing is reused; environment qualification still runs.
            with pytest.raises(ValueError, match="inconsistent with Pixi lock"):
                mp.environment_identity()
        changed = data.replace(b"version: 7", b"version: 8")
        lock.write_bytes(changed)
        os.utime(lock, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        with pytest.raises(ValueError, match="requires Pixi lock schema 7"):
            mp.environment_identity()
        assert parsed == [data, changed]
    finally:
        yaml_documents._parse.cache_clear()
