"""Verify that historical forcing tracks climate and orography contents."""

import netCDF4

from blueearth_cst.model.identify_historical_forcing import forcing_store_content
from blueearth_cst.shared import snake_utils


def _write_netcdf(path, value, label, *, compressed=False):
    with netCDF4.Dataset(path, "w") as dataset:
        dataset.createDimension("x", 2)
        variable = dataset.createVariable("forcing", "f4", ("x",), zlib=compressed)
        variable[:] = [0, value]
        variable.units = "mm d-1"
        dataset.region_source = label


def test_store_content_tracks_values_and_orography(tmp_path):
    climate = tmp_path / "climate.nc"
    oro = tmp_path / "orography.nc"
    _write_netcdf(climate, 1, "initial")
    _write_netcdf(oro, 2, "initial")
    initial = forcing_store_content(climate, oro)

    _write_netcdf(climate, 1, "restamped", compressed=True)
    assert forcing_store_content(climate, oro) == initial

    _write_netcdf(climate, 3, "restamped")
    assert forcing_store_content(climate, oro)["climate"] != initial["climate"]

    _write_netcdf(oro, 4, "restamped")
    assert forcing_store_content(climate, oro)["orography"] != initial["orography"]
    assert set(forcing_store_content(climate)) == {"climate"}


def test_catalog_paths_stay_absolute_for_checkout_relative_data(tmp_path, monkeypatch):
    monkeypatch.setattr(snake_utils, "TOOLBOX_ROOT", tmp_path)
    monkeypatch.chdir(tmp_path)
    config = tmp_path / "config"
    config.mkdir()
    fixed = config / "fixed.yml"
    fixed.write_text('meta:\n  roots: ["P:/data", "/mnt/p/data"]\n', encoding="utf-8")
    relative = config / "relative.yml"
    relative.write_text("meta:\n  root: data\n", encoding="utf-8")

    assert snake_utils.checkout_relative_catalogs([fixed, relative]) == [
        "config/fixed.yml",
        str(relative),
    ]

    captured = tmp_path / "project" / "captured.yml"
    captured.parent.mkdir()
    captured.write_bytes(fixed.read_bytes())
    assert snake_utils.checkout_relative_catalogs(str(captured)) == str(captured)
