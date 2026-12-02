"""Nested boxes: a store sliced from a larger extraction equals a fresh one.

Every extraction route is run for real through HydroMT against small
synthetic sources whose grids carry the production coordinate precision
(CHIRPS: float64 axes with a float32-sized origin offset; ERA5: exact
quarter-degree axes) and a DEM with a gradient across every box edge. The
larger extraction is sliced to the smaller request's output cells with
``write_reused_store`` and must equal a fresh extraction of the smaller box in
coordinates, missingness, every field, attributes and the orography sidecar.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import geopandas as gpd
import hydromt  # noqa: F401 -- registers the raster accessor
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from shapely.geometry import box

from blueearth_cst.climate_analysis.extract_historical_climate import (
    BUFFER_CELLS,
    _target_grid_dem,
    prep_historical_climate,
    write_reused_store,
)
from blueearth_cst.experiment.content_identity import netcdf_content_sha256
from blueearth_cst.shared.data_reuse import output_cell_slices
from blueearth_cst.shared.forcing_sources import EOBS_ADAPTER_RENAMES, EOBS_VERSION
from blueearth_cst.shared.provenance import file_sha256

START, END = "2000-01-01T00:00:00", "2000-01-12T00:00:00"
SMALL = (10.23, 50.31, 10.58, 50.57)
LARGE = (9.61, 49.83, 11.27, 51.18)
# Source stamps through the day after END: a stamp ends its day
# (`interval_end`), so 2000-01-13 carries the window's last day.
TIME = pd.date_range("2000-01-01", "2000-01-13", freq="D")
UNITS = {
    "precip": "mm/day",
    "temp": "degC",
    "temp_min": "degC",
    "temp_max": "degC",
    "press_msl": "hPa",
    "kin": "W/m2",
    "kout": "W/m2",
    "pet": "mm/day",
}
BASE = {
    "precip": 3.0,
    "temp": 10.0,
    "temp_min": 5.0,
    "temp_max": 15.0,
    "press_msl": 1010.0,
    "kin": 150.0,
    "kout": 300.0,
    "pet": 2.0,
}


def _axes(res, west, east, south, north, *, offset=0.0, dtype="float64"):
    lon = (np.arange(west + res / 2, east, res) + offset).astype(dtype)
    lat = (np.arange(north - res / 2, south, -res) + offset).astype(dtype)
    return lat, lon


def _field_dataset(lat, lon, names, seed, *, time=TIME, rename=None):
    rng = np.random.default_rng(seed)
    data = {}
    for name in names:
        values = BASE[name] + rng.random((time.size, lat.size, lon.size))
        label = (rename or {}).get(name, name)
        data[label] = (
            ("time", "latitude", "longitude"),
            values.astype("float32"),
            {"units": UNITS[name]},
        )
    return xr.Dataset(data, coords={"time": time, "latitude": lat, "longitude": lon})


def _write(ds, path: Path) -> str:
    ds.to_netcdf(path)
    return path.name


def build_sources(root: Path) -> Path:
    """Write synthetic sources for every extraction route; return the catalog."""
    era5_lat, era5_lon = _axes(0.25, 7, 14, 47, 54, dtype="float32")
    chirps_lat, chirps_lon = _axes(0.05, 8, 13, 48, 53, offset=4.3e-7)
    eobs_lat, eobs_lon = _axes(0.1, 8, 13, 48, 53)
    pet_lat, pet_lon = _axes(0.1, 8.02, 13.02, 48.02, 53.02)
    dem_lat, dem_lon = _axes(1 / 120, 8, 13, 48, 53)
    names7 = ("precip", "temp", "temp_min", "temp_max", "press_msl", "kin", "kout")
    _write(_field_dataset(era5_lat, era5_lon, names7, 1), root / "era5.nc")
    _write(_field_dataset(chirps_lat, chirps_lon, ("precip",), 2), root / "chirps.nc")
    _write(_field_dataset(pet_lat, pet_lon, ("pet",), 3), root / "pet.nc")
    native = {name: key for key, name in EOBS_ADAPTER_RENAMES.items()}
    eobs = _field_dataset(
        eobs_lat, eobs_lon, tuple(native), 4, time=TIME - pd.Timedelta(days=1)
    )
    eobs = eobs.rename(native)
    eobs["rr"].attrs["units"] = "mm"
    for name in ("tg", "tn", "tx"):
        eobs[name].attrs["units"] = "Celsius"
    _write(eobs, root / "eobs.nc")
    lon_grid, lat_grid = np.meshgrid(era5_lon, era5_lat)
    xr.Dataset(
        {"elevtn": (("latitude", "longitude"), (50 * lat_grid).astype("float32"))},
        coords={"latitude": era5_lat, "longitude": era5_lon},
    ).to_netcdf(root / "era5_orography.nc")
    lon_grid, lat_grid = np.meshgrid(dem_lon, dem_lat)
    dem = 200 + 900 * (lat_grid - 48) + 400 * np.sin(9 * lon_grid)
    xr.Dataset(
        {"elevtn": (("latitude", "longitude"), dem.astype("float32"))},
        coords={"latitude": dem_lat, "longitude": dem_lon},
    ).to_netcdf(root / "merit_hydro_ihu.nc")

    canonical = "    crs: 4326\n    time_label: interval_end\n"
    driver = "  driver: {name: raster_xarray}\n"

    def entry(name, uri, metadata=canonical, extra=""):
        return (
            f"{name}:\n  data_type: RasterDataset\n{driver}  uri: {uri}\n"
            f"  metadata:\n{metadata}{extra}"
        )

    renames = "".join(f"      {k}: {v}\n" for k, v in EOBS_ADAPTER_RENAMES.items())
    catalog = root / "catalog.yml"
    catalog.write_text(
        f"meta:\n  root: {root.as_posix()}\n"
        + entry("era5", "era5.nc")
        + entry("chirps", "chirps.nc")
        + entry("pet_source", "pet.nc")
        + entry("era5_orography", "era5_orography.nc", "    crs: 4326\n")
        + entry(
            "merit_hydro_ihu",
            "merit_hydro_ihu.nc",
            "    crs: 4326\n    nodata: -9999\n",
        )
        + entry(
            "eobs",
            "eobs.nc",
            f"    crs: 4326\n    source_version: {EOBS_VERSION}\n",
            "  data_adapter:\n    rename:\n"
            f"{renames}    unit_add:\n      time: 86400\n",
        ),
        encoding="utf-8",
    )
    return catalog


@pytest.fixture(scope="module")
def sources(tmp_path_factory):
    """A catalog of synthetic sources for every extraction route."""
    return build_sources(tmp_path_factory.mktemp("sources"))


def _region(tmp_path: Path, name: str, bbox) -> Path:
    path = tmp_path / f"{name}.geojson"
    gpd.GeoDataFrame(geometry=[box(*bbox)], crs=4326).to_file(path)
    return path


def _extract_default(catalog, region_file, store, clim_source, forcing):
    region = gpd.read_file(region_file)
    store.mkdir(parents=True)
    prep_historical_climate(
        region_fn=None,
        fn_out=store / "extract_historical.nc",
        data_libs=str(catalog),
        clim_source=clim_source,
        starttime=START,
        endtime=END,
        bbox=tuple(region.total_bounds),
        oro_out=store / "orography.nc",
        hydrography="merit_hydro_ihu",
        region_sha256=file_sha256(region_file),
        region_source=region_file,
        enforce_min_years=False,
        forcing=forcing,
        required_domain=region,
    )


def _extract_eobs(catalog, region_file, store, clim_source, forcing):
    from blueearth_cst.climate_analysis.extract_eobs_store import extract_eobs_store

    store.mkdir(parents=True)
    extract_eobs_store(
        SimpleNamespace(
            params=SimpleNamespace(
                clim_source=clim_source,
                forcing=forcing,
                starttime=START,
                endtime=END,
                hydrography="merit_hydro_ihu",
                enforce_min_years=False,
            ),
            input=SimpleNamespace(
                region_geojson=str(region_file), catalog=str(catalog)
            ),
        ),
        gpd.read_file(region_file),
        store / "extract_historical.nc",
        store / "orography.nc",
    )


ROUTES = {
    "native-era5": (_extract_default, "era5", None, False),
    "default-chirps": (_extract_default, "chirps", None, True),
    "direct-pet": (
        _extract_default,
        "era5",
        {"pet": {"mode": "direct", "source": "pet_source"}},
        False,
    ),
    "native-eobs": (
        _extract_eobs,
        "eobs",
        {
            "temp_pet_source": "eobs",
            "orography_source": "eobs_orography",
            "pet": {"mode": "computed", "method": "makkink"},
        },
        False,
    ),
    "mixed-eobs-rain": (_extract_eobs, "eobs", None, True),
}


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_a_slice_of_a_larger_store_equals_a_fresh_smaller_extraction(
    route, sources, tmp_path
):
    extract, clim_source, forcing, has_sidecar = ROUTES[route]
    small_region = _region(tmp_path, "small", SMALL)
    large_region = _region(tmp_path, "large", LARGE)
    large, fresh, sliced = (tmp_path / name / "store" for name in ("l", "f", "s"))
    extract(sources, large_region, large, clim_source, forcing)
    extract(sources, small_region, fresh, clim_source, forcing)

    with xr.open_dataset(large / "extract_historical.nc") as stored:
        rows, columns, reason = output_cell_slices(stored, SMALL, BUFFER_CELLS)
        assert reason is None
        assert stored.sizes["latitude"] > rows.stop - rows.start
    sliced.mkdir(parents=True)
    write_reused_store(
        large,
        sliced / "extract_historical.nc",
        starttime=START,
        endtime=END,
        clim_source=clim_source,
        bbox=tuple(gpd.read_file(small_region).total_bounds),
        region_sha256=file_sha256(small_region),
        region_source=small_region,
        cells=(rows, columns),
        oro_out=sliced / "orography.nc" if has_sidecar else None,
        enforce_min_years=False,
    )

    with (
        xr.open_dataset(sliced / "extract_historical.nc") as got,
        xr.open_dataset(fresh / "extract_historical.nc") as want,
    ):
        xr.testing.assert_identical(got.load(), want.load())
    assert netcdf_content_sha256(
        sliced / "extract_historical.nc"
    ) == netcdf_content_sha256(fresh / "extract_historical.nc")
    if has_sidecar:
        with (
            xr.open_dataset(sliced / "orography.nc") as got,
            xr.open_dataset(fresh / "orography.nc") as want,
        ):
            xr.testing.assert_identical(got.load(), want.load())


def _grid(lat, lon):
    ds = xr.Dataset(coords={"latitude": lat, "longitude": lon})
    ds["v"] = (("latitude", "longitude"), np.zeros((lat.size, lon.size)))
    ds.raster.set_crs(4326)
    return ds


def test_output_cells_match_hydromts_clip_on_the_source_grid():
    """Stored float32 axes select the cells the float64 source read kept."""
    lat, lon = _axes(0.05, 8, 13, 48, 53, offset=4.3e-7)
    source = _grid(lat, lon)
    rng = np.random.default_rng(11)
    checked = 0
    for _ in range(300):
        west, south = rng.uniform(9, 11.5), rng.uniform(49, 51.5)
        small = (
            west,
            south,
            west + rng.uniform(0.01, 0.5),
            south + rng.uniform(0.01, 0.5),
        )
        wide = source.raster.clip_bbox(
            (small[0] - 0.4, small[1] - 0.4, small[2] + 0.4, small[3] + 0.4),
            buffer=BUFFER_CELLS,
        )
        stored = _grid(
            wide.latitude.values.astype("float32"),
            wide.longitude.values.astype("float32"),
        )
        rows, columns, reason = output_cell_slices(stored, small, BUFFER_CELLS)
        if reason is not None:
            continue
        fresh = source.raster.clip_bbox(small, buffer=BUFFER_CELLS)
        picked = stored.isel(latitude=rows, longitude=columns)
        np.testing.assert_array_equal(
            picked.latitude.values, fresh.latitude.values.astype("float32")
        )
        np.testing.assert_array_equal(
            picked.longitude.values, fresh.longitude.values.astype("float32")
        )
        checked += 1
    assert checked > 250


def test_output_cells_refuse_a_box_beyond_the_store_or_on_a_cell_centre():
    lat, lon = _axes(0.25, 9, 11, 50, 52, dtype="float32")
    stored = _grid(lat, lon)
    assert output_cell_slices(stored, (9.3, 50.3, 10.7, 51.7), 1)[2] is None
    assert output_cell_slices(stored, (9.1, 50.3, 10.7, 51.7), 1)[2] == (
        "does not hold the output cells"
    )
    # A store clipped at its source's edge cannot show which cells a fresh
    # read near that edge keeps beyond it, so such a request is extracted.
    edge = _grid(lat, lon).raster.clip_bbox((9.0, 50.3, 10.7, 51.7), buffer=1)
    assert output_cell_slices(edge, (9.05, 50.3, 10.0, 51.0), 1)[2] == (
        "does not hold the output cells"
    )
    # An edge on a cell boundary is unambiguous; one on a centre is not.
    assert output_cell_slices(stored, (9.5, 50.5, 10.5, 51.5), 1)[2] is None
    assert output_cell_slices(stored, (9.625, 50.5, 10.5, 51.5), 1)[2] == (
        "a box edge lies on a cell centre"
    )


@pytest.mark.parametrize("route", sorted(r for r in ROUTES if ROUTES[r][3]))
def test_the_orography_sidecar_has_an_elevation_in_every_store_cell(
    route, sources, tmp_path
):
    """Edge cells beyond the region box get a DEM average too (t060)."""
    extract, clim_source, forcing, _ = ROUTES[route]
    store = tmp_path / "store"
    extract(sources, _region(tmp_path, "small", SMALL), store, clim_source, forcing)
    with (
        xr.open_dataarray(store / "orography.nc") as dem,
        xr.open_dataset(store / "extract_historical.nc") as stored,
    ):
        assert dem.shape == (stored.sizes["latitude"], stored.sizes["longitude"])
        assert bool(dem.notnull().all())


def test_a_dem_read_that_misses_store_cells_is_refused(sources):
    """Store cells beyond the DEM's east edge (13 E) cannot get an elevation."""
    lat, lon = _axes(0.05, 12.8, 13.2, 50.0, 50.2)
    catalog = hydromt.DataCatalog(data_libs=str(sources))
    with pytest.raises(ValueError, match="does not cover the east edge"):
        _target_grid_dem(catalog, "merit_hydro_ihu", _grid(lat, lon))
