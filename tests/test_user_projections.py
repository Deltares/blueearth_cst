"""User projection catalogs: each fresh slice is admitted by contract.

``projections_catalog`` may name a catalog of processed projections (bias
adjusted, downscaled) instead of the generated CMIP6 catalog. The fixture is
written here, not by a toolbox writer: two models, a historical and a
scenario experiment, monthly means already in canonical units with a declared
calendar. A fresh fetch of it is admitted and reduced to a basin series; a
product broken in one feature fails a named check before any slice is written.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

from blueearth_cst.projections import series_identity
from blueearth_cst.projections.fetch_gcm_raw import fetch_raw_slice, is_user_catalog
from blueearth_cst.projections.get_stats_climate_proj import (
    get_stats_clim_projections,
)

ENSEMBLE = "isimip"
MODELS = ("LAB/MODEL-A", "LAB/MODEL-B")
MEMBER = "r1i1p1f1"
LAT = np.arange(-4.75, 5.0, 0.5)
LON = np.arange(5.25, 15.0, 0.5)
REGION = (8.1, -1.9, 11.7, 1.8)


def _times(experiment, freq="MS"):
    start, end = series_identity.acquisition_window(experiment)
    return pd.date_range(start, end, freq=freq) + pd.Timedelta(days=14)


def _write_product(root, model, experiment, *, pr_units="mm/day", freq="MS"):
    """One file per variable, as a downscaling provider ships them."""
    times = _times(experiment, freq)
    rng = np.random.default_rng(len(model) + len(experiment))
    shape = (times.size, LAT.size, LON.size)
    stem = f"{model.replace('/', '_')}_{experiment}"
    for name, units, values in (
        ("pr", pr_units, rng.uniform(0.5, 9.0, shape)),
        ("tas", "degC", rng.uniform(18.0, 30.0, shape)),
    ):
        if name == "pr" and pr_units == "kg m-2 s-1":
            values = values / 86400.0
        ds = xr.Dataset(
            {name: (("time", "lat", "lon"), values.astype("float32"))},
            coords={"time": times, "lat": LAT, "lon": LON},
        )
        ds[name].attrs["units"] = units
        ds.to_netcdf(root / f"{stem}_{name}.nc")
    return root / f"{stem}_{{variable}}.nc"


def _catalog(root, *, calendar="proleptic_gregorian", **product):
    """The user catalog: one entry per model and experiment, member placeholder."""
    entries = {}
    for model in MODELS:
        for experiment in ("historical", "ssp370"):
            metadata = {"crs": 4326}
            if calendar is not None:
                metadata["calendar"] = calendar
            entries[f"{ENSEMBLE}_{model}_{experiment}_{{member}}"] = {
                "data_type": "RasterDataset",
                "uri": str(_write_product(root, model, experiment, **product)),
                "driver": {"name": "raster_xarray"},
                "data_adapter": {"rename": {"pr": "precip", "tas": "temp"}},
                "metadata": metadata,
                "placeholders": {"member": [MEMBER]},
            }
    path = root / "user_projections.yml"
    path.write_text(yaml.safe_dump(entries), encoding="utf-8")
    return path


def _fetch(root, catalog, model, experiment, bbox=REGION):
    import geopandas as gpd
    from shapely.geometry import box

    region = root / "region.geojson"
    gpd.GeoDataFrame(geometry=[box(*bbox)], crs=4326).to_file(region)
    entry = f"{ENSEMBLE}_{model}_{experiment}_{{member}}"
    spec = series_identity.load_catalog_entry(catalog, entry)
    components = series_identity.raw_components(
        series_identity.digest_components(
            catalog_entry=entry,
            entry=spec,
            members=[MEMBER],
            pins_by_member={},
            buffer_cells=1,
            variable_spec=["precip", "temp"],
            experiment=experiment,
            reducer_module_hash="",
        )
    )
    out = root / "raw" / f"{series_identity.series_key(entry, MEMBER)}.nc"
    fetch_raw_slice(
        region_path=region,
        raw_nc_out=out,
        catalog_path=catalog,
        catalog_entry=entry,
        member=MEMBER,
        variables=["precip", "temp"],
        variable_units={"precip": "mm/day", "temp": "degC"},
        buffer=1,
        acquisition_window=series_identity.acquisition_window(experiment),
        components=components,
    )
    return out


def test_the_generated_catalog_is_not_a_user_catalog(tmp_path):
    assert not is_user_catalog("config/catalogs/cmip6_data.yml")
    user = tmp_path / "cmip6_data.yml"
    user.write_text("sources: {}\n", encoding="utf-8")
    assert is_user_catalog(user)


def test_a_two_model_user_catalog_is_admitted_and_reduced(tmp_path):
    catalog = _catalog(tmp_path)
    for model in MODELS:
        for experiment in ("historical", "ssp370"):
            raw = _fetch(tmp_path, catalog, model, experiment)
            with xr.open_dataset(raw) as ds:
                assert ds.attrs["cst_calendar"] == "proleptic_gregorian"
                assert ds["precip"].attrs["units"] == "mm/day"
                series = get_stats_clim_projections(
                    ds.load(), ENSEMBLE, model, experiment, MEMBER, variable_spec=None
                )
            assert np.isfinite(series["precip"]).all()
            assert int(series.sizes["time"]) == _times(experiment).size


@pytest.mark.parametrize(
    ("product", "calendar", "bbox", "check"),
    [
        ({"pr_units": "kg m-2 s-1"}, "standard", REGION, "units: precip labelled"),
        ({}, None, REGION, "time: calendar not declared"),
        ({"freq": "D"}, "standard", REGION, "time: median step 1 days"),
        ({}, "standard", (13.4, -1.9, 16.2, 1.8), "coverage: the region spans lon"),
    ],
    ids=["flux-units", "no-calendar", "daily-product", "outside-extent"],
)
def test_a_broken_user_product_fails_a_named_check(
    tmp_path, product, calendar, bbox, check
):
    catalog = _catalog(tmp_path, calendar=calendar, **product)

    with pytest.raises(ValueError, match=check):
        _fetch(tmp_path, catalog, MODELS[0], "ssp370", bbox=bbox)

    assert not list((tmp_path / "raw").glob("*.nc"))


def test_a_product_missing_a_variable_fails(tmp_path):
    catalog = _catalog(tmp_path)
    (tmp_path / "LAB_MODEL-A_ssp370_tas.nc").unlink()

    with pytest.raises(Exception, match="tas|temp"):
        _fetch(tmp_path, catalog, MODELS[0], "ssp370")


def test_a_product_outside_the_acquisition_window_fails(tmp_path):
    catalog = _catalog(tmp_path)
    for name in ("pr", "tas"):
        path = tmp_path / f"LAB_MODEL-A_ssp370_{name}.nc"
        with xr.open_dataset(path) as ds:
            shifted = pd.DatetimeIndex(ds.time.values) - pd.DateOffset(years=90)
            early = ds.load().assign_coords(time=shifted)
        early.to_netcdf(path)

    from hydromt.error import NoDataException

    # HydroMT refuses an empty time slice before the fetch's own window check.
    with pytest.raises((NoDataException, RuntimeError), match="No data|no time steps"):
        _fetch(tmp_path, catalog, MODELS[0], "ssp370")
