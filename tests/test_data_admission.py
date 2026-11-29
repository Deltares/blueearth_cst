"""Historical admission contract: one named failure per violated check."""

from __future__ import annotations

import geopandas as gpd
import hydromt  # noqa: F401 -- registers the raster accessor
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from shapely.geometry import box

from blueearth_cst.shared.data_admission import admit_historical
from blueearth_cst.shared.forcing_recipe import normalize_forcing_recipe

LAT = np.array([0.625, 0.375, 0.125], dtype="float32")
LON = np.array([9.375, 9.625, 9.875, 10.125], dtype="float32")
#: Touches the two middle columns of the two upper rows only.
REGION = gpd.GeoDataFrame(geometry=[box(9.55, 0.3, 9.95, 0.7)], crs=4326)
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
VALUES = {
    "precip": 3.0,
    "temp": 24.0,
    "temp_min": 20.0,
    "temp_max": 30.0,
    "press_msl": 1012.0,
    "kin": 200.0,
    "kout": 400.0,
    "pet": 4.0,
}
CANONICAL = {"metadata": {"time_label": "interval_end"}}


def _store(variables=tuple(VALUES)) -> xr.Dataset:
    time = pd.date_range("2000-01-02", "2000-03-31", freq="D")
    shape = (time.size, LAT.size, LON.size)
    ds = xr.Dataset(
        {
            name: (
                ("time", "latitude", "longitude"),
                np.full(shape, VALUES[name], "float32"),
                {"units": UNITS[name]},
            )
            for name in variables
        },
        coords={"time": time, "latitude": LAT, "longitude": LON},
    )
    ds.raster.set_crs(4326)
    return ds


def _admit(ds, recipe=None, **kwargs):
    kwargs.setdefault("domain", REGION)
    return admit_historical(
        ds, recipe=recipe or normalize_forcing_recipe("era5"), **kwargs
    )


def test_a_valid_store_is_admitted():
    ds = _store()
    assert (
        _admit(
            ds,
            entries={"era5": CANONICAL},
            cells=(LAT[:2], LON[1:3]),
            window=("2000-01-02", "2000-03-31"),
        )
        == []
    )


def _drop_temp(ds):
    return ds.drop_vars("temp")


def _unsorted_latitude(ds):
    return ds.isel(latitude=[1, 0, 2])


def _projected(ds):
    ds = ds.copy()
    ds.raster.set_crs(3857)
    return ds


def _gap(ds):
    return ds.drop_sel(time=pd.Timestamp("2000-02-01"))


def _kelvin_label(ds):
    ds = ds.copy()
    ds["temp"].attrs["units"] = "K"
    return ds


def _kelvin_values(ds):
    ds = ds.copy()
    ds["temp"] = ds["temp"] + np.float32(273.15)
    return ds


def _nan_in_basin(ds):
    ds = ds.copy()
    ds["kin"][3, 0, 1] = np.nan
    return ds


@pytest.mark.parametrize(
    ("mutate", "kwargs", "expected"),
    [
        (_drop_temp, {}, "variables: missing ['temp']"),
        (_unsorted_latitude, {}, "grid: latitude is not a 1-D monotonic axis"),
        (_projected, {}, "grid: expected a geographic CRS"),
        (_gap, {}, "time: store: expected unique, contiguous daily midnight dates"),
        (_kelvin_label, {"entries": {"era5": CANONICAL}}, "units: Unverified"),
        (
            lambda ds: ds,
            {"entries": {"era5": {"data_adapter": {"unit_mult": {"precip": 2}}}}},
            "units: UnverifiedForcingUnits: era5 has unreviewed unit_mult",
        ),
        (lambda ds: ds, {"cells": (LAT, np.r_[LON, 10.375])}, "coverage: 1 longitude"),
        (
            lambda ds: ds,
            {"window": ("2000-01-01", "2000-03-31")},
            "coverage: holds 2000-01-02..2000-03-31",
        ),
        (_nan_in_basin, {}, "completeness: store.kin: invalid values"),
        (_kelvin_values, {}, "plausibility: temp spans 297.15..297.15"),
    ],
)
def test_each_violation_is_named(mutate, kwargs, expected):
    failures = _admit(mutate(_store()), **kwargs)
    assert len(failures) == 1, failures
    assert failures[0].startswith(expected), failures


def test_missing_values_outside_the_basin_are_admitted():
    ds = _store()
    ds["kin"][3, 2, 3] = np.nan
    assert _admit(ds) == []


def test_negative_supplied_pet_fails_completeness():
    recipe = normalize_forcing_recipe(
        "era5", {"pet": {"mode": "direct", "source": "pet_source"}}
    )
    ds = _store(recipe.required_variables)
    ds["pet"][0, 0, 1] = -1.0
    assert _admit(ds, recipe)[0].startswith("completeness: store.pet")


def test_a_comparison_store_needs_precipitation_only():
    ds = _store(("precip",))
    ds["precip"][0, 0, 1] = np.nan
    recipe = normalize_forcing_recipe("chirps")
    assert _admit(ds, recipe, forcing_required=False) == []
    assert _admit(ds, recipe)[0].startswith("variables: missing")
