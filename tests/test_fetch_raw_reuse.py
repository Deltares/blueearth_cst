"""Cache-first CMIP6 fetch: covered requests read no remote store (t044 Phase 2).

The "remote store" is a local netCDF pair read through the real HydroMT
``raster_xarray`` driver with the generated catalog's adapter, so a fresh
fetch of the same request is an independent oracle: a slice cut from a larger
stored one must equal it, and so must the basin-average series reduced from
it. Opens of the store are counted on ``DataCatalog.get_rasterdataset`` and the
store-calendar read, the only two remote calls ``fetch_raw_slice`` makes.
"""

from __future__ import annotations

import shutil

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

from blueearth_cst.projections import native_cells, series_identity
from blueearth_cst.projections.fetch_gcm_raw import fetch_raw_slice
from blueearth_cst.projections.get_stats_climate_proj import (
    get_stats_clim_projections,
)
from blueearth_cst.shared import data_reuse

ENTRY = "cmip6_TEST/MODEL_ssp245_{member}"
MEMBER = "r1i1p1f1"
WINDOW = ("2015-01-01", "2100-12-31")
RAW = "data/climate/projections/cmip6/raw/cmip6_TEST_MODEL_ssp245_r1i1p1f1.nc"

#: Gaussian latitudes (spacing varies by ~1 %): hydromt refuses the bbox read,
#: so the fetch takes its irregular-grid clip.
GAUSSIAN = np.linspace(-20.0, 20.0, 15) + 0.4 * np.sin(np.linspace(0, 3, 15))
UNIFORM = np.arange(-20.0, 20.1, 2.5)
LON = np.arange(0.0, 30.0, 1.875)

STORED = (4.0, -8.0, 20.0, 9.0)
INSIDE = (6.3, -4.1, 13.2, 5.7)
LARGER = (2.0, -15.0, 25.0, 15.0)


@pytest.fixture(params=["uniform", "gaussian"])
def store(request, tmp_path):
    """Write the store and catalog; return a fetch callable and the open counter."""
    import hydromt

    lat = UNIFORM if request.param == "uniform" else GAUSSIAN
    times = pd.date_range("2015-01-16", periods=24, freq="MS")
    rng = np.random.default_rng(7)
    shape = (times.size, lat.size, LON.size)
    sources = {
        "pr": ("kg m-2 s-1", rng.uniform(0.0, 1e-4, shape)),
        "tas": ("K", rng.uniform(270.0, 305.0, shape)),
    }
    for name, (units, values) in sources.items():
        ds = xr.Dataset(
            {name: (("time", "lat", "lon"), values.astype("float32"))},
            coords={"time": times, "lat": lat, "lon": LON},
        )
        ds[name].attrs["units"] = units
        ds.to_netcdf(tmp_path / f"{name}.nc")
    with open("config/catalogs/cmip6_data.yml", encoding="utf-8") as stream:
        generated = yaml.safe_load(stream)
    template = next(value for key, value in generated.items() if key != "meta")
    spec = {
        "uri": str(tmp_path / "{variable}.nc"),
        "data_type": "RasterDataset",
        "driver": {"name": "raster_xarray"},
        "data_adapter": template["data_adapter"],
        # A local catalog is a user catalog: its calendar is declared.
        "metadata": {"crs": 4326, "calendar": "noleap"},
        "placeholders": {"member": [MEMBER]},
    }
    catalog = tmp_path / "catalog.yml"
    catalog.write_text(yaml.safe_dump({ENTRY: spec}), encoding="utf-8")

    opens = []
    original = hydromt.DataCatalog.get_rasterdataset

    def counted(self, *args, **kwargs):
        opens.append(kwargs.get("bbox"))
        return original(self, *args, **kwargs)

    request.getfixturevalue("monkeypatch").setattr(
        hydromt.DataCatalog, "get_rasterdataset", counted
    )
    request.getfixturevalue("monkeypatch").setattr(
        series_identity,
        "read_store_calendar",
        lambda uri: opens.append(uri) or "noleap",
    )
    components = series_identity.raw_components(
        series_identity.digest_components(
            catalog_entry=ENTRY,
            entry=spec,
            members=[MEMBER],
            pins_by_member={},
            buffer_cells=1,
            variable_spec=["precip", "temp"],
            experiment="ssp245",
            reducer_module_hash="",
        )
    )

    def region(bbox, name):
        import geopandas as gpd
        from shapely.geometry import box

        path = tmp_path / f"{name}.geojson"
        gpd.GeoDataFrame(geometry=[box(*bbox)], crs=4326).to_file(path)
        return path

    def fetch(bbox, out, candidates=()):
        fetch_raw_slice(
            region_path=region(bbox, f"region_{len(list(tmp_path.glob('*.geojson')))}"),
            raw_nc_out=out,
            catalog_path=catalog,
            catalog_entry=ENTRY,
            member=MEMBER,
            variables=["precip", "temp"],
            variable_units={"precip": "mm/day", "temp": "degC"},
            buffer=1,
            acquisition_window=WINDOW,
            components=components,
            reuse_candidates=list(candidates),
        )

    return {
        "fetch": fetch,
        "opens": opens,
        "root": tmp_path,
        "kind": request.param,
        "components": components,
    }


def _open(path):
    with xr.open_dataset(path) as ds:
        return ds.load()


def _series(ds):
    return get_stats_clim_projections(
        ds, "cmip6", "TEST/MODEL", "ssp245", MEMBER, variable_spec=None
    )


def _assert_slice_equals_fresh(served, fresh):
    """Values, coordinates and the reduced series of a fresh read; attrs apart."""
    xr.testing.assert_identical(
        served.drop_attrs(deep=False), fresh.drop_attrs(deep=False)
    )
    xr.testing.assert_identical(_series(served), _series(fresh))
    for key in ("cst_raw_digest", "cst_region_bounds", "cst_region_fingerprint"):
        assert served.attrs[key] == fresh.attrs[key], key
    cut = native_cells.read_record(served.attrs)
    new = native_cells.read_record(fresh.attrs)
    for axis in ("y", "x"):
        assert cut[axis]["size"] == new[axis]["size"]
        assert np.allclose(cut[axis]["edges"], new[axis]["edges"], rtol=0, atol=1e-9)


def test_a_region_change_inside_the_stored_cells_opens_nothing(store):
    root, opens = store["root"], store["opens"]
    own = root / "project" / RAW
    store["fetch"](STORED, own)
    assert opens, "the first fetch must read the store"
    if store["kind"] == "gaussian":
        assert any(bbox is None for bbox in opens), "irregular clip not exercised"
        # The record holds the FULL grid's midpoints, not the slice's own
        # extrapolation, which differs on this axis.
        stored = _open(own)
        lat = stored["lat"].values
        full = GAUSSIAN[::-1] if lat[0] > lat[-1] else GAUSSIAN
        start = int(np.flatnonzero(full == lat[0])[0])
        true = native_cells.midpoint_edges(full)
        edges = native_cells.read_record(stored.attrs)["y"]["edges"]
        assert edges == [true[start], true[start + lat.size]]
        assert edges[0] != native_cells.midpoint_edges(lat)[0]

    opens.clear()
    store["fetch"](INSIDE, own)
    assert opens == []
    served = _open(own)

    store["fetch"](INSIDE, root / "fresh" / RAW)
    assert opens, "the oracle must be a real read"
    _assert_slice_equals_fresh(served, _open(root / "fresh" / RAW))
    assert served.sizes["lat"] < _open_stored_size(store, root)


def _open_stored_size(store, root):
    path = root / "stored" / RAW
    store["fetch"](STORED, path)
    return _open(path).sizes["lat"]


def test_a_sibling_with_another_polygon_is_cut_without_opening(store):
    root, opens = store["root"], store["opens"]
    sibling = root / "sibling" / "outputs"
    store["fetch"](STORED, sibling / RAW)
    own = root / "trial" / "outputs"
    candidates = data_reuse.raw_slice_candidates([sibling], own, own / RAW)
    assert candidates == [sibling / RAW]

    opens.clear()
    store["fetch"](INSIDE, own / RAW, candidates)
    assert opens == []
    store["fetch"](INSIDE, root / "fresh" / RAW)
    _assert_slice_equals_fresh(_open(own / RAW), _open(root / "fresh" / RAW))
    assert native_cells.read_record(_open(sibling / RAW).attrs)["y"]["size"] > 0


def test_an_enlargement_beyond_the_stored_cells_reads_the_store(store):
    root, opens = store["root"], store["opens"]
    own = root / "project" / RAW
    store["fetch"](STORED, own)
    opens.clear()
    store["fetch"](LARGER, own)
    assert opens
    store["fetch"](LARGER, root / "fresh" / RAW)
    _assert_slice_equals_fresh(_open(own), _open(root / "fresh" / RAW))


def test_a_rerun_for_the_same_region_keeps_the_slice_as_is(store):
    root, opens = store["root"], store["opens"]
    own = root / "project" / RAW
    store["fetch"](STORED, own)
    before = own.read_bytes()
    opens.clear()
    store["fetch"](STORED, own)
    assert opens == []
    assert own.read_bytes() == before


def test_a_schema_6_slice_for_the_same_polygon_is_adopted_without_opening(store):
    root, opens = store["root"], store["opens"]
    own = root / "project" / RAW
    store["fetch"](STORED, own)
    ds = _open(own)
    region = sorted(root.glob("region_*.geojson"))[-1]
    fp = series_identity.region_fingerprint(region)
    assert ds.attrs["cst_region_fingerprint"] == fp
    # The schema-6 slice: the old digest recipe, no cell record.
    components = store["components"]
    ds.attrs.pop(native_cells.CELLS_ATTR)
    ds.attrs["cst_schema_version"] = series_identity.LEGACY_RAW_SCHEMA
    ds.attrs["cst_raw_digest"] = series_identity.legacy_raw_digest(components, fp)
    series_identity.write_netcdf_atomic(ds, own)

    opens.clear()
    store["fetch"](STORED, own)
    adopted = _open(own)
    assert opens == []
    assert adopted.attrs["cst_schema_version"] == series_identity.SCHEMA_VERSION
    assert adopted.attrs["cst_raw_digest"] == series_identity.raw_digest(components)
    record = native_cells.read_record(adopted.attrs)
    assert not record["y"]["cuttable"] and not record["x"]["cuttable"]

    # Its read path is unknown, so another region is fetched, not cut.
    store["fetch"](INSIDE, own)
    assert opens


def test_a_schema_6_slice_with_another_polygon_is_fetched_again(store):
    root, opens = store["root"], store["opens"]
    own = root / "project" / RAW
    store["fetch"](STORED, own)
    ds = _open(own)
    components = store["components"]
    ds.attrs.pop(native_cells.CELLS_ATTR)
    ds.attrs["cst_schema_version"] = series_identity.LEGACY_RAW_SCHEMA
    ds.attrs["cst_raw_digest"] = series_identity.legacy_raw_digest(
        components, ds.attrs["cst_region_fingerprint"]
    )
    series_identity.write_netcdf_atomic(ds, own)
    opens.clear()
    store["fetch"](INSIDE, own)
    assert opens
    assert _open(own).attrs["cst_schema_version"] == series_identity.SCHEMA_VERSION


def test_project_ensembles_are_tried_before_reuse_sources(tmp_path):
    own = tmp_path / "trial" / "outputs"
    name = "cmip6_TEST_MODEL_ssp245_r1i1p1f1.nc"
    sibling = tmp_path / "sibling" / "outputs"
    paths = [
        own / "data/climate/projections/cmip6/raw" / name,
        own / "data/climate/projections/other/raw" / name,
        sibling / "data/climate/projections/cmip6/raw" / name,
        sibling / "data/climate/projections/zz/raw" / name,
        sibling / "data/climate/projections/zz/raw" / "cmip6_OTHER.nc",
    ]
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(__file__, path)
    assert data_reuse.raw_slice_candidates([sibling], own, paths[0]) == paths[1:4]


def test_an_unreadable_candidate_falls_through_to_the_next(store):
    root, opens = store["root"], store["opens"]
    broken, good = root / "broken" / RAW, root / "good" / RAW
    store["fetch"](STORED, good)
    broken.parent.mkdir(parents=True)
    shutil.copyfile(good, broken)
    broken.write_bytes(broken.read_bytes()[:2000])
    opens.clear()
    store["fetch"](INSIDE, root / "project" / RAW, [broken, good])
    assert opens == []
