"""Reuse of historical climate stores and CMIP6 raw slices across projects."""

from __future__ import annotations

import json
import os
from pathlib import Path

import geopandas as gpd
import hydromt  # noqa: F401 -- registers the raster accessor
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from shapely.geometry import box

from blueearth_cst.experiment.content_identity import netcdf_content_sha256
from blueearth_cst.shared import data_reuse
from blueearth_cst.shared.forcing_recipe import normalize_forcing_recipe
from blueearth_cst.shared.layout_paths import (
    CLIMATE_STORE_DIRS,
    LEGACY_SOURCE_FORCING_DIR,
)

REGION = gpd.GeoDataFrame(geometry=[box(9.66, 0.35, 9.86, 0.48)], crs=4326)


METHOD = {"producer": "historical-extraction", "revision": 1}


def _catalog(path: Path, root: str, *, version: str = "v1") -> Path:
    driver = "  driver: {name: raster_xarray}\n"
    path.write_text(
        f"meta:\n  root: {root}\n"
        f"era5:\n  data_type: RasterDataset\n{driver}"
        f"  uri: meteo/era5_daily.zarr\n  metadata:\n    version: {version}\n"
        f"era5_orography:\n  data_type: RasterDataset\n{driver}"
        "  uri: meteo/era5_orography.nc\n"
        "merit_hydro_ihu:\n  data_type: RasterDataset\n  driver: {name: rasterio}\n"
        "  uri: topography/merit/{variable}.tif\n"
        f"chirps:\n  data_type: RasterDataset\n{driver}"
        "  uri: meteo/chirps/{year}.nc\n",
        encoding="utf-8",
    )
    return path


def _record(catalog: Path, start="1995", end="2014", **overrides):
    record = data_reuse.store_record(
        catalogs=str(catalog),
        clim_source="era5",
        forcing_required=True,
        recipe=normalize_forcing_recipe("era5"),
        hydrography="merit_hydro_ihu",
        region=REGION,
        starttime=f"{start}-01-01T00:00:00",
        endtime=f"{end}-12-31T00:00:00",
        method=METHOD,
    )
    record.update(overrides)
    return record


def _dataset(start: str, end: str) -> xr.Dataset:
    time = pd.date_range(start, end, freq="D")
    lat = np.arange(0.575, 0.2, -0.05).astype("float32")
    lon = np.arange(9.575, 9.97, 0.05).astype("float32")
    rng = np.random.default_rng(7)
    full = pd.date_range("1990-01-01", "2021-12-31", freq="D")
    values = rng.random((full.size, lat.size, lon.size), dtype="float32")
    precip = xr.DataArray(
        values,
        coords={"time": full, "latitude": lat, "longitude": lon},
        dims=("time", "latitude", "longitude"),
        attrs={"units": "mm d**-1"},
    ).sel(time=time)
    ds = precip.to_dataset(name="precip")
    ds["temp"] = (precip * 30).assign_attrs(units="degC")
    ds.attrs.update({"category": "meteo", "source_version": "v2.0"})
    ds.raster.set_crs(4326)
    return ds


def _write_fresh(ds, path: Path, region_file: Path, *, time_units=None) -> Path:
    """The fresh-extraction write tail of ``prep_historical_climate``."""
    from blueearth_cst.shared.provenance import file_sha256

    ds = ds.copy()
    if time_units is not None:
        ds["time"].encoding["units"] = time_units
    ds.attrs["region_bbox"] = [float(v) for v in REGION.total_bounds]
    ds.attrs["region_geojson_sha256"] = file_sha256(region_file)
    ds.attrs["region_source"] = Path(
        os.path.relpath(region_file, path.parent)
    ).as_posix()
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(path, encoding={k: {"zlib": True} for k in ds.raster.vars}, mode="w")
    return path


def _store(
    project: Path, name: str, ds, record, region_file, namespace="source_forcing"
) -> Path:
    store = project / CLIMATE_STORE_DIRS[namespace] / name
    _write_fresh(ds, store / "extract_historical.nc", region_file)
    if record is not None:
        data_reuse.write_store_record(store, record)
    return store


def _find(sources, record, region=REGION, start="1995", end="2014"):
    """First covering store of the sources' stores, its slice start, reasons."""
    reasons = []
    candidates = [
        store
        for source in sources
        if (source / data_reuse.SOURCE_FORCING_STORE_DIR).is_dir()
        for store in sorted((source / data_reuse.SOURCE_FORCING_STORE_DIR).iterdir())
    ]
    hit = next(
        data_reuse.covering_stores(
            candidates,
            record,
            bbox=tuple(region.total_bounds),
            buffer=1,
            starttime=f"{start}-01-01T00:00:00",
            endtime=f"{end}-12-31T00:00:00",
            reasons=reasons,
        ),
        None,
    )
    found, slice_start = (None, None) if hit is None else hit[:2]
    return found, slice_start, reasons


@pytest.fixture
def region_file(tmp_path):
    path = tmp_path / "region.geojson"
    REGION.to_file(path, driver="GeoJSON")
    return path


def test_sources_come_from_config_then_environment(tmp_path, monkeypatch):
    a, b = tmp_path / "a", tmp_path / "b"
    monkeypatch.setenv(data_reuse.REUSE_ENV, os.pathsep.join([str(b), str(a)]))
    config = {"project": {"reuse_data_from": [str(a)]}}
    assert data_reuse.reuse_sources(config) == [a.resolve(), b.resolve()]
    monkeypatch.delenv(data_reuse.REUSE_ENV)
    assert data_reuse.reuse_sources({"project": {"reuse_data_from": str(a)}}) == [
        a.resolve()
    ]
    assert data_reuse.reuse_sources({"project": {}}) == []


def test_record_keys_on_the_resolved_bindings_of_the_sources_read(tmp_path):
    pdrive = _catalog(tmp_path / "pdrive.yml", "p:/wflow_global/hydromt")
    local = _catalog(tmp_path / "local.yml", "d:/mirror/hydromt")
    changed = _catalog(
        tmp_path / "changed.yml", "p:/wflow_global/hydromt", version="v2"
    )
    record = _record(pdrive)
    # Native ERA5 reads only era5; the DEM and orography are not keys.
    assert set(record["bindings"]) == {"era5"}
    assert record["method"] == METHOD and "code" not in record
    # The same YAML under another root resolves to other data.
    assert _record(local)["bindings"] != record["bindings"]
    assert _record(changed)["bindings"] != record["bindings"]
    assert (
        data_reuse.store_record(
            catalogs="deltares_data",
            clim_source="era5",
            forcing_required=True,
            recipe=normalize_forcing_recipe("era5"),
            hydrography="merit_hydro_ihu",
            region=REGION,
            starttime="1995-01-01T00:00:00",
            endtime="2014-12-31T00:00:00",
            method=METHOD,
        )
        is None
    )


@pytest.mark.parametrize(
    ("source", "forcing", "required", "expected"),
    [
        ("era5", None, True, {"era5"}),
        ("chirps", None, False, {"chirps"}),
        ("chirps", None, True, {"chirps", "era5", "era5_orography", "merit_hydro_ihu"}),
        (
            "eobs",
            {"temp_pet_source": "era5", "orography_source": "era5_orography"},
            True,
            {"eobs", "era5", "era5_orography", "merit_hydro_ihu"},
        ),
        (
            "era5",
            {"pet": {"mode": "direct", "source": "pet_source"}},
            True,
            {"era5", "pet_source"},
        ),
    ],
)
def test_extraction_sources_follow_the_route(source, forcing, required, expected):
    recipe = normalize_forcing_recipe(source, forcing)
    assert (
        data_reuse.extraction_sources(
            recipe, "merit_hydro_ihu", forcing_required=required
        )
        == expected
    )


def test_covering_store_is_found_and_others_are_reported(tmp_path, region_file):
    catalog = _catalog(tmp_path / "catalog.yml", "x")
    source = tmp_path / "v2" / "outputs"
    stores = (
        ("era5_20000101_20101231", "2000", "2010", "2000-01-02", {}),
        ("era5_19910101_20201231_old", None, None, "1991-01-02", {}),
        (
            "era5_19910101_20201231_dem",
            "1991",
            "2020",
            "1991-01-02",
            {"bindings": {"era5": None}},
        ),
        (
            "era5_19910101_20201231_code",
            "1991",
            "2020",
            "1991-01-02",
            {"method": dict(METHOD, revision=0)},
        ),
        ("era5_19850101_20201231", "1985", "2020", "1991-01-02", {}),
        ("era5_wide", "1991", "2020", "1991-01-02", {}),
    )
    for name, start, end, first, overrides in stores:
        record = None if start is None else _record(catalog, start, end, **overrides)
        _store(
            source, name, _dataset(first, f"{end or 2020}-12-31"), record, region_file
        )

    found, slice_start, reasons = _find([source], _record(catalog))

    assert found == source / "models/hydrology/source_forcing/era5_wide"
    # The store's own one-day offset (interval-end labels) carries over.
    assert slice_start == pd.Timestamp("1995-01-02")
    assert reasons == [
        "v2/outputs/era5_19850101_20201231: source starts 1991-01-02",
        "v2/outputs/era5_19910101_20201231_code: differs in method",
        "v2/outputs/era5_19910101_20201231_dem: differs in bindings",
        "v2/outputs/era5_19910101_20201231_old: no extraction record",
        "v2/outputs/era5_20000101_20101231: holds 2000-01-02..2010-12-31",
    ]


def test_a_store_the_source_cut_short_serves_requests_starting_by_its_data(
    tmp_path, region_file
):
    """A source that begins after a store's window serves later windows from its data (t069).

    Same bindings, same files: a fresh 1960 extraction also starts at the
    store's first stamp. A request starting inside the data is still refused,
    since the store's labels need not be the ones that request would read.
    """
    catalog = _catalog(tmp_path / "catalog.yml", "x")
    source = tmp_path / "v2" / "outputs"
    _store(
        source,
        "chirps_19800101_20141231",
        _dataset("1991-01-02", "2015-01-01"),
        _record(catalog, "1980", "2014"),
        region_file,
    )

    found, slice_start, reasons = _find(
        [source], _record(catalog, "1985", "2014"), start="1985"
    )
    assert (
        found == source / "models/hydrology/source_forcing/chirps_19800101_20141231"
    ), reasons
    assert slice_start == pd.Timestamp("1991-01-02")

    found, _, reasons = _find([source], _record(catalog, "1995", "2014"), start="1995")
    assert found is None
    assert reasons == ["v2/outputs/chirps_19800101_20141231: source starts 1991-01-02"]


def test_a_float32_extract_never_serves_a_native_precision_one(tmp_path):
    """Source extracts keep the source's coordinate precision (t069).

    An extract written before records no ``coordinates``, so it is extracted
    again rather than sliced; forcing stores record none and keep matching.
    """
    catalog = _catalog(tmp_path / "catalog.yml", "x")
    native = data_reuse.store_record(
        catalogs=str(catalog),
        clim_source="era5",
        forcing_required=True,
        recipe=normalize_forcing_recipe("era5"),
        hydrography="merit_hydro_ihu",
        region=REGION,
        starttime="1995-01-01T00:00:00",
        endtime="2014-12-31T00:00:00",
        method=METHOD,
        native_coordinates=True,
    )
    old = _record(catalog)
    assert native["coordinates"] == "native"
    assert "coordinates" not in old
    differing = [f for f in data_reuse.MATCH_FIELDS if old.get(f) != native.get(f)]
    assert differing == ["coordinates"]


def test_a_store_for_another_region_serves_when_it_holds_the_cells(
    tmp_path, region_file
):
    catalog = _catalog(tmp_path / "catalog.yml", "x")
    source = tmp_path / "v2" / "outputs"
    shifted = gpd.GeoDataFrame(geometry=[box(9.6, 0.3, 9.9, 0.5)], crs=4326)
    _store(
        source,
        "era5_19910101_20201231",
        _dataset("1991-01-02", "2020-12-31"),
        dict(
            _record(catalog, "1991", "2020"),
            region_geometry_sha256=data_reuse.region_geometry_sha256(shifted),
        ),
        region_file,
    )

    found, _, reasons = _find([source], _record(catalog))
    assert found == source / "models/hydrology/source_forcing/era5_19910101_20201231"

    beyond = gpd.GeoDataFrame(geometry=[box(9.5, 0.35, 9.86, 0.48)], crs=4326)
    found, _, reasons = _find([source], _record(catalog), region=beyond)
    assert found is None
    assert reasons == [
        "v2/outputs/era5_19910101_20201231: does not hold the output cells"
    ]


def test_candidates_are_own_store_then_project_then_sources(tmp_path, region_file):
    catalog = _catalog(tmp_path / "catalog.yml", "x")
    record = _record(catalog)
    project, sibling = tmp_path / "trial" / "outputs", tmp_path / "v2" / "outputs"
    data = _dataset("1995-01-02", "2014-12-31")
    own = _store(project, "era5_19950101_20141231", data, record, region_file)
    # Recognized by its record, not its name: a forcing set's folder.
    other = _store(project, "era5_19900101_20201231_dry", data, record, region_file)
    chirps = {**record, "clim_source": "chirps"}
    _store(project, "era5_19950101_20141231_chirps", data, chirps, region_file)
    (project / data_reuse.SOURCE_FORCING_STORE_DIR / "source_comparison").mkdir()
    remote = _store(sibling, "era5_19950101_20141231", data, record, region_file)

    assert data_reuse.candidate_stores(own, [sibling, own.parent], "era5") == [
        own.resolve(),
        other.resolve(),
        remote.resolve(),
    ]
    absent = project / data_reuse.SOURCE_FORCING_STORE_DIR / "era5_new"
    assert data_reuse.candidate_stores(absent, [], "era5")[0] == other.resolve()


def test_a_forcing_store_searches_the_pre_t069_folder(tmp_path, region_file):
    """t069 moved forcing stores to models/hydrology/source_forcing/.

    A retained project's store, and a sibling trial's, in the old folder are
    candidates, so the job slices them instead of reading the source again.
    An analysis extract never searches the old folder.
    """
    catalog = _catalog(tmp_path / "catalog.yml", "x")
    record = _record(catalog)
    project, sibling = tmp_path / "trial" / "outputs", tmp_path / "v2" / "outputs"
    data = _dataset("1995-01-02", "2014-12-31")
    legacy = Path(LEGACY_SOURCE_FORCING_DIR)
    old = project / legacy / "era5_19950101_20141231"
    _write_fresh(data, old / "extract_historical.nc", region_file)
    data_reuse.write_store_record(old, record)
    remote = sibling / legacy / "era5_19950101_20141231"
    _write_fresh(data, remote / "extract_historical.nc", region_file)
    data_reuse.write_store_record(remote, record)
    own = project / data_reuse.SOURCE_FORCING_STORE_DIR / "era5_19950101_20141231"

    assert data_reuse.candidate_stores(own, [sibling], "era5") == [
        old.resolve(),
        remote.resolve(),
    ]
    analysis = project / data_reuse.ANALYSIS_STORE_DIR / "era5_19950101_20141231"
    assert data_reuse.candidate_stores(analysis, [sibling], "era5") == []


def test_analysis_extracts_and_forcing_stores_never_serve_each_other(
    tmp_path, region_file
):
    """Reuse stays inside the job's namespace, here and in reuse sources (t069).

    A WF0 analysis extract slicing a forcing store would couple WF0 to WF1's
    stores again; the reverse would feed a relaxed extract to the model.
    """
    catalog = _catalog(tmp_path / "catalog.yml", "x")
    record = _record(catalog)
    project, sibling = tmp_path / "trial" / "outputs", tmp_path / "v2" / "outputs"
    data = _dataset("1995-01-02", "2014-12-31")
    forcing = _store(project, "era5_19950101_20141231", data, record, region_file)
    remote_forcing = _store(
        sibling, "era5_19950101_20141231", data, record, region_file
    )
    analysis = project / data_reuse.ANALYSIS_STORE_DIR / "era5_new"
    remote = _store(
        sibling, "era5_19950101_20141231", data, record, region_file, "analysis"
    )

    assert data_reuse.candidate_stores(analysis, [sibling], "era5") == [
        remote.resolve()
    ]
    assert data_reuse.candidate_stores(forcing, [sibling], "era5") == [
        forcing.resolve(),
        remote_forcing.resolve(),
    ]


@pytest.mark.parametrize("time_units", [None, "days since 1950-01-02"])
def test_sliced_store_has_the_content_of_a_fresh_extraction(
    tmp_path, region_file, time_units
):
    """The WF3 seed hashes this content, so reuse must not change it.

    ``None`` is the window-anchored encoding (chirps, yearly era5 netCDFs);
    the fixed epoch is the era5 zarr encoding. Both stores hold the
    ``interval_end`` stamps a fresh read takes: the day after each window's
    first day through the day after its last.
    """
    from blueearth_cst.climate_analysis.extract_historical_climate import (
        write_reused_store,
    )

    wide = tmp_path / "v2" / "store"
    _write_fresh(
        _dataset("1991-01-02", "2021-01-01"),
        wide / "extract_historical.nc",
        region_file,
        time_units=time_units,
    )
    target = tmp_path / "trial" / "store"
    fresh = _write_fresh(
        _dataset("1995-01-02", "2015-01-01"),
        target / "fresh.nc",
        region_file,
        time_units=time_units,
    )
    from blueearth_cst.shared.provenance import file_sha256

    sliced = target / "extract_historical.nc"
    write_reused_store(
        wide,
        sliced,
        starttime="1995-01-01T00:00:00",
        endtime="2014-12-31T00:00:00",
        clim_source="chirps",
        bbox=tuple(REGION.total_bounds),
        region_sha256=file_sha256(region_file),
        region_source=region_file,
        enforce_min_years=False,
    )

    assert netcdf_content_sha256(sliced) == netcdf_content_sha256(fresh)


def test_a_reused_slice_is_not_reported_as_extracted(tmp_path, region_file, capsys):
    """Reuse logs the slice's period without claiming this job extracted it."""
    from blueearth_cst.climate_analysis.extract_historical_climate import (
        write_reused_store,
    )
    from blueearth_cst.shared.provenance import file_sha256

    wide = tmp_path / "v2" / "store"
    _write_fresh(
        _dataset("1991-01-02", "2021-01-01"),
        wide / "extract_historical.nc",
        region_file,
    )
    (tmp_path / "trial" / "store").mkdir(parents=True)
    write_reused_store(
        wide,
        tmp_path / "trial" / "store" / "extract_historical.nc",
        starttime="1995-01-01T00:00:00",
        endtime="2014-12-31T00:00:00",
        clim_source="chirps",
        bbox=tuple(REGION.total_bounds),
        region_sha256=file_sha256(region_file),
        region_source=region_file,
        enforce_min_years=False,
    )
    out = capsys.readouterr().out
    assert "chirps: period 1995-01-01..2014-12-31" in out
    assert "extracted period" not in out


def test_reused_store_label_names_own_and_foreign_stores(tmp_path):
    from blueearth_cst.climate_analysis.extract_historical_climate import (
        reused_store_label,
    )

    historical = tmp_path / "default" / "outputs" / "data" / "climate" / "historical"
    target = historical / "era5_20060101_20211231" / "extract_historical.nc"
    own = historical / "era5_19910101_20201231"
    assert reused_store_label(own, target) == own.resolve().as_posix()
    foreign = tmp_path / "other" / "outputs" / "data" / "climate" / "historical" / "x"
    assert reused_store_label(foreign, target) == "other/outputs/x"


def test_interval_end_store_slices_like_a_fresh_yearly_file_read(tmp_path, region_file):
    """era5 yearly netCDFs label a day at its end: a 1991..2020 window is read
    as the stamps 1991-01-02..2021-01-01, and a 1995..2014 slice of it must
    equal a fresh read of 1995-01-02..2015-01-01, including its last stamp."""
    from blueearth_cst.climate_analysis.extract_historical_climate import (
        write_reused_store,
    )
    from blueearth_cst.shared.provenance import file_sha256

    catalog = _catalog(tmp_path / "catalog.yml", "x")
    source = tmp_path / "default" / "outputs"
    store = source / "models/hydrology/source_forcing/era5_19910101_20201231"
    _write_fresh(
        _dataset("1991-01-02", "2021-01-01"),
        store / "extract_historical.nc",
        region_file,
        time_units="days since 1991-01-02",
    )
    data_reuse.write_store_record(store, _record(catalog, "1991", "2020"))
    target = tmp_path / "trial" / "store"
    fresh = _write_fresh(
        _dataset("1995-01-02", "2015-01-01"),
        target / "fresh.nc",
        region_file,
        time_units="days since 1995-01-02",
    )

    found, slice_start, _ = _find([source], _record(catalog))
    sliced = target / "extract_historical.nc"
    write_reused_store(
        found,
        sliced,
        starttime="1995-01-01T00:00:00",
        endtime="2014-12-31T00:00:00",
        clim_source="era5",
        bbox=tuple(REGION.total_bounds),
        region_sha256=file_sha256(region_file),
        region_source=region_file,
        slice_start=slice_start,
        enforce_min_years=False,
    )

    assert netcdf_content_sha256(sliced) == netcdf_content_sha256(fresh)


def test_a_schema_2_record_is_never_matched(tmp_path, region_file):
    catalog = _catalog(tmp_path / "catalog.yml", "x")
    source = tmp_path / "v2" / "outputs"
    old = dict(_record(catalog, "1991", "2020"), schema="climate-store-record/2")
    old.pop("method")
    old["code"] = "18d24a1f"
    _store(
        source,
        "era5_19910101_20201231",
        _dataset("1991-01-02", "2020-12-31"),
        old,
        region_file,
    )
    found, _, reasons = _find([source], _record(catalog))
    assert found is None
    assert reasons == [
        "v2/outputs/era5_19910101_20201231: schema-2 record of unlisted extraction code"
    ]


def test_raw_slice_candidates_list_existing_source_slices_in_order(tmp_path):
    """Which candidate serves is decided by the fetch (test_fetch_raw_reuse)."""
    own = tmp_path / "trial" / "outputs"
    raw = Path(
        "data/climate/projections/cmip6/raw/cmip6_INM_INM-CM5-0_ssp245_r1i1p1f1.nc"
    )
    first, second = tmp_path / "a" / "outputs", tmp_path / "b" / "outputs"
    for project in (first, second):
        (project / raw).parent.mkdir(parents=True)
        (project / raw).write_text("slice", encoding="utf-8")

    candidates = data_reuse.raw_slice_candidates(
        [first, second, tmp_path / "c"], own, own / raw
    )

    assert candidates == [first / raw, second / raw]


def test_raw_slice_candidates_include_a_staged_sources_root(tmp_path):
    """A case's shared/sources/ keeps stage_cmip6.py slices without data/ (t069).

    On Gabon-Ntoum its 395 staged slices carried the very digests WF2 then
    fetched again for hours, because only project folders were searched.
    """
    own = tmp_path / "trial" / "outputs"
    name = "cmip6_INM_INM-CM5-0_ssp245_r1i1p1f1.nc"
    raw = Path("data/climate/projections/cmip6/raw") / name
    sources = tmp_path / "shared" / "sources"
    staged = sources / "climate/projections/cmip6/raw" / name
    staged.parent.mkdir(parents=True)
    staged.write_text("slice", encoding="utf-8")
    # The project's own tree keeps its data/ layout: a project folder named
    # climate/ is not a staged-sources tree.
    (own / "climate/projections/cmip6/raw").mkdir(parents=True)
    (own / "climate/projections/cmip6/raw" / name).write_text("x", encoding="utf-8")

    assert data_reuse.raw_slice_candidates([sources], own, own / raw) == [staged]


def test_record_round_trips(tmp_path):
    catalog = _catalog(tmp_path / "catalog.yml", "x")
    record = _record(catalog)
    path = data_reuse.write_store_record(tmp_path / "store", record)
    assert json.loads(path.read_text(encoding="utf-8")) == record
    # `coordinates` is recorded by source extracts only (t069).
    assert set(data_reuse.MATCH_FIELDS) - {"coordinates"} <= set(record)


def test_project_label_names_trial_and_project_dir(tmp_path):
    path = (
        tmp_path / "gabon" / "v2" / "outputs" / "data" / "climate" / "historical" / "x"
    )
    assert data_reuse.project_label(path) == "v2/outputs"


# --- t055: one store per readable name -----------------------------------------

_FOLDER_RECORD = {
    "schema": data_reuse.RECORD_SCHEMA,
    "method": {"producer": "historical-extraction", "revision": 3},
    "clim_source": "eobs",
    "forcing_required": True,
    "extraction_fingerprint": "e030506b0ca5" + "0" * 52,
    "bindings": {},
    "window": {"start": "2006-01-01T00:00:00", "end": "2021-12-31T00:00:00"},
}


def _folder(root: Path, name: str, record=_FOLDER_RECORD, payload=b"old") -> Path:
    """A complete store: data, mask and record (no netCDF needed here)."""
    store = root / name
    store.mkdir(parents=True)
    (store / "extract_historical.nc").write_bytes(payload)
    (store / "basin_cells.csv").write_bytes(b"cells")
    data_reuse.write_store_record(store, record)
    return store


def _previous(store: Path) -> Path:
    return store.parent / data_reuse.PREVIOUS_DIR / store.name


def test_a_replaced_store_survives_a_failed_job_and_is_restored(tmp_path):
    """Snakemake removes a failed job's outputs; the kept links restore them."""
    store = _folder(tmp_path, "eobs_20060101_20211231_eobs_full_external")
    data_reuse.retain_previous_store(store)
    kept = _previous(store) / "extract_historical.nc"
    assert kept.read_bytes() == b"old"
    for name in ("extract_historical.nc", "basin_cells.csv"):
        (store / name).unlink()  # the failed job's cleanup
    data_reuse.retain_previous_store(store)
    assert (store / "extract_historical.nc").read_bytes() == b"old"
    assert data_reuse._read_record(store) == _FOLDER_RECORD
    # Kept again for this job, until its record is written.
    assert kept.is_file()


def test_an_incomplete_kept_store_is_dropped_not_restored(tmp_path):
    store = _folder(tmp_path, "eobs_20060101_20211231")
    data_reuse.retain_previous_store(store)
    (_previous(store) / data_reuse.RECORD_RELPATH).unlink()
    for name in ("extract_historical.nc", "basin_cells.csv"):
        (store / name).unlink()
    data_reuse.retain_previous_store(store)
    assert not (store / "extract_historical.nc").exists()
    assert not _previous(store).exists()


def test_without_hard_links_the_store_is_left_unprotected(
    tmp_path, monkeypatch, capsys
):
    store = _folder(tmp_path, "eobs_20060101_20211231")

    def refuse(src, dst):
        raise OSError(1, "Operation not permitted")

    monkeypatch.setattr(data_reuse.os, "link", refuse)
    data_reuse.retain_previous_store(store)
    assert not _previous(store).exists()
    assert (store / "extract_historical.nc").read_bytes() == b"old"
    assert "not protected against a failed replacement" in capsys.readouterr().out


def test_the_new_record_drops_the_kept_store_and_names_the_replacement(
    tmp_path, capsys
):
    store = _folder(tmp_path, "eobs_20060101_20211231")
    data_reuse.retain_previous_store(store)
    longer = {**_FOLDER_RECORD, "window": {**_FOLDER_RECORD["window"], "end": "x"}}
    (store / "extract_historical.nc").unlink()
    (store / "extract_historical.nc").write_bytes(b"new")
    data_reuse.write_store_record(store, longer)
    assert not _previous(store).exists()
    assert (store / "extract_historical.nc").read_bytes() == b"new"
    assert "Replaced the previous eobs_20060101_20211231 store" in (
        capsys.readouterr().out
    )


def test_the_forcing_sets_digest_named_folder_is_removed_once(tmp_path, capsys):
    """Rebuilt from the record; a folder of another recipe stays."""
    legacy = _folder(tmp_path, "eobs_20060101_20211231_e030506b0ca5_external")
    other = {**_FOLDER_RECORD, "extraction_fingerprint": "f" * 64}
    unrelated = _folder(tmp_path, "eobs_20060101_20211231_ffffffffffff", other)
    external = {**_FOLDER_RECORD, "external": {"prepared_store_dir": "/data/eobs"}}
    data_reuse.write_store_record(legacy, external)
    store = _folder(tmp_path, "eobs_20060101_20211231_eobs_full_external", external)
    assert not legacy.exists()
    assert unrelated.is_dir()
    assert (store / "extract_historical.nc").is_file()
    assert "Removed eobs_20060101_20211231_e030506b0ca5_external" in (
        capsys.readouterr().out
    )


def test_a_served_store_changed_while_read_refuses_the_record(tmp_path):
    """A reuse sibling replaced mid-read is not a silent new source."""
    sibling = _folder(tmp_path / "other", "eobs_20060101_20211231")
    matched = data_reuse._record_text(sibling)
    data_reuse.write_store_record(
        sibling, {**_FOLDER_RECORD, "extraction_fingerprint": "f" * 64}
    )
    data_reuse._SERVED[:] = [(sibling, matched)]
    own = tmp_path / "own" / "eobs_20060101_20211231"
    own.mkdir(parents=True)
    with pytest.raises(ValueError, match="changed while it was read"):
        data_reuse.write_store_record(own, _FOLDER_RECORD)
    assert not (own / data_reuse.RECORD_RELPATH).exists()
    data_reuse._SERVED.clear()


def test_two_forcing_sets_on_one_store_folder_are_refused():
    from blueearth_cst.shared.named_forcing_producers import store_key_owners

    climate = {
        "forcings": {
            "obs": {
                "selected": "eobs",
                "forcing": {
                    "temp_pet_source": "eobs",
                    "orography_source": "eobs_orography",
                },
                "prepared_store_dir": "/data/eobs",
            },
            "obs_external": {
                "selected": "eobs",
                "forcing": {"pet": {"method": "makkink"}},
            },
        }
    }
    with pytest.raises(ValueError, match=r"forcings\.obs and climate\.forcings"):
        store_key_owners(climate)
    climate["forcings"].pop("obs_external")
    assert store_key_owners(climate) == {"obs": "eobs_<window>_obs_external"}
