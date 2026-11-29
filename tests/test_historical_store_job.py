"""Cache-first store jobs: covering stores are sliced without opening a source.

The job body both store writers run (``run_store_job``) is driven directly
against synthetic sources, and every HydroMT raster read is counted through a
patched ``DataCatalog.get_rasterdataset``. Snakemake scheduling cannot show
this: a rerun job is scheduled either way, and what matters is whether it
reads the sources.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import geopandas as gpd
import hydromt
import pytest
import xarray as xr
from shapely.geometry import box

from blueearth_cst.climate_analysis.extract_historical_climate import (
    _extract_from_sources,
    run_store_job,
)
from blueearth_cst.shared import data_reuse
from tests.test_historical_footprints import END, LARGE, SMALL, START, build_sources

STORE = "chirps_20000101_20000112"


@pytest.fixture(scope="module")
def catalog(tmp_path_factory):
    return build_sources(tmp_path_factory.mktemp("sources"))


@pytest.fixture
def reads(monkeypatch):
    """Names of every catalog source read, in order."""
    calls = []
    original = hydromt.DataCatalog.get_rasterdataset

    def counted(self, data_like, *args, **kwargs):
        calls.append(data_like)
        return original(self, data_like, *args, **kwargs)

    monkeypatch.setattr(hydromt.DataCatalog, "get_rasterdataset", counted)
    return calls


def _job(project: Path, catalog: Path, bbox, *, reuse_from=()):
    """A default-CHIRPS store job of ``project`` for the region ``bbox``."""
    region = project / "data" / "spatial" / "geoms" / "region.geojson"
    region.parent.mkdir(parents=True, exist_ok=True)
    gpd.GeoDataFrame(geometry=[box(*bbox)], crs=4326).to_file(region)
    store = project / data_reuse.HISTORICAL_STORE_DIR / STORE
    store.mkdir(parents=True, exist_ok=True)
    return SimpleNamespace(
        params=SimpleNamespace(
            clim_source="chirps",
            starttime=START,
            endtime=END,
            hydrography="merit_hydro_ihu",
            enforce_min_years=False,
        ),
        input=SimpleNamespace(region_geojson=str(region), catalog=str(catalog)),
        output=SimpleNamespace(
            climate_nc=str(store / "extract_historical.nc"),
            basin_cells=str(store / "basin_cells.csv"),
            oro_nc=str(store / "orography.nc"),
        ),
        config={"project": {"reuse_data_from": [str(path) for path in reuse_from]}},
    )


def _run(sm):
    run_store_job(sm, _extract_from_sources)
    return Path(sm.output.climate_nc).parent


def _assert_same_store(got: Path, want: Path):
    for name in ("extract_historical.nc", "orography.nc"):
        with xr.open_dataset(got / name) as a, xr.open_dataset(want / name) as b:
            xr.testing.assert_identical(a.load(), b.load())
    assert (got / "basin_cells.csv").read_text() == (
        want / "basin_cells.csv"
    ).read_text()


def test_a_rerun_after_a_script_edit_reads_no_source(tmp_path, catalog, reads):
    sm = _job(tmp_path / "trial" / "outputs", catalog, SMALL)
    store = _run(sm)
    assert reads, "the first run must extract"
    before = {p.name: p.stat().st_mtime_ns for p in store.iterdir() if p.is_file()}
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    for name in ("extract_historical.nc", "orography.nc", "basin_cells.csv"):
        (snapshot / name).write_bytes((store / name).read_bytes())
    reads.clear()

    _run(sm)

    assert reads == []
    _assert_same_store(store, snapshot)
    after = {p.name: p.stat().st_mtime_ns for p in store.iterdir() if p.is_file()}
    assert all(after[name] >= before[name] for name in before)
    record = json.loads((store / data_reuse.RECORD_RELPATH).read_text())
    assert record["schema"] == data_reuse.RECORD_SCHEMA
    assert not any(path.name.endswith(".part") for path in store.iterdir())


def test_a_region_change_inside_the_store_reads_no_source(tmp_path, catalog, reads):
    project = tmp_path / "trial" / "outputs"
    _run(_job(project, catalog, LARGE))
    reads.clear()

    store = _run(_job(project, catalog, SMALL))

    assert reads == []
    fresh = _run(_job(tmp_path / "fresh" / "outputs", catalog, SMALL))
    _assert_same_store(store, fresh)


def test_an_enlarged_region_extracts(tmp_path, catalog, reads):
    project = tmp_path / "trial" / "outputs"
    _run(_job(project, catalog, SMALL))
    reads.clear()

    _run(_job(project, catalog, LARGE))

    assert "chirps" in reads


def test_a_sibling_trial_store_serves_another_polygon(tmp_path, catalog, reads):
    sibling = tmp_path / "v2" / "outputs"
    _run(_job(sibling, catalog, LARGE))
    reads.clear()

    store = _run(
        _job(tmp_path / "v3" / "outputs", catalog, SMALL, reuse_from=[sibling])
    )

    assert reads == []
    fresh = _run(_job(tmp_path / "fresh" / "outputs", catalog, SMALL))
    _assert_same_store(store, fresh)


def test_a_schema_2_sibling_store_is_not_reused(tmp_path, catalog, reads):
    sibling = tmp_path / "v2" / "outputs"
    sibling_store = _run(_job(sibling, catalog, LARGE))
    path = sibling_store / data_reuse.RECORD_RELPATH
    record = json.loads(path.read_text())
    record.update(schema="climate-store-record/2", code="18d24a1f")
    record.pop("method")
    path.write_text(json.dumps(record))
    reads.clear()

    _run(_job(tmp_path / "v3" / "outputs", catalog, SMALL, reuse_from=[sibling]))

    assert "chirps" in reads


def test_a_failed_extraction_leaves_no_partial_files(tmp_path, catalog, reads):
    sm = _job(tmp_path / "trial" / "outputs", catalog, SMALL)
    store = _run(sm)

    def broken(sm, region, climate_nc, oro_nc):
        Path(climate_nc).write_bytes(b"partial")
        raise OSError("source unavailable")

    sm.params.starttime = "1999-01-01T00:00:00"  # the stored window no longer covers
    with pytest.raises(OSError, match="source unavailable"):
        run_store_job(sm, broken)
    assert not any(path.name.endswith(".part") for path in store.iterdir())
    # The job itself leaves the kept store and its record untouched. Under
    # Snakemake 9.6.2 failed-job cleanup still deletes the update() outputs.
    assert (store / "extract_historical.nc").read_bytes() != b"partial"
    assert (store / data_reuse.RECORD_RELPATH).is_file()
