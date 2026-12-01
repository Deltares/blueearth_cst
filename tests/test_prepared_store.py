"""Prepared stores of unknown lineage: admitted by contract, labelled external.

A forcing set's ``prepared_store_dir`` names an existing store directory. The
store job admits it over the current region and window and slices it without
reading a catalog source; its record says external and carries no method
revision, so no toolbox request ever reuses the result. Fixtures are written
here: a store extracted by the job, then copied with its record removed or
rewritten as an unknown schema-2 code (the t043 shape), and broken one feature
at a time.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import hydromt
import pytest
import xarray as xr

from blueearth_cst.shared import data_reuse
from blueearth_cst.shared.provenance import file_sha256
from tests.test_historical_footprints import build_sources
from tests.test_historical_store_job import (
    LARGE,
    SMALL,
    _as_schema_2,
    _assert_same_store,
    _job,
    _run,
)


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


UNKNOWN_CODE = "18d24a1f" + "0" * 56


def _prepared(tmp_path: Path, catalog: Path, *, bbox=LARGE, schema_2=False) -> Path:
    """A store copied out of a project, without (or with an unknown) record."""
    store = _run(_job(tmp_path / "t043" / "outputs", catalog, bbox, clim_source="era5"))
    if schema_2:
        _as_schema_2(store, catalog, UNKNOWN_CODE)
    prepared = tmp_path / "prepared"
    shutil.copytree(store, prepared)
    if not schema_2:
        shutil.rmtree(prepared / "_engine")
    return prepared


def _prepared_job(project: Path, catalog: Path, bbox, prepared: Path, **kwargs):
    sm = _job(project, catalog, bbox, clim_source="era5", **kwargs)
    sm.params.prepared_store_dir = str(prepared)
    return sm


def test_a_record_removed_store_is_admitted_without_reads(tmp_path, catalog, reads):
    prepared = _prepared(tmp_path, catalog)
    reads.clear()

    store = _run(_prepared_job(tmp_path / "v3" / "outputs", catalog, SMALL, prepared))

    assert reads == []
    fresh = _run(
        _job(tmp_path / "fresh" / "outputs", catalog, SMALL, clim_source="era5")
    )
    _assert_same_store(store, fresh)
    record = json.loads((store / data_reuse.RECORD_RELPATH).read_text())
    assert record["method"] == data_reuse.EXTERNAL_METHOD
    assert record["bindings"] == {}
    assert record["external"]["climate_sha256"] == file_sha256(
        prepared / "extract_historical.nc"
    )


def test_the_t043_shape_is_admitted_only_as_a_prepared_store(tmp_path, catalog, reads):
    prepared = _prepared(tmp_path, catalog, schema_2=True)
    reads.clear()

    # As a reuse source its unknown schema-2 code is refused: the job extracts.
    _run(
        _job(
            tmp_path / "v3" / "outputs",
            catalog,
            SMALL,
            clim_source="era5",
            reuse_from=[tmp_path / "t043" / "outputs"],
        )
    )
    assert "era5" in reads
    reads.clear()

    _run(_prepared_job(tmp_path / "v4" / "outputs", catalog, SMALL, prepared))
    assert reads == []


def test_an_external_store_is_never_reused_as_a_toolbox_store(tmp_path, catalog, reads):
    prepared = _prepared(tmp_path, catalog)
    external = tmp_path / "v3" / "outputs"
    _run(_prepared_job(external, catalog, SMALL, prepared))
    reads.clear()

    _run(
        _job(
            tmp_path / "v4" / "outputs",
            catalog,
            SMALL,
            clim_source="era5",
            reuse_from=[external],
        )
    )

    assert "era5" in reads


def _drop_kout(path: Path) -> None:
    with xr.open_dataset(path) as ds:
        broken = ds.drop_vars("kout").load()
    broken.to_netcdf(path)


def _relabel_precip(path: Path) -> None:
    with xr.open_dataset(path) as ds:
        broken = ds.load()
    broken["precip"].attrs["units"] = "kg m-2 s-1"
    broken.to_netcdf(path)


def _kelvin(path: Path) -> None:
    with xr.open_dataset(path) as ds:
        broken = ds.load()
    broken["temp"] = broken["temp"] + 273.15
    broken["temp"].attrs["units"] = "K"
    broken.to_netcdf(path)


@pytest.mark.parametrize(
    ("bbox", "endtime", "corrupt", "check"),
    [
        (SMALL, None, _drop_kout, "variables: missing \\['kout'\\]"),
        (SMALL, None, _relabel_precip, "units: precip labelled"),
        (SMALL, None, _kelvin, "plausibility: temp spans"),
        (
            SMALL,
            "2000-01-20T00:00:00",
            None,
            "coverage: holds stamps 2000-01-02..2000-01-13",
        ),
        (LARGE, None, None, "coverage: does not hold the output cells"),
    ],
    ids=[
        "missing-variable",
        "wrong-units",
        "kelvin-values",
        "short-window",
        "outside-extent",
    ],
)
def test_a_broken_prepared_store_fails_a_named_check(
    tmp_path, catalog, reads, bbox, endtime, corrupt, check
):
    prepared = _prepared(tmp_path, catalog, bbox=SMALL)
    if corrupt is not None:
        corrupt(prepared / "extract_historical.nc")
    kwargs = {} if endtime is None else {"endtime": endtime}
    sm = _prepared_job(tmp_path / "v3" / "outputs", catalog, bbox, prepared, **kwargs)
    reads.clear()

    with pytest.raises(ValueError, match=check):
        _run(sm)

    assert reads == []
    store = Path(sm.output.climate_nc).parent
    assert not (store / "extract_historical.nc").exists()


UNVERIFIED = "Prepared store recipe not verified"


def _record_recipe(path: Path, recipe) -> None:
    """Stamp the extraction attribute the recipe route writes on ``path``."""
    with xr.open_dataset(path) as ds:
        stamped = ds.load()
    stamped.attrs["forcing_extraction"] = recipe.extraction_bytes().decode().strip()
    stamped.to_netcdf(path)


@pytest.mark.parametrize(
    ("recorded", "refusal"),
    [
        ({}, None),
        # Preparation-only: outside the extraction projection, never refuses.
        ({"press_correction": False, "temp_correction": False}, None),
        (
            {"temp_pet_source": "eobs", "orography_source": "eobs_orography"},
            "recipe: .*temp_pet_source store eobs, set era5",
        ),
    ],
    ids=["matching", "preparation-only", "other-companion"],
)
def test_a_recorded_recipe_must_match_the_forcing_set(
    tmp_path, catalog, capsys, recorded, refusal
):
    from blueearth_cst.shared.forcing_recipe import normalize_forcing_recipe

    prepared = _prepared(tmp_path, catalog, bbox=SMALL)
    _record_recipe(
        prepared / "extract_historical.nc", normalize_forcing_recipe("era5", recorded)
    )
    sm = _prepared_job(tmp_path / "v3" / "outputs", catalog, SMALL, prepared)

    if refusal is None:
        _run(sm)
    else:
        with pytest.raises(ValueError, match=f"prepared store .*prepared .*{refusal}"):
            _run(sm)
        assert not Path(sm.output.climate_nc).exists()
    assert UNVERIFIED not in capsys.readouterr().out


def test_an_unrecorded_store_is_admitted_with_one_notice(tmp_path, catalog, capsys):
    prepared = _prepared(tmp_path, catalog, bbox=SMALL)
    capsys.readouterr()

    _run(_prepared_job(tmp_path / "v3" / "outputs", catalog, SMALL, prepared))

    rows = [row for row in capsys.readouterr().out.splitlines() if UNVERIFIED in row]
    assert len(rows) == 1 and "no forcing_extraction attribute" in rows[0]


def test_the_germany_ruhr_store_refuses_e_obs_temperature():
    """The t056 case: an E-OBS-rain store with ERA5 companions."""
    from blueearth_cst.shared.data_admission import recorded_recipe_failures
    from blueearth_cst.shared.forcing_recipe import normalize_forcing_recipe

    stored = normalize_forcing_recipe("eobs", {"orography_source": "era5_orography"})
    attrs = {"forcing_extraction": stored.extraction_bytes().decode().strip()}
    e_obs_temperature = normalize_forcing_recipe(
        "eobs",
        {
            "temp_pet_source": "eobs",
            "orography_source": "eobs_orography",
            "pet": {"method": "makkink"},
        },
    )

    assert recorded_recipe_failures(attrs, stored) == ([], None)
    failures, unverified = recorded_recipe_failures(attrs, e_obs_temperature)
    assert unverified is None
    assert "temp_pet_source store era5, set eobs" in failures[0]

    # A precipitation-only store consumes no companion field.
    chirps = normalize_forcing_recipe("chirps")
    attrs = {"forcing_extraction": chirps.extraction_bytes().decode().strip()}
    uncorrected = normalize_forcing_recipe("chirps", {"temp_correction": False})
    assert recorded_recipe_failures(attrs, uncorrected, forcing_required=False) == (
        [],
        None,
    )
    failures, _ = recorded_recipe_failures(attrs, uncorrected)
    assert "temp_correction store True, set False" in failures[0]


def test_prepared_store_dir_stays_out_of_the_recipe():
    from blueearth_cst.shared.forcing_recipe import resolve_climate_forcing

    climate = {
        "sources": ["era5"],
        "forcing": {"precip_source": "era5", "prepared_store_dir": "/data/t043"},
    }
    resolved, recipe = resolve_climate_forcing(climate, required=True, notices=False)

    _, plain = resolve_climate_forcing(
        {"sources": ["era5"], "forcing": {"precip_source": "era5"}}, required=True
    )
    assert recipe == plain
    assert resolved["prepared_store_dir"] == "/data/t043"
    assert "forcing" not in resolved
    with pytest.raises(ValueError, match="prepared_store_dir"):
        resolve_climate_forcing(
            {
                "sources": ["era5"],
                "forcing": {"precip_source": "era5", "prepared_store_dir": ""},
            },
            required=True,
        )


def test_a_named_prepared_set_is_distinct_from_its_recipe():
    from blueearth_cst.shared.config_composition import _resolve_named_map

    declared = {
        "forcings": {
            "era5": {"precip_source": "era5"},
            "t043": {"precip_source": "era5", "prepared_store_dir": "/data/t043"},
        },
        "default_forcing": "era5",
        "sources": ["era5"],
        "window": {"start": 2000, "end": 2016},
    }
    resolved = _resolve_named_map(declared, None, validate=True)["forcings"]

    assert resolved["t043"] == {"selected": "era5", "prepared_store_dir": "/data/t043"}
    assert "prepared_store_dir" not in resolved["era5"]


def test_the_path_resolves_beside_the_project_file(tmp_path):
    from blueearth_cst.shared.config_paths import resolve_project_paths

    document = {
        "schema_version": 3,
        "climate": {
            "forcings": {
                "t043": {"precip_source": "era5", "prepared_store_dir": "../t043"}
            }
        },
    }
    resolved = resolve_project_paths(
        document, tmp_path / "trial" / "project_config.yml"
    )

    assert (
        Path(resolved["climate"]["forcings"]["t043"]["prepared_store_dir"])
        == (tmp_path / "t043").resolve()
    )


def test_the_store_rule_gets_its_own_folder_and_param(tmp_path):
    from blueearth_cst.shared.wf3_science import climate_store_rule

    window = {"start": 2000, "end": 2016}
    plain = climate_store_rule(tmp_path, "{}", "era5", window, "catalog.yml")
    prepared = climate_store_rule(
        tmp_path, "{}", "era5", window, "catalog.yml", prepared_store_dir=tmp_path / "x"
    )

    assert "prepared_store_dir" not in plain.params
    assert prepared.params["prepared_store_dir"] == str((tmp_path / "x").resolve())
    assert Path(prepared.store_dir).name == Path(plain.store_dir).name + "_external"


def test_one_external_store_per_dataset():
    from blueearth_cst.shared.config_composition import _resolve_named_map

    declared = {
        "forcings": {
            "era5": {"precip_source": "era5"},
            "a": {"precip_source": "era5", "prepared_store_dir": "/data/a"},
            "b": {
                "precip_source": "era5",
                "temp_correction": False,
                "prepared_store_dir": "/data/b",
            },
        },
        "default_forcing": "era5",
        "sources": ["era5"],
        "window": {"start": 2000, "end": 2016},
    }
    with pytest.raises(ValueError, match=r"forcings\.a and climate\.forcings\.b"):
        _resolve_named_map(declared, None, validate=True)


@pytest.mark.parametrize(
    ("others", "expected"),
    [
        ({}, ("/data/eobs", True)),
        (
            {
                "eobs": {
                    "precip_source": "eobs",
                    "temp_source": "eobs",
                    "orography_source": "eobs_orography",
                }
            },
            None,
        ),
    ],
)
def test_wf0_compares_a_source_only_external_sets_supply(others, expected):
    from blueearth_cst.shared.named_forcing_producers import external_store_supply

    climate = {
        "sources": ["era5", "eobs"],
        "forcings": {
            "era5": {"forcing": {"precip_source": "era5"}},
            "eobs_full": {
                "forcing": {
                    "precip_source": "eobs",
                    "temp_source": "eobs",
                    "orography_source": "eobs_orography",
                    "prepared_store_dir": "/data/eobs",
                }
            },
            **{name: {"forcing": recipe} for name, recipe in others.items()},
        },
    }
    supply = external_store_supply(climate, "eobs")
    if expected is None:
        assert supply is None
    else:
        assert supply[0] == "eobs_full"
        assert supply[2] == expected[0] and supply[1] is not None
    assert external_store_supply(climate, "era5") is None
