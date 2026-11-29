"""Delta collections from a user change-factor file (``delta_change.factors_path``).

The factor file is written here, not by a toolbox writer: two models and one
window of monthly changes on the historical fixture's cells. It is admitted
by the change-factor contract and adapted to the WF2 member-grid schema, so
mapping, the dry-reference policy and publication are WF2's own. No
projection analysis product exists in the project.
"""

import json

import numpy as np
import pytest
import xarray as xr
import yaml

from blueearth_cst.experiment.delta_scenarios import (
    generate_collection,
    read_delta_collection,
    validate_settings,
)
from tests.test_delta_wf2 import STORE, era5_historical

FACTORS = "data/factors/user_factors.nc"
#: The toolbox's default dry threshold (mm/day), used without a declared one.
THRESHOLD = 0.1


def factor_dataset(*, lon=(0.0, 1.0), units="1", dry=None, reference=None, future=None):
    """Two runs (models A and B), one window, on the historical 2x2 cells.

    ``dry`` withholds the ratio of cell (1, 1) in months 1-2 of run A;
    ``reference`` and ``future`` then give that cell's monthly means.
    """
    import hydromt  # noqa: F401

    month = np.arange(1, 13)
    temp = np.stack([1.0 + month / 12, 2.0 + month / 12])[:, :, None, None] * np.ones(
        (1, 1, 2, 2)
    )
    ratio = np.stack([1.0 + month / 100, 0.9 + month / 200])[
        :, :, None, None
    ] * np.ones((1, 1, 2, 2))
    variables = {
        "temp_change": (
            ("run", "month", "latitude", "longitude"),
            temp,
            {"units": "K"},
        ),
        "precip_change": (
            ("run", "month", "latitude", "longitude"),
            ratio if units == "1" else (ratio - 1) * 100,
            {"units": units},
        ),
    }
    if dry is not None:
        variables["precip_change"][1][0, :2, 1, 1] = np.nan
    for name, value in (("precip_reference", reference), ("precip_future", future)):
        if value is not None:
            field = np.full(ratio.shape, 3.0)
            field[0, :2, 1, 1] = value
            variables[name] = (
                ("run", "month", "latitude", "longitude"),
                field,
                {"units": "mm/day"},
            )
    ds = xr.Dataset(
        variables,
        coords={
            "run": [0, 1],
            "month": month,
            "latitude": [1.0, 0.0],
            "longitude": list(lon),
            "model": ("run", ["MODEL-A", "MODEL-B"]),
            "scenario": ("run", ["ssp370", "ssp370"]),
            "member": ("run", ["r1i1p1f1", "r1i1p1f1"]),
            "window_id": ("run", ["2041-2070", "2041-2070"]),
            "reference_start": ("run", [1985, 1985]),
            "reference_end": ("run", [2004, 2004]),
            "future_start": ("run", [2041, 2041]),
            "future_end": ("run", [2070, 2070]),
        },
    )
    ds.raster.set_crs(4326)
    return ds


def _project(tmp_path, factors, **settings):
    project = tmp_path / "project"
    store = project / STORE
    store.parent.mkdir(parents=True, exist_ok=True)
    era5_historical().to_netcdf(store)
    path = project / FACTORS
    path.parent.mkdir(parents=True, exist_ok=True)
    factors.to_netcdf(path)
    config = tmp_path / "delta.yml"
    config.write_text(
        yaml.safe_dump(
            {"schema_version": "delta-change/3", "factors_path": str(path), **settings}
        ),
        encoding="utf-8",
    )
    return project, config, {"path": store, "source": "era5"}


def _intent(manifest):
    return json.loads(manifest.with_name("collection_intent.json").read_text())


def test_a_factor_file_makes_a_delta_set_without_projection_analysis(tmp_path):
    factors = factor_dataset()
    project, config, binding = _project(tmp_path, factors)

    manifest = generate_collection(config, project, historical=binding)

    read_delta_collection(manifest)
    resolved = _intent(manifest)["settings"]
    folder = manifest.parent.parent
    assert folder.name == "delta-factors-2041-2070"
    assert "wf2" not in resolved and "projections" not in resolved
    assert resolved["external_factors"]["path"] == FACTORS
    assert resolved["historical_period"]["effective"] == ["1985-01-01", "2004-12-31"]
    assert [(m["model"], m["window_id"]) for m in resolved["members"]] == [
        ("MODEL-A", "2041-2070"),
        ("MODEL-B", "2041-2070"),
    ]
    with xr.open_dataset(folder / "delta/factors/run_4.nc") as retained:
        # Cell (0, 0) is outside the active historical domain: neutral there.
        np.testing.assert_allclose(
            retained["temp_offset"].values[:, 1, 1], factors["temp_change"][1, :, 1, 1]
        )
        np.testing.assert_allclose(
            retained["precip_ratio"].values[:, 0, 1],
            factors["precip_change"][1, :, 0, 1],
        )
        assert np.all(retained["precip_ratio"].values[:, 0, 0] == 1.0)
    assert generate_collection(config, project, historical=binding) == manifest


def test_percent_changes_equal_the_same_ratios(tmp_path):
    a = _project(tmp_path / "c", factor_dataset())
    b = _project(tmp_path / "d", factor_dataset(units="%"))
    ma = generate_collection(a[1], a[0], historical=a[2])
    mb = generate_collection(b[1], b[0], historical=b[2])
    with (
        xr.open_dataset(ma.parent.parent / "delta/factors/run_3.nc") as fa,
        xr.open_dataset(mb.parent.parent / "delta/factors/run_3.nc") as fb,
    ):
        np.testing.assert_allclose(fa["precip_ratio"], fb["precip_ratio"], rtol=1e-12)


def test_a_permitted_dry_gap_is_capped_and_recorded(tmp_path):
    factors = factor_dataset(dry=True, reference=0.05, future=0.08)
    project, config, binding = _project(
        tmp_path, factors, dry_reference={"policy": "cap", "max_change": 0.25}
    )

    manifest = generate_collection(config, project, historical=binding)

    (entry,) = _intent(manifest)["settings"]["external_factors"]["capped"]
    assert (entry["model"], entry["months"]) == ("MODEL-A", [1, 2])
    with xr.open_dataset(manifest.parent.parent / "delta/factors/run_3.nc") as kept:
        # future / reference = 1.6, limited to 1 + 0.25.
        np.testing.assert_allclose(kept["precip_ratio"].values[:2, 1, 1], 1.25)


def test_the_same_gap_is_refused_by_default(tmp_path):
    factors = factor_dataset(dry=True, reference=0.05, future=0.08)
    project, config, binding = _project(tmp_path, factors)

    with pytest.raises(ValueError, match="MODEL-A.*months 01, 02.*policy: cap"):
        generate_collection(config, project, historical=binding)


@pytest.mark.parametrize(
    ("factors", "check"),
    [
        (
            factor_dataset(dry=True, reference=2.0),
            "completeness: precip_change is missing",
        ),
        (factor_dataset(dry=True), "completeness: precip_change is missing"),
        (
            factor_dataset().drop_vars("temp_change"),
            "variables: missing \\['temp_change'\\]",
        ),
        (factor_dataset(units="mm/day"), "units: precip_change labelled 'mm/day'"),
        (factor_dataset().isel(month=slice(0, 11)), "time: month axis"),
        (
            factor_dataset().assign(precip_change=lambda ds: ds.precip_change * 30),
            "plausibility: precip_ratio spans",
        ),
        (factor_dataset(lon=(5.0, 6.0)), "does not cover every active historical"),
    ],
    ids=[
        "gap-under-a-wet-reference",
        "gap-without-reference",
        "missing-variable",
        "wrong-units",
        "short-year",
        "percent-read-as-ratio",
        "outside-extent",
    ],
)
def test_a_broken_factor_file_fails_a_named_check(tmp_path, factors, check):
    project, config, binding = _project(tmp_path, factors)

    with pytest.raises(ValueError, match=check):
        generate_collection(config, project, historical=binding)

    assert not (project / "scenarios").exists()


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (
            {"factors_path": "f.nc", "projections": {"ensemble": "cmip6"}},
            "exactly one of projections",
        ),
        ({}, "exactly one of projections"),
        ({"factors_path": "f.nc", "pet": {"mode": "projection_ratio"}}, "PET ratio"),
        ({"factors_path": ""}, "nonempty file path"),
    ],
)
def test_factors_path_settings_are_validated(settings, message):
    with pytest.raises(ValueError, match=message):
        validate_settings({"schema_version": "delta-change/3", **settings})


def test_authored_factors_path_keeps_its_shape_and_refuses_wf2_keys():
    from blueearth_cst.shared.generation_config import internal_delta_settings

    assert internal_delta_settings({"factors_path": "f.nc"}) == {
        "factors_path": "f.nc",
        "schema_version": "delta-change/3",
    }
    with pytest.raises(ValueError, match="future_periods.*factors_path"):
        internal_delta_settings({"factors_path": "f.nc", "future_periods": ["mid"]})


def test_factors_path_resolves_beside_the_generation_file(tmp_path):
    from blueearth_cst.shared.config_paths import resolve_workflow_paths

    body = {"method": "delta_change", "delta_change": {"factors_path": "data/f.nc"}}
    resolved = resolve_workflow_paths(
        body,
        tmp_path / "project_config_generate_scenarios.yml",
        "generate_scenarios",
        3,
    )

    assert (
        resolved["delta_change"]["factors_path"] == (tmp_path / "data/f.nc").as_posix()
    )
