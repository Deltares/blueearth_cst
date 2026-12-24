"""Declared project layout (`blueearth_cst.shared.layout_paths`, t017 step 1)."""

import ast
import re
from pathlib import Path

import pytest

from blueearth_cst.shared import layout_paths as L

MODULE = Path(L.__file__)
DECLARED = L.declarations()

#: Names that probe each grammar's edges; owners decide which are valid.
CANDIDATES = (
    "a",
    "a1",
    "1a",
    "_a",
    "a_b",
    "a-b",
    "default",
    "showcase_stochastic_01",
    "crop-water",
    "crop_water",
    "A",
    "a" * 32,
    "a" * 33,
    "a" * 64,
    "a" * 65,
)


def test_module_imports_no_repository_code():
    tree = ast.parse(MODULE.read_text(encoding="utf-8"))
    imported = {
        alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        (node.module or "").split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
    }
    assert "blueearth_cst" not in imported


def test_digest_length_matches_provenance():
    from blueearth_cst.shared.provenance import SHORT_DIGEST_CHARS

    assert L.SHORT_DIGEST_CHARS == SHORT_DIGEST_CHARS


def _owner_accepts(check, name: str) -> bool:
    try:
        check(name)
    except (ValueError, TypeError):
        return False
    return True


def _owners():
    from blueearth_cst.experiment.indicator_sets import (
        SET_ID_MAX_LENGTH,
        SET_ID_PATTERN,
    )
    from blueearth_cst.shared.named_forcings import FORCING_ID
    from blueearth_cst.shared.snake_utils import (
        _EXPERIMENT_NAME_MAX_LEN,
        _EXPERIMENT_NAME_RE,
    )

    def set_id(name):
        if len(name) > SET_ID_MAX_LENGTH or not SET_ID_PATTERN.fullmatch(name):
            raise ValueError(name)

    def recipe(name):
        if not FORCING_ID.fullmatch(name):
            raise ValueError(name)

    def experiment(name):
        if len(name) > _EXPERIMENT_NAME_MAX_LEN or not _EXPERIMENT_NAME_RE.match(name):
            raise ValueError(name)

    return {
        "set_id": set_id,
        "recipe": recipe,
        "experiment_name": experiment,
    }


@pytest.mark.parametrize("grammar", ["set_id", "recipe", "experiment_name"])
def test_grammar_accepts_every_name_its_owner_accepts(grammar):
    check = _owners()[grammar]
    pattern = re.compile(L.GRAMMARS[grammar])
    rejected = [
        name
        for name in CANDIDATES
        if _owner_accepts(check, name) and not pattern.fullmatch(name)
    ]
    assert not rejected


def test_declarations_are_unique_and_typed():
    paths = [item.path for item in DECLARED]
    assert len(paths) == len(set(paths))
    assert {item.kind for item in DECLARED} <= set(L.KINDS)
    assert {item.unit for item in DECLARED} == set(L.UNITS)


def test_unknown_fields_and_kinds_are_refused():
    with pytest.raises(ValueError, match="unknown field"):
        L.Declaration("wf1", "models/{nope}/x", "product")
    with pytest.raises(ValueError, match="unknown kind"):
        L.Declaration("wf1", "models/x", "work")


def test_bound_fields_take_caller_values():
    bound = L.bind(
        DECLARED, clim_project="cmip6", experiments=["b", "a"], model_name="wflow_x"
    )
    patterns = [pattern for _, pattern in bound]
    assert any(p.fullmatch("models/hydrology/wflow_x/staticmaps.nc") for p in patterns)
    assert not any(
        p.fullmatch("models/hydrology/wflow/staticmaps.nc") for p in patterns
    )
    assert any(p.fullmatch("experiments/a/experiment.yml") for p in patterns)
    assert any(p.fullmatch("experiments/b/experiment.yml") for p in patterns)
    assert not any(p.fullmatch("experiments/c/experiment.yml") for p in patterns)
    scoped = sum("{experiment}" in item.path for item in DECLARED)
    assert len(bound) == len(DECLARED) + scoped


def test_a_missing_binding_is_an_error():
    item = next(item for item in DECLARED if "{experiment}" in item.path)
    with pytest.raises(KeyError):
        item.pattern({"clim_project": "cmip6", "model": "wflow"})


@pytest.mark.parametrize(
    ("path", "rel", "matches"),
    [
        ("a/{x|y}.csv", "a/y.csv", True),
        ("a/{x|y}.csv", "a/xy.csv", False),
        ("a/{?b/}c", "a/c", True),
        ("a/{?b/}c", "a/b/c", True),
        ("a/open/", "a/open/x/y", True),
        ("a/open/", "a/open", False),
        ("a/f.nc", "a/fxnc", False),
    ],
)
def test_template_syntax(path, rel, matches):
    pattern = re.compile(L.Declaration("wf1", path, "product").pattern({}))
    assert bool(pattern.fullmatch(rel)) is matches


#: Today's R10 placement violations, removed by the t017 migration step named
#: beside each group. The ratchet fails on a new violation and on a fixed one
#: still listed, so this set only shrinks.
KNOWN_MISPLACED = {
    # WF1
    "models/hydrology/{model}/wflow_sbm.toml.grid.toml",
    "models/hydrology/{model}/wflow_sbm_{recipe}.toml.grid.toml",
    # WF3 (R7)
    "scenarios/_engine/data/{hex12}/config/sources/{segment}",
    "scenarios/_engine/data/{hex12}/config/{?catalogs/}{segment}",
    "scenarios/_engine/data/{hex12}/weathergenr/{weathergenr_input|weather_generation_input}.yml",
    "scenarios/_engine/data/{hex12}/{scenario_run_lookup|perturbation_lookup}.csv",
    "scenarios/_engine/data/{hex12}/weathergenr/output/{sim_dates|resampled_dates}.csv",
    "scenarios/_engine/data/{hex12}/weathergenr/output/{ensemble_check|fit_summary}.csv",
    "scenarios/_engine/data/{hex12}/series/{run}.nc",
    "scenarios/_engine/data/{hex12}/weathergenr/output/{run}.nc",
    "scenarios/_engine/data/{hex12}/weathergenr/{?evaluation/}plots/{segment}.{png|pdf}",
    # WF4 (R9, R11, R17)
    "experiments/{experiment}/_engine/indicator_sets/{hex12}/data/{indicator_table}.csv",
}


def test_no_new_misplaced_kind():
    found = {item.path for item in L.misplaced(DECLARED)}
    assert not found - KNOWN_MISPLACED, (
        "a machine file in a readable folder, or the reverse"
    )


def test_fixed_placements_leave_the_known_list():
    found = {item.path for item in L.misplaced(DECLARED)}
    assert not KNOWN_MISPLACED - found, "remove fixed entries from KNOWN_MISPLACED"


@pytest.mark.parametrize(
    ("path", "kind", "flagged"),
    [
        ("x/_engine/a.json", "record", False),
        ("x/a.json", "record", True),
        ("x/_engine/a.csv", "product", True),
        ("logs/a.log", "log", False),
        ("x/a.log", "log", True),
        ("x/hydromt.log", L.ENGINE_OWNED, False),
    ],
)
def test_placement_rule(path, kind, flagged):
    item = L.Declaration("wf1", path, kind)
    assert (L.misplaced([item]) == [item]) is flagged


@pytest.mark.parametrize(
    "path",
    [
        "data/climate/historical/eobs_20060101_20211231_eobs_full_external",
        "data/climate/historical/era5_19810101_20201231/extract_historical.nc",
        "experiments/stress_test_02/simulations/run_0001/output_q.csv",
        "data/climate/projections/cmip6/raw/NOAA-GFDL_GFDL-ESM4_ssp585.nc",
        "scenarios/_engine/data/e030506b0ca5/inputs/historical.nc",
        "logs/2026-11-30_19-12-52Z__all-workflows/wf3.log",
        "logs/2026-11-30_19-12-52Z__wf3/_parts/wf3-0123456789abcdef0123456789abcdef/x",
        "data/climate/historical/deadbeef_20000101_20201231",
    ],
)
def test_readable_names_pass_the_digest_guard(path):
    assert L.require_readable_name(path, "test") == path


@pytest.mark.parametrize(
    ("path", "token"),
    [
        (
            "data/climate/historical/eobs_20060101_20211231_e030506b0ca5_external",
            "e030506b0ca5",
        ),
        ("data/climate/ancillary/era5/77aa8f51a556/era5_orography.nc", "77aa8f51a556"),
        ("config/build_model/catalogs/settings-0a1b2c3d4e5f.yml", "0a1b2c3d4e5f"),
        ("logs/2026-11-30_19-12-52Z__wf3__0123456789ab", "0123456789ab"),
        ("logs/wf3_generate_scenarios_ABCDEF012345.log", "ABCDEF012345"),
    ],
)
def test_digest_like_tokens_are_refused(path, token):
    assert L.digest_tokens(path) == [token]
    with pytest.raises(ValueError, match=token):
        L.require_readable_name(path, "test")


def test_historical_store_key_spellings():
    window = "20060101_20211231"
    assert L.historical_store_key("era5", window) == "era5_20060101_20211231"
    assert (
        L.historical_store_key("eobs", window, forcing_name="eobs_full", external=True)
        == "eobs_20060101_20211231_eobs_full_external"
    )
    assert L.historical_store_key("eobs", window, external=True) == (
        "eobs_20060101_20211231_external"
    )
    with pytest.raises(ValueError, match="digest-like"):
        L.historical_store_key("eobs", window, forcing_name="set_0a1b2c3d4e")


#: Declarations outside `_engine/` that still carry a digest field, with why.
#: None is minted by a current producer except the bare-Snakemake WF3 logs.
DIGEST_NAMED_EXCEPTIONS = {
    "logs/wf3_generate_scenarios_{hex12}.log": "bare-Snakemake WF3 log, by request",
    "logs/.wf3_generate_scenarios_{hex12}.log.tally": "its warning tally",
    "logs/benchmarks/wf3_benchmarks_{hex12}.md": "its benchmark table",
    "data/climate/ancillary/{slug}/{hex12}/{netcdf_name}.nc": (
        "pre-t055 orography copies that retained experiments reference"
    ),
    "experiments/{experiment}/results/indicator_sets/{hex12}/{indicator_table}.csv": (
        "pre-named indicator-set results, read only"
    ),
}


def test_no_declaration_outside_engine_names_a_digest():
    """A new declared path outside `_engine/` with a digest field fails here."""
    digest_fields = {"hex12", "hex32", "hex64"}
    named = {
        item.path
        for item in DECLARED
        if not item.in_engine
        and "_parts/" not in item.path
        and digest_fields & set(L._FIELD.findall(item.path))
    }
    assert named == set(DIGEST_NAMED_EXCEPTIONS)


def test_previous_store_links_are_declared_engine_pins():
    """A failed job's kept store is machine state, never a store or orphan."""
    path = (
        "data/climate/historical/_engine/previous/era5_20000101_20201231/"
        "_engine/extraction_record.json"
    )
    kinds = {
        item.kind
        for item, pattern in L.bind(DECLARED, clim_project="cmip6", experiments=[])
        if pattern.fullmatch(path)
    }
    assert kinds == {"pin"}
