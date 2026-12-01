"""No digest names outside ``_engine/`` in any workflow's declared outputs (t055).

``layout_paths.require_readable_name`` refuses a digest-like name where a
producer mints one at run time. This sweep is the parse-time half: it composes
representative configurations, parses every workflow's DAG in-process and
checks every declared output, log and benchmark path under the project for a
digest-like token (``layout_paths.digest_tokens``). A new producer that names a
folder by a hash fails here, whichever workflow declares it.

WF3 parses in its source phase, as every in-process parse does, so the
generation-phase rules are swept by the declaration test in
``test_layout_paths.py`` instead.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from blueearth_cst.shared.config_composition import load_composed_config
from blueearth_cst.shared.layout_paths import digest_tokens
from tests.conftest import parse_workflow, set_forcings, write_config

pytestmark = pytest.mark.workflow_contract

REPO = Path(__file__).resolve().parents[1]
CONFIG_FN = REPO / "tests" / "project_config_fixture.yml"
MAKKINK = {"precip_source": "era5", "pet": {"method": "makkink"}}


def _forcings(cfg: dict, forcings: dict, default: str, tmp_path: Path) -> dict:
    cfg = set_forcings(cfg, [])
    cfg["climate"]["forcings"] = forcings
    cfg["climate"]["default_forcing"] = default
    if len(forcings) == 1:
        cfg["climate"].pop("default_forcing")
    build = cfg["workflows"].setdefault("build_model", {})
    if len(forcings) > 1:
        build["historical_forcings"] = sorted(forcings)
    return cfg


def _case(name: str, tmp_path: Path) -> Path:
    cfg = load_composed_config(CONFIG_FN)
    if name == "default":
        cfg = set_forcings(cfg, ["era5", "chirps"])
    elif name == "changed_extraction":
        cfg = _forcings(
            cfg, {"era5": {"precip_source": "era5"}, "dry": MAKKINK}, "dry", tmp_path
        )
    elif name == "prepared_store":
        prepared = tmp_path / "prepared"
        prepared.mkdir()
        external = {**MAKKINK, "prepared_store_dir": prepared.as_posix()}
        cfg = _forcings(
            cfg,
            {"era5": {"precip_source": "era5"}, "obs": external},
            "era5",
            tmp_path,
        )
    elif name == "single_changed":
        cfg = _forcings(cfg, {"dry": MAKKINK}, "dry", tmp_path)
    else:
        raise ValueError(name)
    return write_config(tmp_path / name, cfg)


def _absolute(path: str | Path) -> Path:
    """A declared path as Snakemake reads it: relative to the repository."""
    path = Path(path)
    return (path if path.is_absolute() else REPO / path).resolve()


def _project_dir(config_path: Path) -> Path:
    return _absolute(load_composed_config(config_path)["project"]["project_dir"])


def _declared(workflow) -> list[str]:
    """Every output, log and benchmark path the parsed DAG declares."""
    paths = []
    for rule in workflow.rules:
        for group in (rule.output, rule.log):
            paths.extend(str(item) for item in group if isinstance(item, str))
        benchmark = getattr(rule, "benchmark", None)
        if isinstance(benchmark, str):
            paths.append(str(benchmark))
    return paths


def _digest_names(paths: list[str], project: Path) -> list[str]:
    root = project.as_posix().rstrip("/") + "/"
    found = []
    for path in paths:
        posix = _absolute(path).as_posix()
        if posix.startswith(root):
            relative = posix[len(root) :]
            if digest_tokens(relative):
                found.append(relative)
    return sorted(set(found))


CASES = {
    "default": (
        "analyze_climate.smk",
        "build_model.smk",
        "analyze_projections.smk",
        "generate_scenarios.smk",
    ),
    "changed_extraction": (
        "analyze_climate.smk",
        "build_model.smk",
        "generate_scenarios.smk",
    ),
    "prepared_store": ("analyze_climate.smk", "build_model.smk"),
    "single_changed": (
        "analyze_climate.smk",
        "build_model.smk",
        "generate_scenarios.smk",
    ),
}


@pytest.mark.parametrize(
    ("case", "snakefile"),
    [(case, snakefile) for case, files in CASES.items() for snakefile in files],
)
def test_no_declared_output_carries_a_digest_name(tmp_path, case, snakefile):
    config = _case(case, tmp_path)
    workflow = parse_workflow(snakefile, config)
    paths = _declared(workflow)
    project = _project_dir(config)
    assert any(_absolute(p).is_relative_to(project) for p in paths)
    assert _digest_names(paths, project) == []


def test_changed_extraction_stores_are_named_by_forcing_set(tmp_path):
    """The sweep's subject is present: the named stores are declared."""
    config = _case("prepared_store", tmp_path)
    paths = _declared(parse_workflow("build_model.smk", config))
    stores = {
        Path(path).parent.name
        for path in paths
        if Path(path).name == "extract_historical.nc"
    }
    assert "era5_20000101_20201231_obs_external" in stores, stores


def test_simulation_outputs_carry_no_digest_name(tmp_path, monkeypatch):
    from tests.simulation_workflow_fixture import parse_simulation_workflow

    workflow = parse_simulation_workflow(tmp_path, monkeypatch)
    paths = _declared(workflow)
    project = (tmp_path / "project").resolve()
    assert any(_absolute(p).is_relative_to(project) for p in paths)
    assert _digest_names(paths, project) == []
