"""Exercise the shared store's resolved catalog freshness in both real DAGs."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from blueearth_cst.shared.config_composition import load_composed_config  # noqa: E402
from tests.conftest import phase_env, write_config  # noqa: E402

pytestmark = [
    pytest.mark.workflow_contract,
    pytest.mark.usefixtures("isolated_snakemake"),
]

TESTDIR = Path(__file__).resolve().parent
SNAKEDIR = TESTDIR.parent
CONFIG_FN = TESTDIR / "project_config_fixture.yml"
CATALOG_FN = TESTDIR / "data" / "tests_data_catalog.yml"

SNAKEFILES = ("build_model.smk", "generate_scenarios.smk")


@pytest.fixture()
def staged_store(tmp_path):
    """A project_dir with a fabricated store and a tmp-owned catalog copy.

    The catalog is copied so the test can edit it without touching the tracked
    fixture. Returns (config_path, catalog_path, store_target).
    """
    cfg = load_composed_config(CONFIG_FN)
    project_dir = tmp_path / "proj"
    project_dir.mkdir()
    catalog = tmp_path / "catalog.yml"
    # The copy keeps reading the fixture data, which sits beside the original.
    document = yaml.safe_load(CATALOG_FN.read_bytes())
    document["meta"]["root"] = CATALOG_FN.parent.as_posix()
    catalog.write_text(yaml.safe_dump(document), encoding="utf-8")

    cfg["project"]["project_dir"] = project_dir.as_posix()
    cfg["project"]["catalog"] = catalog.as_posix()
    cfg_path = write_config(tmp_path, cfg, stem="project_config_staged")

    # Store key exactly as climate_store_rule builds it.

    from blueearth_cst.shared.snake_utils import climate_store_rule

    spec = climate_store_rule(
        project_dir=project_dir.as_posix(),
        model_region=cfg["basin"]["region"],
        clim_source=cfg["climate"]["selected"],
        historical_window=cfg["climate"]["window"],
        data_sources=catalog.as_posix(),
    )
    store = Path(spec.store_dir)
    store.mkdir(parents=True)
    for path in spec.outputs.values():
        Path(path).write_bytes(b"")
    # The source extracts the store is prepared from (t069), with their mask.
    for key, path in spec.inputs.items():
        if key.startswith("extract_"):
            Path(path).parent.mkdir(parents=True)
            Path(path).write_bytes(b"")
            (Path(path).parent / "basin_cells.csv").write_bytes(b"")
    return cfg_path, catalog, Path(spec.outputs["climate_nc"])


def _run(args, snakefile, cfg_path, *, job_stats=None):
    """Invoke snakemake with the repo workflow profile disabled (it hides reasons)."""
    if job_stats is not None:
        cmd = [
            sys.executable,
            "-m",
            "tests.snakemake_state",
            str(job_stats),
            *args,
            "--workflow-profile",
            "none",
            "-c",
            "1",
            "-s",
            snakefile,
            "--configfile",
            str(cfg_path),
        ]
    else:
        cmd = (
            f"snakemake {args} --workflow-profile none -c 1 "
            f'-s {snakefile} --configfile "{cfg_path}"'
        )
    return subprocess.run(
        cmd,
        shell=job_stats is None,
        capture_output=True,
        # Snakemake writes UTF-8 rule glyphs; a cp1252 default loses all stdout.
        encoding="utf-8",
        errors="replace",
        cwd=str(SNAKEDIR),
        env=phase_env(snakefile),
    )


def _scheduled_count(snakefile, cfg_path, target):
    """How many ``extract_climate_datasets`` jobs a dry-run would run (0 when clean).

    Read native ungrouped statistics/reasons independently of terminal layout.
    A run without statistics must positively report Up to date; a missing
    observer file alone never establishes that no work was scheduled.
    """
    index = len(list(cfg_path.parent.glob("*.schedule-*.json")))
    stats_path = cfg_path.parent / f"{snakefile}.schedule-{index}.json"
    result = _run(
        ["--dry-run", target.as_posix()], snakefile, cfg_path, job_stats=stats_path
    )
    combined = (result.stdout or "") + (result.stderr or "")
    assert result.returncode == 0, combined[-3000:]
    if stats_path.exists():
        counts = json.loads(stats_path.read_text(encoding="utf-8"))
        assert counts and counts["total"] == sum(
            value for name, value in counts.items() if name != "total"
        )
    else:
        assert "Up to date" in combined, combined
        counts = {}
    reasons_path = stats_path.with_suffix(".reasons.jsonl")
    reasons = (
        [
            json.loads(line)
            for line in reasons_path.read_text(encoding="utf-8").splitlines()
        ]
        if reasons_path.exists()
        else []
    )
    return counts.get("extract_climate_datasets", 0), combined, reasons


def _assert_clean(snakefile, cfg_path, target, why):
    """Assert a dry-run schedules nothing, on positive evidence not absence."""
    count, out, _ = _scheduled_count(snakefile, cfg_path, target)
    assert count == 0, f"{snakefile} {why}\n{out}"
    assert "Up to date" in out, f"{snakefile} {why}\n{out[-2000:]}"


def _seed_provenance(cfg_path, target):
    for snakefile in SNAKEFILES:
        result = _run(f'--touch --forceall "{target.as_posix()}"', snakefile, cfg_path)
        assert result.returncode == 0, (result.stdout or "") + (result.stderr or "")


def test_selected_catalog_changes_invalidate_the_shared_store(staged_store):
    """Both properties, in one ordered sequence over one staged store.

    A ``--dry-run`` changes no workflow state, so every dry-run below observes
    the same tree the previous one did. That is what lets a single pass cover
    the ext1-02 regression check -- wf1 then wf3 on an unchanged store schedule
    nothing -- which an earlier version ran twice over a second store for an
    identical observation (t2610041227 cut it from 16 Snakemake runs to 10).
    """
    cfg_path, catalog, target = staged_store
    _seed_provenance(cfg_path, target)

    # No oscillation: a fresh store is clean in each DAG, in turn.
    for snakefile in SNAKEFILES:
        _assert_clean(snakefile, cfg_path, target, "re-scheduled the producer")

    document = yaml.safe_load(catalog.read_bytes())
    document["unused"] = {**document["era5"], "uri": "unused.nc"}
    catalog = catalog.with_name("relocated-catalog.yml")
    catalog.write_text(yaml.safe_dump(document), encoding="utf-8")
    config = yaml.safe_load(cfg_path.read_bytes())
    config["project"]["catalog"] = catalog.as_posix()
    cfg_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    for snakefile in SNAKEFILES:
        _assert_clean(
            snakefile, cfg_path, target, "ran after an unused catalog addition"
        )

    document["era5"] = {**document["era5"], "uri": "replacement.nc"}
    catalog.write_text(yaml.safe_dump(document), encoding="utf-8")
    for snakefile in SNAKEFILES:
        count, out, reasons = _scheduled_count(snakefile, cfg_path, target)
        assert count == 1, (
            f"{snakefile} scheduled {count} extract_climate_datasets job(s) after a "
            f"selected reader change; expected exactly 1\n{out}"
        )
        # The store reruns on its own changed params or, since t069, because the
        # source extract it is prepared from reruns on the changed reader.
        store = [i for i in reasons if i["rule"] == "extract_climate_datasets"]
        assert store and (
            "Params have changed" in store[0]["reason"]
            or "/data/climate/analysis/" in store[0]["reason"].replace("\\", "/")
        ), reasons
        assert any(
            "Params have changed" in item["reason"]
            for item in reasons
            if item["rule"] != "delineate_region"
        ), reasons

    # Store re-made -> both DAGs clean again. No alternation re-fires it.
    _seed_provenance(cfg_path, target)
    for snakefile in SNAKEFILES:
        _assert_clean(
            snakefile,
            cfg_path,
            target,
            "still schedules the producer after the store was remade — the "
            "cross-DAG oscillation is back",
        )
