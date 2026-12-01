"""Legacy opt-in gridded keys remain obsolete; diagnostics are now default outputs.

`save_grids` was renamed to `save_gridded` at 5e (OQ-12); S8-08(c) removed the
feature outright. The reason the option was never worth its branch:
`raw/{series_key}.nc` already IS the basin slice on the source grid, and for an
`Amon` source the monthly resample between it and `grids/series/` is the identity
— so the gridded series would have been a near-copy of a file every run writes.
`grids/change/` was the only genuinely new artifact and no rule ever declared it.

This file replaces the old-key-raises test with a **removal** test. The asymmetry
it pins is deliberate: a `true` raises, because silently handing back `false`
behaviour is the exact failure the 5e rename existed to prevent; a `false` warns
and continues, because it asks for precisely what the workflow now always does.
"""

import subprocess
import sys
from pathlib import Path

import pytest

from blueearth_cst.projections.gridded_outputs import (
    RemovedGriddedOutputsError,
    validate_removed_gridded_options,
)
from blueearth_cst.shared.config_composition import load_composed_config  # noqa: E402
from tests.conftest import write_config  # noqa: E402

pytestmark = pytest.mark.usefixtures("isolated_snakemake")


REPO = Path(__file__).resolve().parents[1]


def _dry_run(config_path):
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "snakemake",
            "all",
            "-n",
            "-s",
            str(REPO / "analyze_projections.smk"),
            "--configfile",
            str(config_path),
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


@pytest.fixture
def seed_config():
    """The seed as ONE whole mapping, composed from its T1 + T2 files."""
    return load_composed_config(REPO / "test_case/project_config_wf2_fast.yml")


def _write(tmp_path, cfg, name="cfg"):
    """Write the mutated mapping back as the T1 + T2 set a run reads."""
    return write_config(tmp_path, cfg, stem=name)


@pytest.mark.parametrize("key", ["save_grids", "save_gridded"])
def test_a_true_gridded_key_is_rejected(key):
    """Asking for a removed output must fail loudly, not be ignored."""
    with pytest.raises(RemovedGriddedOutputsError, match=rf"`{key}: true`"):
        validate_removed_gridded_options({key: True})


@pytest.mark.parametrize("key", ["save_grids", "save_gridded"])
def test_a_false_gridded_key_returns_a_warning(key):
    """A stale false key agrees with current behaviour and is only warned."""
    warnings = validate_removed_gridded_options({key: False})

    assert warnings == [
        f"`{key}` is obsolete and ignored (S8-08c); the old optional branch "
        "was removed. Gridded diagnostics are now default outputs. Delete the key."
    ]


@pytest.mark.workflow_contract
def test_snakefile_rejects_a_removed_gridded_key(tmp_path, seed_config):
    """The WF2 Snakefile applies the directly tested removal policy."""
    cfg = dict(seed_config)
    projection_cfg = dict(cfg["workflows"]["analyze_projections"])
    projection_cfg.pop("save_grids", None)
    projection_cfg["save_gridded"] = True
    cfg["workflows"] = dict(cfg["workflows"], analyze_projections=projection_cfg)

    result = _dry_run(_write(tmp_path, cfg))
    combined = result.stdout + result.stderr
    assert result.returncode != 0, "a true gridded key must stop the run"
    assert "`save_gridded: true`" in combined
    assert "optional branch was removed" in combined


def test_no_shipped_config_carries_a_gridded_key():
    # Both roots, and rglob rather than glob. This assertion is over whatever
    # the search returns, so ANY config that falls outside it stops being
    # checked without the test failing -- it just checks fewer files and still
    # passes. That has now bitten twice: once when `archive/` was created under
    # a non-recursive glob, and again when the configs moved out of
    # `config/workflows/` entirely and the old root stopped existing (a glob
    # over a missing directory yields nothing at all). Hence the explicit
    # emptiness guard below.
    roots = (REPO / "config/templates", REPO / "test_case")
    cfg_paths = sorted(p for root in roots for p in root.rglob("project_config*.yml"))
    assert len(cfg_paths) >= 5, (
        f"expected to find the shipped configs, found {len(cfg_paths)}: "
        f"{[str(p) for p in cfg_paths]} -- if they moved again, update `roots`"
    )
    for cfg_path in cfg_paths:
        text = cfg_path.read_text(encoding="utf-8")
        for key in ("save_grids:", "save_gridded:"):
            assert key not in text, f"{cfg_path.name} still carries the dead key"


def test_no_rule_declares_a_grids_path():
    text = (REPO / "analyze_projections.smk").read_text(encoding="utf-8")
    assert '"/grids/' not in text and "'/grids/" not in text
