"""Unit tests for dev/scripts/prune_climate_store.py (R09 phase 1).

The historical climate store is keyed `<source>_<window>[_<forcing set>]` and
that key is retained by R09 (design Finding 3), so changing the source or the
window strands its predecessor with nothing to report it. This script is that
report, and its one hard contract is that it deletes NOTHING without `--delete`.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "dev", "scripts"))
import prune_climate_store as pcs  # noqa: E402

ACTIVE = "era5_20000101_20201231"


def _config(project_dir, source="era5", start=2000, end=2020):
    """A v2 project config, as the loader would compose one.

    This fixture staged a v1 config until R14, which is why the tool kept
    passing its tests while being broken against every config the toolbox
    ships. The same shape as this milestone's other fixture defects: a test that
    writes its own input cannot notice the input's shape changing.

    The window is INCLUSIVE YEARS (`C-70`), not ISO timestamps -- so these
    parameters are integers now, and a caller cannot accidentally express a
    window this config could not carry.
    """
    return {
        "project": {"project_dir": str(project_dir).replace("\\", "/")},
        "climate": {
            "selected": source,
            "window": {"start": start, "end": end},
        },
    }


def _store(project_dir, key, payload=b"x" * 32, root=pcs.STORE_ROOT):
    d = project_dir / root / key
    d.mkdir(parents=True, exist_ok=True)
    (d / "extract_historical.nc").write_bytes(payload)
    return d


def _write_config(tmp_path, cfg, monkeypatch):
    """The tool composes its config; hand it this one."""
    p = tmp_path / "cfg.yml"
    p.write_text("# composed by the test", encoding="utf-8")
    monkeypatch.setattr(pcs, "load_composed_config", lambda path: cfg)
    return p


def _active(keys=(ACTIVE,), analysis=()):
    return {
        pcs.STORE_ROOT: set(keys),
        pcs.ANALYSIS_ROOT: set(analysis),
        pcs.LEGACY_ROOT: set(),
    }


def test_active_store_keys_match_the_workflow_keys():
    """Derived the same way `wf3_science.climate_store_rule` derives them."""
    assert pcs.active_store_keys(_config("proj")) == _active()
    assert pcs.active_store_keys(
        _config("proj", source="chirps", start=1990, end=2010)
    ) == _active({"chirps_19900101_20101231"})
    named = _config("proj")
    named["climate"].update(
        forcing={"pet": {"method": "makkink"}}, forcing_name="dry", sources=["era5"]
    )
    assert pcs.active_store_keys(named) == _active({f"{ACTIVE}_dry"}, {ACTIVE})


def test_every_dataset_has_one_analysis_key_and_no_forcing_key(tmp_path):
    """WF0 extracts each declared dataset under `analysis/` (t069).

    A dataset no forcing set selects has no forcing store, so a forcing-store
    folder for it is an orphan.
    """
    cfg = _config(tmp_path / "proj")
    cfg["climate"]["sources"] = ["era5", "chirps"]
    active = pcs.active_store_keys(cfg)
    assert active == _active(analysis={ACTIVE, "chirps_20000101_20201231"})
    proj = tmp_path / "proj"
    _store(proj, ACTIVE)
    old = _store(proj, "chirps_20000101_20201231")
    analysis = proj / pcs.ANALYSIS_ROOT / "chirps_20000101_20201231"
    analysis.mkdir(parents=True)
    (analysis / "extract_historical.nc").write_bytes(b"x")
    assert pcs.find_orphans(proj, active) == [old]


def test_a_changed_window_strands_its_predecessor(tmp_path):
    """The failure mode the script exists for (design Finding 3)."""
    proj = tmp_path / "proj"
    _store(proj, ACTIVE)
    _store(proj, "era5_19900101_20101231")  # the previous window
    orphans = pcs.find_orphans(proj, _active())
    assert [p.name for p in orphans] == ["era5_19900101_20101231"]


def test_a_changed_source_strands_its_predecessor(tmp_path):
    proj = tmp_path / "proj"
    _store(proj, ACTIVE)
    _store(proj, "chirps_20000101_20201231")
    assert [p.name for p in pcs.find_orphans(proj, _active())] == [
        "chirps_20000101_20201231"
    ]


def test_engine_and_comparison_folders_are_never_stores(tmp_path):
    """`_engine/previous/` links and `source_comparison/` are not orphans."""
    proj = tmp_path / "proj"
    _store(proj, ACTIVE)
    _store(proj, f"_engine/previous/{ACTIVE}")
    (proj / pcs.STORE_ROOT / "source_comparison" / "plots").mkdir(parents=True)
    assert pcs.find_orphans(proj, _active()) == []


def test_the_active_store_is_never_an_orphan(tmp_path):
    proj = tmp_path / "proj"
    _store(proj, ACTIVE)
    assert pcs.find_orphans(proj, _active()) == []


def test_every_store_left_in_the_pre_t069_folder_is_an_orphan(tmp_path):
    """Forcing stores moved to models/hydrology/source_forcing/ (t069).

    A store job slices a retained store from the old folder, after which the
    old copy serves nothing, whatever its key.
    """
    proj = tmp_path / "proj"
    _store(proj, ACTIVE)
    old = _store(proj, ACTIVE, root=pcs.LEGACY_ROOT)
    (proj / pcs.LEGACY_ROOT / "_engine").mkdir()
    assert pcs.find_orphans(proj, _active()) == [old]


def test_missing_store_root_is_not_an_error(tmp_path, capsys, monkeypatch):
    cfg = _write_config(tmp_path, _config(tmp_path / "proj"), monkeypatch)
    assert pcs.main(["--config", str(cfg)]) == 0
    assert "does not exist" in capsys.readouterr().out


def test_dry_run_is_the_default_and_deletes_nothing(tmp_path, capsys, monkeypatch):
    """The hard contract: reporting never destroys."""
    proj = tmp_path / "proj"
    _store(proj, ACTIVE)
    stale = _store(proj, "era5_19900101_20101231")
    cfg = _write_config(tmp_path, _config(proj), monkeypatch)

    assert pcs.main(["--config", str(cfg)]) == 0
    out = capsys.readouterr().out
    assert "ORPHAN   source_forcing/era5_19900101_20101231/" in out
    assert "DRY RUN" in out
    assert stale.is_dir(), "dry run must not delete"
    assert (stale / "extract_historical.nc").exists()


def test_delete_flag_removes_only_the_orphans(tmp_path, capsys, monkeypatch):
    proj = tmp_path / "proj"
    active = _store(proj, ACTIVE)
    stale = _store(proj, "era5_19900101_20101231")
    cfg = _write_config(tmp_path, _config(proj), monkeypatch)

    assert pcs.main(["--config", str(cfg), "--delete"]) == 0
    assert not stale.exists()
    assert (active / "extract_historical.nc").exists()
    assert "deleted 1 store(s)" in capsys.readouterr().out


def test_an_absent_active_store_is_reported_not_treated_as_an_orphan(
    tmp_path, capsys, monkeypatch
):
    """A project whose window just changed has no active store yet; the stale
    one is still the orphan, and the active key is merely noted as pending."""
    proj = tmp_path / "proj"
    stale = _store(proj, "era5_19900101_20101231")
    cfg = _write_config(tmp_path, _config(proj), monkeypatch)
    assert pcs.main(["--config", str(cfg)]) == 0
    out = capsys.readouterr().out
    assert f"{ACTIVE}/ is absent" in out
    assert stale.is_dir()


def test_a_sub_day_window_is_no_longer_expressible(tmp_path):
    """INVERTED by `C-70`: the guard's input cannot be written any more.

    The store key is day-resolution, so a sub-day window used to collide
    silently and `active_store_key` raised on one. `C-70` retyped
    `climate.window` to inclusive YEARS, so there is no longer a way to say
    `2000-01-01T06:00:00` in a config -- the loader would refuse the value
    before this tool ever saw it.

    Kept and inverted rather than deleted. A guard whose input became
    unrepresentable is worth recording as such: the next person to see
    `historical_window_bounds` raise on a time-of-day should find out here that
    the path is unreachable from a config rather than assume it is live.
    """
    with pytest.raises((TypeError, ValueError)):
        pcs.active_store_keys(_config("proj", start="2000-01-01T06:00:00"))
