"""Expected catalog-overlay overwrites: stated once, kept off the console."""

import json
import logging

import pytest

from blueearth_cst.shared import console_style as cs
from blueearth_cst.shared import run_log_core as rl

ROW = "13:47:54 - data_catalog - WARNING - overwriting data source '{}' with provider file and version _UNSPECIFIED_\n"


def _catalog(path, *names):
    path.write_text(
        "meta:\n  version: v1\n"
        + "".join(f"{n}:\n  data_type: RasterDataset\n" for n in names),
        encoding="utf-8",
    )
    return path


@pytest.fixture
def clean_env(monkeypatch):
    monkeypatch.delenv(rl.CATALOG_OVERLAYS_ENV, raising=False)
    monkeypatch.delenv(rl.CATALOG_OVERLAYS_AUTHORED_ENV, raising=False)


def test_a_later_catalog_redefining_a_source_is_an_overlay(tmp_path, clean_env):
    base = _catalog(tmp_path / "base.yml", "era5", "chirps")
    overlay = _catalog(tmp_path / "overlay.yml", "era5", "local_rain")
    overlays = rl.catalog_overlays([base, overlay, "deltares_data"])
    assert overlays == {"era5": str(overlay)}


def test_authored_names_replace_staged_ones(tmp_path, monkeypatch, clean_env):
    base = _catalog(tmp_path / "project_catalog_0.yml", "era5")
    staged = _catalog(tmp_path / "project_catalog_1.yml", "era5")
    monkeypatch.setenv(
        rl.CATALOG_OVERLAYS_AUTHORED_ENV,
        json.dumps({"era5": "C:/case/era5_overlay.yml"}),
    )
    assert rl.declare_catalog_overlays([base, staged]) == {
        "era5": "C:/case/era5_overlay.yml"
    }
    rows = dict(cs.run_meta_rows(str(tmp_path)))
    assert rows["catalog overlay"] == "era5 (era5_overlay.yml)"


def test_only_a_declared_overwrite_leaves_the_console(monkeypatch, clean_env):
    monkeypatch.setenv(rl.CATALOG_OVERLAYS_ENV, json.dumps({"era5": "overlay.yml"}))
    assert rl._muted_on_console(ROW.format("era5"))
    # An overwrite nobody declared is news, and still prints.
    assert not rl._muted_on_console(ROW.format("chirps"))
    assert not rl._muted_on_console(
        "13:47:54 - data_catalog - WARNING - some other catalog warning\n"
    )


def test_runner_preflight_prints_house_rows(monkeypatch, capsys, clean_env):
    """hydromt's import-time handler printed full `logging` records."""
    monkeypatch.setenv(rl.CATALOG_OVERLAYS_ENV, json.dumps({"era5": "overlay.yml"}))
    logger = logging.getLogger("hydromt.t062_probe")
    logger.propagate = False
    logger.setLevel(logging.INFO)
    with rl.compact_library_console():
        handler = logging.StreamHandler(rl.sys.stdout)
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s - %(name)s - %(module)s - %(levelname)s - %(message)s"
            )
        )
        logger.addHandler(handler)
        try:
            # hydromt's own record shape, module column `data_catalog`.
            print(
                "2026-12-02 13:47:39,501 - hydromt.data_catalog.data_catalog - "
                "data_catalog - WARNING - overwriting data source 'era5' with "
                "provider file and version _UNSPECIFIED_."
            )
            logger.warning(
                "overwriting data source 'chirps' with provider file and version _UNSPECIFIED_."
            )
        finally:
            logger.removeHandler(handler)
    out = capsys.readouterr().out
    assert "'era5'" not in out
    lines = [line for line in out.splitlines() if line]
    assert len(lines) == 1 and "'chirps'" in lines[0]
    # The house row: `HH:MM:SS - <module> - WARNING - <msg>`, no date or dotted name.
    assert "hydromt.t062_probe" not in lines[0] and " - WARNING - " in lines[0]
