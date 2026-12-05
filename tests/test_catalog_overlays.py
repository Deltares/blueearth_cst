"""Expected catalog-overlay overwrites: stated once, kept off the console."""

import json
import logging
import os
import re
import sys

import pytest

from blueearth_cst.shared import console_style as cs
from blueearth_cst.shared import run_log_core as rl
from blueearth_cst.shared import snakemake_console
from blueearth_cst.shared.execution_outputs import _catalog_overlay_lines
from tests.conftest import RAW_RECORD, overwrite_record

ROW = "13:47:54 - data_catalog - WARNING - overwriting data source '{}' with provider file and version _UNSPECIFIED_\n"


def test_transcript_catalog_paths_share_folder_tokens(tmp_path):
    bundled = tmp_path / "bundled"
    local = tmp_path / "local"
    rows = _catalog_overlay_lines(
        {
            "chirps": str(bundled / "overlay.yml"),
            "era5": str(local / "overlay.yml"),
            "lakes": str(bundled / "water.yml"),
        }
    ).splitlines()
    assert rows[2:] == [
        f"  <catalog>  {bundled.as_posix()}",
        f"  <catalog-2>  {local.as_posix()}",
        "",
        "  chirps: <catalog>/overlay.yml",
        "  era5: <catalog-2>/overlay.yml",
        "  lakes: <catalog>/water.yml",
    ]


def _catalog(path, *names):
    path.write_text(
        "meta:\n  version: v1\n"
        + "".join(f"{n}:\n  data_type: RasterDataset\n" for n in names),
        encoding="utf-8",
    )
    return path


@pytest.fixture
def clean_env(monkeypatch):
    # Set before deleting, so teardown also removes a declaration the test made.
    for name in (rl.CATALOG_OVERLAYS_ENV, rl.CATALOG_OVERLAYS_AUTHORED_ENV):
        monkeypatch.setenv(name, "{}")
        monkeypatch.delenv(name)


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
    assert rows["catalog overlay"] == "era5_overlay.yml: era5"


def test_overlay_rows_follow_the_stack_and_bound_their_sources(tmp_path, clean_env):
    """One row per overlay catalog, in stack order, at most three names each."""
    base = _catalog(tmp_path / "base.yml", *"abcdefg", "era5")
    staged = _catalog(tmp_path / "staged.yml", *"abcdefg")
    # `a` is redefined again below, so it belongs to the LAST catalog.
    era5 = _catalog(tmp_path / "era5.yml", "era5", "a")
    rl.declare_catalog_overlays([base, staged, era5])
    rows = [
        (key, value)
        for key, value in cs.run_meta_rows(str(tmp_path))
        if value.startswith(("staged.yml", "era5.yml"))
    ]
    assert rows == [
        ("catalog overlay", "staged.yml: b, c, d (+3 more)"),
        ("", "era5.yml: a, era5"),
    ]
    lines = cs.meta_row_lines(cs.run_meta_rows(str(tmp_path)), grouped=True)
    first = next(line for line in lines if "staged.yml:" in line)
    second = next(line for line in lines if "era5.yml:" in line)
    # The continuation row's value sits in the value column of the first.
    assert second.index("era5.yml") == first.index("staged.yml")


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


HOUSE_CHIRPS_ROW = (
    r"(?m)^\d{2}:\d{2}:\d{2} - data_catalog - WARNING - "
    r"overwriting data source 'chirps'"
)


def test_a_launch_keeps_raw_library_records_off_the_console(
    monkeypatch, capsys, clean_env, hydromt_import
):
    """hydromt's import-time handler printed full records before any rule ran.

    A records-only scope is entered before hydromt is imported, as each owned
    launcher and each Snakemake child does: the declared overlay's warning
    leaves the console, an undeclared one prints as a house row, and the
    caller's own stdout writes are untouched.
    """
    monkeypatch.setenv(rl.CATALOG_OVERLAYS_ENV, json.dumps({"era5": "overlay.yml"}))
    logger = logging.getLogger("hydromt.data_catalog.data_catalog")
    with hydromt_import() as import_hydromt:
        with rl.compact_library_console(records_only=True):
            print("D:/cases/basin/project stays as written")
            import_hydromt()
            logger.handle(overwrite_record("era5"))
            logger.handle(overwrite_record("chirps"))
    out = capsys.readouterr().out
    assert not re.search(RAW_RECORD, out)
    assert "'era5'" not in out
    assert re.search(HOUSE_CHIRPS_ROW, out)
    assert "D:/cases/basin/project stays as written" in out


def test_a_launch_compacts_loads_before_its_console_capture(
    monkeypatch, capsys, clean_env, hydromt_import
):
    """A delta capture loads the catalogs before the invocation record exists."""
    from blueearth_cst.shared import execution_outputs

    logger = logging.getLogger("hydromt.data_catalog.data_catalog")

    @execution_outputs.capture_launch
    def launch(import_hydromt):
        os.environ[rl.CATALOG_OVERLAYS_ENV] = json.dumps({"era5": "overlay.yml"})
        import_hydromt()
        logger.handle(overwrite_record("era5"))
        logger.handle(overwrite_record("chirps"))

    with hydromt_import() as import_hydromt:
        launch(import_hydromt)
    out = capsys.readouterr().out
    assert not re.search(RAW_RECORD, out) and "'era5'" not in out
    assert re.search(HOUSE_CHIRPS_ROW, out)
    # The declaration ends with the launch that made it.
    assert rl.CATALOG_OVERLAYS_ENV not in os.environ


def test_a_rule_tee_still_logs_a_muted_overwrite(
    tmp_path, monkeypatch, capsys, clean_env, hydromt_import
):
    """The console drops the declared overwrite; the rule's log part keeps it."""
    monkeypatch.setenv(rl.CATALOG_OVERLAYS_ENV, json.dumps({"era5": "overlay.yml"}))
    logger = logging.getLogger("hydromt.data_catalog.data_catalog")
    log = tmp_path / "logs" / "rule.log"
    with hydromt_import() as import_hydromt:
        with rl.compact_library_console(records_only=True):
            import_hydromt()
            with rl.tee_to_log(log):
                logger.handle(overwrite_record("era5"))
    assert "'era5'" not in capsys.readouterr().out
    assert "overwriting data source 'era5'" in log.read_text(encoding="utf-8")


def test_the_snakemake_child_compacts_records_from_parse(
    monkeypatch, capsys, clean_env, hydromt_import
):
    """A Snakefile loads catalogs at parse, before its console style exists."""
    from snakemake import cli

    monkeypatch.setenv(rl.CATALOG_OVERLAYS_ENV, json.dumps({"era5": "overlay.yml"}))
    monkeypatch.setattr(sys, "argv", ["snakemake", "--dry-run"])
    logger = logging.getLogger("hydromt.data_catalog.data_catalog")

    def parse(import_hydromt):
        import_hydromt()
        logger.handle(overwrite_record("era5"))
        logger.handle(overwrite_record("chirps"))

    with hydromt_import() as import_hydromt:
        monkeypatch.setattr(cli, "main", lambda: parse(import_hydromt))
        snakemake_console._main()
    out = capsys.readouterr().out
    assert not re.search(RAW_RECORD, out) and "'era5'" not in out
    assert re.search(HOUSE_CHIRPS_ROW, out)
