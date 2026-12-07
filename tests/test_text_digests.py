"""Digests of checkout text must not depend on the checkout's line endings."""

from __future__ import annotations

import ast
import re
from collections import Counter
from pathlib import Path

import pytest

from blueearth_cst.climate_analysis import climate_indices
from blueearth_cst.experiment import response_inventory
from blueearth_cst.shared import plot_setup
from blueearth_cst.shared.forcing_data import extraction_evidence
from blueearth_cst.shared.map_preparation import code_digest
from blueearth_cst.shared.provenance import (
    file_sha256,
    lock_file_sha256,
    referenced_inputs_for_digest,
    text_sha256,
)

REPO = Path(__file__).resolve().parents[1]
SOURCE = "first = 1\nsecond = 2\n"


def _write(path: Path, newline: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(SOURCE.replace("\n", newline).encode("utf-8"))
    return path


def _index_digest(tmp_path: Path, monkeypatch, newline: str) -> str:
    """The climate-index digest of a package tree written with ``newline``."""
    package = tmp_path / newline.encode().hex() / "blueearth_cst"
    names = (
        "indicators/climate/kernel.py",
        "climate_analysis/climate_indices.py",
        "climate_analysis/climate_index_table.py",
        "climate_analysis/source_capabilities.py",
        "climate_analysis/diagnostic_settings.py",
        "shared/grid_cells.py",
        "shared/interval_end.py",
    )
    for name in names:
        _write(package / name, newline)
    monkeypatch.setattr(
        climate_indices,
        "__file__",
        str(package / "climate_analysis/climate_indices.py"),
    )
    return climate_indices.implementation_digest()


def _reader_revision(tmp_path: Path, monkeypatch, newline: str) -> str:
    """The WF4 response-reader revision of a tree written with ``newline``."""
    experiment = tmp_path / newline.encode().hex() / "experiment"
    for name in (
        "response_series.py",
        "../shared/response_tables.py",
        "../shared/csv_output.py",
    ):
        _write(experiment / name, newline)
    monkeypatch.setattr(
        response_inventory, "__file__", str(experiment / "response_inventory.py")
    )
    return response_inventory.response_reader_revision()


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_saved_responses_stay_readable_across_t058(newline, tmp_path, monkeypatch):
    """A reader revision recorded from raw bytes before t058 is still read."""
    _reader_revision(tmp_path, monkeypatch, newline)
    legacy = response_inventory._reader_digest(file_sha256)
    for other in ("\n", "\r\n"):
        _reader_revision(tmp_path, monkeypatch, other)
        assert legacy in response_inventory._readable_revisions()
    assert "0" * 64 not in response_inventory._readable_revisions()


def _setup_digest(tmp_path: Path, monkeypatch, newline: str) -> str:
    """The plotting-style rule param of style files written with ``newline``."""
    directory = tmp_path / newline.encode().hex()
    for name in ("colors.yml", "style.yml"):
        _write(directory / name, newline)
    monkeypatch.setattr(plot_setup, "PLOTTING_DIR", directory)
    return plot_setup.setup_digest()


def _one_file(producer):
    """Apply a one-file producer to a file written with each newline."""
    return lambda tmp, mp, nl: producer(_write(tmp / f"{nl.encode().hex()}.yml", nl))


@pytest.mark.parametrize(
    "producer",
    [
        _one_file(text_sha256),
        _one_file(lock_file_sha256),
        _one_file(code_digest),
        # The WF4 unit evidence records catalog paths: one path, three contents.
        lambda tmp, mp, nl: extraction_evidence([_write(tmp / "catalog.yml", nl)]),
        lambda tmp, mp, nl: referenced_inputs_for_digest(
            [("catalog", _write(tmp / "catalog.yml", nl))]
        )[0]["sha256"],
        _index_digest,
        _reader_revision,
        _setup_digest,
    ],
    ids=[
        "text_sha256",
        "lock_file_sha256",
        "map_code_digest",
        "wf4_unit_evidence",
        "configuration_inputs",
        "climate_index_implementation",
        "wf4_response_reader_revision",
        "plot_setup_digest",
    ],
)
def test_identity_digest_ignores_line_endings(producer, tmp_path, monkeypatch):
    digests = {producer(tmp_path, monkeypatch, nl) for nl in ("\n", "\r\n", "\r")}
    assert len(digests) == 1


def test_index_digest_keys_are_posix_paths(monkeypatch):
    """Windows and POSIX checkouts key the same files the same way."""
    captured = {}
    monkeypatch.setattr(
        climate_indices, "canonical_sha256", lambda value: captured.update(value)
    )
    climate_indices.implementation_digest()
    assert "climate_analysis/climate_indices.py" in captured
    assert not [key for key in captured if "\\" in key]


@pytest.mark.parametrize(
    ("implementation", "message"),
    [
        ("current", "Incomplete"),
        (next(iter(climate_indices.EQUIVALENT_IMPLEMENTATIONS)), "Incomplete"),
        ("f" * 64, "stale"),
    ],
    ids=["current", "listed-equivalent", "unlisted"],
)
def test_index_reader_accepts_listed_equivalents_only(
    implementation, message, tmp_path, monkeypatch
):
    """A listed digest passes the implementation gate and meets the next check."""
    import json

    monkeypatch.setattr(climate_indices, "implementation_digest", lambda: "current")
    record = tmp_path / "_engine" / "climate_indices.json"
    record.parent.mkdir()
    record.write_text(
        json.dumps(
            {
                "schema_version": "climate-index-results/1",
                "implementation": implementation,
                "products": {},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=message):
        climate_indices.load_index_results(record)


# --- Guard: every raw file hash is classified --------------------------------

#: Calls that hash a file's raw bytes. ``text_sha256`` and the CRLF-folding
#: helpers are the line-ending-neutral forms and are not listed.
RAW_HELPERS = {"file_sha256", "file_hash", "_sha256", "_sha256_file"}
PYTHON_ROOTS = ("blueearth_cst", "scripts", "dev/scripts")
SNAKEFILES = ("*.smk", "blueearth_cst/**/*.smk")


def _reads_raw(node: ast.Call) -> bool:
    """Whether an argument is an unfolded ``read_bytes()`` or ``read()``.

    A ``.replace`` around the read is a line-ending fold and is not raw.
    """
    return any(
        isinstance(arg, ast.Call)
        and isinstance(arg.func, ast.Attribute)
        and arg.func.attr in {"read_bytes", "read"}
        for arg in node.args
    )


def _is_raw_hash(node: ast.Call) -> bool:
    func = node.func
    if isinstance(func, ast.Name):
        # A bare ``file_digest`` is ``hashlib.file_digest`` or map_preparation's
        # byte digest; ``series_identity.file_digest`` is called as an attribute.
        return func.id in RAW_HELPERS | {"file_digest"}
    if not isinstance(func, ast.Attribute):
        return False
    if func.attr in RAW_HELPERS:
        return True
    if func.attr == "update":
        return _reads_raw(node)
    if isinstance(func.value, ast.Name) and func.value.id == "hashlib":
        if func.attr == "file_digest":
            return True
        if func.attr in {"sha256", "md5"}:
            return _reads_raw(node)
    return False


class _RawHashes(ast.NodeVisitor):
    """Count raw hashes by their innermost enclosing function."""

    def __init__(self, relative: str, sites: Counter) -> None:
        self.relative = relative
        self.sites = sites
        self.scope = ["<module>"]

    def _function(self, node: ast.AST) -> None:
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    visit_FunctionDef = visit_AsyncFunctionDef = _function

    def visit_Call(self, node: ast.Call) -> None:
        if _is_raw_hash(node):
            self.sites[f"{self.relative}:{self.scope[-1]}"] += 1
        self.generic_visit(node)


def _python_sites() -> Counter:
    sites: Counter = Counter()
    for root in PYTHON_ROOTS:
        for path in sorted((REPO / root).rglob("*.py")):
            relative = path.relative_to(REPO).as_posix()
            if "/private/" in f"/{relative}":
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=relative)
            _RawHashes(relative, sites).visit(tree)
    return sites


def _snakefile_sites() -> Counter:
    sites: Counter = Counter()
    pattern = re.compile(r"\b(file_sha256|hashlib\.sha256)\(")
    for glob in SNAKEFILES:
        for path in sorted(REPO.glob(glob)):
            relative = path.relative_to(REPO).as_posix()
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.lstrip().startswith("#"):
                    continue
                sites[f"{relative}:<rules>"] += len(pattern.findall(line))
    return +sites


def raw_hash_sites() -> Counter:
    """Every raw file-hash call, keyed ``path:function`` with its call count."""
    return _python_sites() + _snakefile_sites()


# Why each raw hash may stay raw. A site that hashes checkout text (code,
# catalogs, templates, plotting style) for identity, reuse, staleness or
# refusal must use ``text_sha256`` instead.
OUTPUT = "toolbox-written output or record: byte integrity of the same file"
DATA = "case or external data (netCDF, CSV, GeoJSON, project config): no checkout rewrites it"
GUARD = "before/after guard on the same file within one process"
HELPER = "the raw-byte helper itself"
PACKAGE = "installed third-party source: bytes fixed by the distribution"
PROVENANCE = "checkout text recorded as provenance only; never compared"
DEV = "development tooling outside run identity"
LEGACY = "retired delta-change/1-2 intent; current delta-change/3 does not reach it"
UNUSED = "no production caller"

CLASSIFIED = {
    "blueearth_cst/climate_analysis/annual_spatial_anomalies.py:file_hash": (1, HELPER),
    "blueearth_cst/climate_analysis/annual_spatial_anomalies.py:load_retained": (
        1,
        OUTPUT,
    ),
    "blueearth_cst/climate_analysis/annual_spatial_anomalies.py:run": (3, GUARD),
    "blueearth_cst/climate_analysis/climate_index_table.py:export_climate_index_table": (
        5,
        GUARD,
    ),
    "blueearth_cst/climate_analysis/climate_indices.py:load_index_results": (1, OUTPUT),
    "blueearth_cst/climate_analysis/climate_indices.py:load_publication": (2, OUTPUT),
    "blueearth_cst/climate_analysis/diagnostic_tables.py:daily_series": (1, OUTPUT),
    "blueearth_cst/climate_analysis/evaluate_rain_gauges.py:evaluate": (2, PROVENANCE),
    "blueearth_cst/climate_analysis/extract_eobs_store.py:extract_eobs_store": (
        1,
        DATA,
    ),
    "blueearth_cst/climate_analysis/extract_historical_climate.py:_extract_from_sources": (
        1,
        DATA,
    ),
    "blueearth_cst/climate_analysis/extract_historical_climate.py:_slice_covering_store": (
        1,
        DATA,
    ),
    "blueearth_cst/climate_analysis/extract_historical_climate.py:_slice_prepared_store": (
        1,
        DATA,
    ),
    "blueearth_cst/climate_analysis/location_comparison.py:evaluate": (2, PROVENANCE),
    "blueearth_cst/climate_analysis/prepare_climate_data_catalog.py:plan_preparation_payloads": (
        1,
        DATA,
    ),
    "blueearth_cst/experiment/baseline_qcrit.py:resolve_thresholds": (3, GUARD),
    "blueearth_cst/experiment/batch_staging.py:_fingerprint": (1, OUTPUT),
    "blueearth_cst/experiment/batch_staging.py:prepare_staging": (2, OUTPUT),
    "blueearth_cst/experiment/batch_staging.py:run_staged_batch": (1, OUTPUT),
    "blueearth_cst/experiment/delta_factors.py:resolve_factor_file": (1, DATA),
    "blueearth_cst/experiment/delta_generation.py:capture_delta": (1, GUARD),
    "blueearth_cst/experiment/delta_generation.py:recheck": (1, GUARD),
    "blueearth_cst/experiment/delta_generation.py:run": (1, GUARD),
    "blueearth_cst/experiment/delta_scenarios.py:_input_location": (1, DATA),
    "blueearth_cst/experiment/delta_scenarios.py:_prepare_wf2": (2, OUTPUT),
    "blueearth_cst/experiment/delta_scenarios.py:_publish_named": (4, OUTPUT),
    "blueearth_cst/experiment/delta_scenarios.py:_read_named_delta_collection": (
        1,
        OUTPUT,
    ),
    "blueearth_cst/experiment/delta_scenarios.py:generate_collection": (3, LEGACY),
    "blueearth_cst/experiment/delta_scenarios.py:read_delta_collection": (1, OUTPUT),
    "blueearth_cst/experiment/delta_wf2.py:resolve_windows": (1, OUTPUT),
    "blueearth_cst/experiment/downscale_climate_forcing.py:collection_run_forcing": (
        1,
        OUTPUT,
    ),
    "blueearth_cst/experiment/downscale_climate_forcing.py:downscale_climate_forcing": (
        3,
        PROVENANCE,
    ),
    "blueearth_cst/experiment/downscale_climate_forcing.py:initial_state_settings": (
        1,
        OUTPUT,
    ),
    "blueearth_cst/experiment/generation_plan.py:snapshot_generation_input": (2, GUARD),
    "blueearth_cst/experiment/generation_publication.py:initialize_generation": (
        1,
        OUTPUT,
    ),
    "blueearth_cst/experiment/generation_publication.py:validate_provider_inputs": (
        1,
        OUTPUT,
    ),
    "blueearth_cst/experiment/indicator_artifacts.py:_read_indicator_set_v2": (
        4,
        OUTPUT,
    ),
    "blueearth_cst/experiment/named_export.py:publish_named_set": (3, OUTPUT),
    "blueearth_cst/experiment/named_export.py:read_current_publication": (3, OUTPUT),
    "blueearth_cst/experiment/reservation_request.py:_local_inputs": (1, DATA),
    "blueearth_cst/experiment/shared_orography.py:publish_shared_orography": (
        3,
        OUTPUT,
    ),
    "blueearth_cst/experiment/simulator_adapter.py:validate_forcing": (2, OUTPUT),
    # Returned to the caller and discarded; never persisted or compared.
    "blueearth_cst/indicators/checking.py:check": (1, PROVENANCE),
    "blueearth_cst/indicators/gev_lmoments.py:_verify_source": (1, PACKAGE),
    "blueearth_cst/indicators/gev_lmoments.py:exception_refusal": (1, PACKAGE),
    "blueearth_cst/model/build_wflow_model.py:build_wflow_model": (1, OUTPUT),
    "blueearth_cst/model/copy_config_files.py:_snapshot_references": (3, PROVENANCE),
    "blueearth_cst/model/copy_config_files.py:_write_run_record": (1, DATA),
    "blueearth_cst/model/evaluate_budyko.py:_sha256": (1, HELPER),
    "blueearth_cst/model/evaluate_budyko.py:evaluate": (1, OUTPUT),
    "blueearth_cst/model/historical_comparison.py:_observations": (1, DATA),
    "blueearth_cst/model/historical_comparison.py:_publish": (1, OUTPUT),
    "blueearth_cst/model/historical_comparison.py:read_comparison": (1, OUTPUT),
    "blueearth_cst/model/historical_runs.py:_check_inputs": (1, OUTPUT),
    "blueearth_cst/model/historical_runs.py:execution_inputs": (4, OUTPUT),
    "blueearth_cst/model/historical_runs.py:read_recipe_run": (2, OUTPUT),
    "blueearth_cst/model/historical_runs.py:visit": (1, DATA),
    "blueearth_cst/model/historical_runs.py:write_forcing_record": (1, OUTPUT),
    # The model's forcing netCDF, checked against its retained recipe record.
    "blueearth_cst/model/plot_map_forcing.py:plot_forcing": (1, OUTPUT),
    "blueearth_cst/plotting/viewer_products.py:verify_projection": (1, OUTPUT),
    "blueearth_cst/projections/gcm_diagnostic_figures.py:_spatial_maps": (1, OUTPUT),
    "blueearth_cst/projections/series_identity.py:module_hash": (1, UNUSED),
    "blueearth_cst/projections/spatial_diagnostics.py:prepare_spatial_changes": (
        1,
        OUTPUT,
    ),
    "blueearth_cst/shared/configuration_archive.py:finish_archive_transaction": (
        2,
        OUTPUT,
    ),
    "blueearth_cst/shared/configuration_archive.py:maintain_archives": (1, OUTPUT),
    "blueearth_cst/shared/configuration_archive.py:maintenance_report": (1, OUTPUT),
    "blueearth_cst/shared/configuration_archive.py:retain_archive": (1, OUTPUT),
    "blueearth_cst/shared/configuration_archive.py:snapshot_source": (1, OUTPUT),
    "blueearth_cst/shared/data_reuse.py:external_store_record": (2, DATA),
    "blueearth_cst/shared/grid_output.py:validate_grid": (2, OUTPUT),
    "blueearth_cst/shared/map_preparation.py:_input_identity": (1, DATA),
    "blueearth_cst/shared/map_reference.py:current_reference_identity": (1, DATA),
    "blueearth_cst/shared/model_digest.py:model_digest_entries": (1, OUTPUT),
    "blueearth_cst/shared/model_registry.py:registration_entries": (1, OUTPUT),
    "blueearth_cst/shared/product_record.py:_region_sha256": (1, DATA),
    "blueearth_cst/shared/product_record.py:inventory": (1, OUTPUT),
    "blueearth_cst/shared/provenance.py:_reference_document": (1, DATA),
    "blueearth_cst/shared/provenance.py:snapshot_bundle_digest": (1, OUTPUT),
    "blueearth_cst/shared/response_tables.py:open_table_responses": (1, OUTPUT),
    "blueearth_cst/shared/response_tables.py:publish_response_tables": (5, OUTPUT),
    "blueearth_cst/shared/response_tables.py:read_table_record": (1, OUTPUT),
    "blueearth_cst/shared/result_bundle.py:_snapshot_of": (1, OUTPUT),
    "blueearth_cst/shared/result_bundle.py:export_bundle": (1, OUTPUT),
    "blueearth_cst/shared/snake_utils.py:file_digest_or_absent": (1, UNUSED),
    "blueearth_cst/shared/workflow_config_snapshot.py:_matches_archive": (1, OUTPUT),
    "blueearth_cst/shared/workflow_config_snapshot.py:capture_rerun_predecessor": (
        1,
        OUTPUT,
    ),
    # Generic artifact reference. WF3 records its pinned catalog and template
    # snapshots through it in the source documents only; collection_id projects
    # just basin_cells and the historical store's content digest.
    "blueearth_cst/shared/workflow_config_snapshot.py:file_reference": (1, OUTPUT),
    "blueearth_cst/shared/workflow_config_snapshot.py:publish_archive": (1, OUTPUT),
    "blueearth_cst/shared/workflow_config_snapshot.py:resolve_file_reference": (
        1,
        OUTPUT,
    ),
    "blueearth_cst/shared/workflow_config_snapshot.py:resolve_rerun_execution": (
        1,
        OUTPUT,
    ),
    "blueearth_cst/shared/workflow_config_snapshot.py:snapshot_document": (2, DATA),
    "blueearth_cst/shared/workflow_config_snapshot.py:validate_archive": (2, OUTPUT),
    "dev/scripts/fixtures/synthetic_observation_fixtures.py:write_bundle": (1, OUTPUT),
    "dev/scripts/local_e2e_bundle.py:_contracts": (1, DEV),
    "dev/scripts/local_e2e_bundle.py:_inventory": (1, DEV),
    "dev/scripts/verify_landing.py:_hash": (1, DEV),
    "scripts/generate_scenarios.py:run_owned": (1, DATA),
    "scripts/run_workflows.py:_initialize_manifest": (1, DATA),
    "scripts/simulate_system.py:main": (1, DATA),
}


def test_every_raw_file_hash_is_classified():
    """A new raw hash of checkout text must use ``text_sha256`` or be listed here."""
    found = raw_hash_sites()
    listed = Counter({site: count for site, (count, _) in CLASSIFIED.items()})
    assert {
        "unlisted or more calls": dict(found - listed),
        "stale or fewer calls": dict(listed - found),
    } == {"unlisted or more calls": {}, "stale or fewer calls": {}}
