"""WF3-only generation inputs and closed stochastic seed projection."""

import hashlib
import os
import uuid
from copy import deepcopy
from pathlib import Path

import xarray as xr

from blueearth_cst.experiment.collection_index import (
    allocate_collection_name,
    collection_marker_paths,
    default_stochastic_name,
    find_ready_marker,
    validate_collection_name,
)
from blueearth_cst.experiment.content_identity import (
    COLLECTION_INTENT,
    SOURCE_CONTENT_SCHEMES,
    SOURCE_IDENTITY_V3,
    SOURCE_IDENTITY_V4,
    atomic_record,
    automatic_seed_v2,
    canonical_json_bytes,
    collection_id_v2,
    content_sha256,
    generation_seed_material_v2,
    identity_segment,
    key_packages,
    netcdf_content_sha256,
    read_canonical_json,
    repository_code_inventory,
    scientific_source_entry,
    stage_environment,
)
from blueearth_cst.experiment.generation_sources import generation_interpretation
from blueearth_cst.experiment.prepare_weathergen_config import build_weathergen_config
from blueearth_cst.experiment.scenario_rows import stochastic_rows
from blueearth_cst.shared.forcing_recipe import (
    normalize_forcing_recipe,
    require_workflow_compatibility,
)
from blueearth_cst.shared.wf3_science import (
    DEFAULT_BASIN_INDEX,
    DEFAULT_HYDROGRAPHY,
    DEFAULT_SEED,
    analysis_store_rule,
    climate_store_rule,
    region_rule,
    resolve_seed,
    resolve_water_year_start,
    stress_test_grid,
    validate_spell_factor,
    window_year_pair,
)
from blueearth_cst.shared.workflow_config_snapshot import file_reference

# Closed classification: every new workflow field needs a seed-dependency ruling.
SEED_FIELDS = {
    "n_realizations": "include: selects stochastic draws",
    "simulation_window": "include: selects generated temporal extent",
    "climate_perturbations": "include: selects perturbations",
    "weathergen_config": "include: classified effective generator settings",
    "seed": "exclude: resolved after this projection",
    "unit_id_capacity": "exclude: identifier spelling only",
    "enabled": "exclude: orchestration only",
    "name": "exclude: display name only",
}

# Closed nested classification: new upstream arguments require an explicit ruling.
GENERATOR_SEED_FIELDS = {
    "run_weather_generator": (set(), {"eval_max_grids", "log_messages"}),
    "generate_weather": (
        set(
            "vars warm_var warm_signif warm_pool_size warm_filter_bounds relax_order "
            "n_components obs_period wet_q extreme_q start_year n_years n_realizations "
            "year_start_month dry_spell_factor wet_spell_factor".split()
        ),
        # The evaluation settings change its tables and figures, never the weather.
        set(
            "parallel n_cores verbose save_plots plot_dpi plot_device seed out_dir "
            "wet_threshold heat_var cold_var hot_q cold_q".split()
        ),
    ),
    "apply_climate_perturbations": (
        set(
            "compute_pet pet_method qm_fit_method scale_var_with_mean "
            "precip_intensity_threshold precip_occurrence_transient exaggerate_extremes "
            "extreme_prob_threshold extreme_k precip_cap_mm_day precip_floor_mm_day "
            "precip_cap_quantile diagnostic".split()
        ),
        {"verbose"},
    ),
    "write_netcdf": (
        {"calendar", "spatial_ref", "signif_digits"},
        {"compression", "verbose", "file_prefix", "file_suffix", "out_dir"},
    ),
    "temp": ({"transient_change"}, set()),
    "precip": ({"transient_change"}, set()),
}

# Seed-included arguments that weathergenr removed, with the sentence a project
# still setting one needs. New requests refuse them; collections and reservations
# saved with them stay readable.
RETIRED_GENERATOR_FIELDS = {
    "apply_climate_perturbations": {
        "enforce_target_mean": "removed in weathergenr 2.2.0, which always matches "
        "wet-day means over the full period; delete the key"
    },
    "generate_weather": {
        "annual_knn_n": "ignored since weathergenr 3.0.0, which weights the nearest "
        "observed years by rank; delete the key"
    },
}

# Arguments that weathergenr added, with the package default a settings file can
# state. New requests refuse a file without them, so no setting is left to the
# package; collections and reservations saved before them stay readable.
ADDED_GENERATOR_FIELDS = {
    "generate_weather": {
        "n_components": "3",
        "obs_period": "null",
        "wet_threshold": "1",
        "heat_var": "null",
        "cold_var": "null",
        "hot_q": "0.95",
        "cold_q": "0.05",
    }
}


# The generator's executables; their static repository imports are followed.
GENERATION_CODE_ENTRIES = (
    "blueearth_cst/experiment/scenario_provider.py",
    "blueearth_cst/experiment/generation_plan.py",
    "blueearth_cst/experiment/prepare_weathergen_config.py",
    "blueearth_cst/experiment/prepare_cst_parameters.py",
    "blueearth_cst/weathergen/generate_weather.R",
    "blueearth_cst/weathergen/impose_climate_change.R",
    "blueearth_cst/weathergen/global.R",
    "blueearth_cst/weathergen/read_member_grid.R",
    "blueearth_cst/weathergen/member_helpers.R",
)

# Modules the generator imports that are not part of its numerical method. They
# log, archive, snapshot or compose config: composition's RESULT reaches the
# request by value (`settings`, `water_year_start`), and the advanced-settings
# schema's resolved defaults do too. Excluded files are not followed, so anything
# reached only through them leaves the closure that the stochastic-collection
# method-revision pin (method_revisions.json) watches.
GENERATION_INVENTORY_EXCLUDED = (
    "blueearth_cst/shared/advanced_settings.py",
    "blueearth_cst/shared/config_composition.py",
    "blueearth_cst/shared/invocation_history.py",
    "blueearth_cst/shared/provenance.py",
    "blueearth_cst/shared/run_log_core.py",
    "blueearth_cst/shared/windows_job.py",
    "blueearth_cst/shared/workflow_archive_launch.py",
    "blueearth_cst/shared/workflow_config_snapshot.py",
    # The method-revision guard checks this closure; it is not part of it.
    "blueearth_cst/experiment/method_revisions.py",
    # The delta producer: stochastic code reaches it only to dispatch delta
    # markers to their reader. It has its own pin (t038).
    "blueearth_cst/experiment/delta_scenarios.py",
)

# Numerical packages whose revisions enter the collection identity. The full
# stage environment stays recorded as provenance (t038).
GENERATION_KEY_PACKAGES = (
    "R:R",
    "R:weathergenr",
    "R:ncdf4",
    "python:numpy",
    "python:xarray",
    "python:netcdf4",
)


def saved_seed_fields(section, fields):
    """Return the seed-included names a saved section must hold.

    Retired and added names count only when the section holds them.
    """
    retired = set(RETIRED_GENERATOR_FIELDS.get(section, {}))
    absent = set(ADDED_GENERATOR_FIELDS.get(section, {})) - set(fields)
    return (GENERATOR_SEED_FIELDS[section][0] | (retired & set(fields))) - absent


def saved_generator_fields(section, fields):
    """Return every argument name a saved section must hold."""
    absent = set(ADDED_GENERATOR_FIELDS.get(section, {})) - set(fields)
    excluded = GENERATOR_SEED_FIELDS[section][1] - absent
    return saved_seed_fields(section, fields) | excluded


def generator_seed_projection(generator, *, saved=False):
    """Select effective value dependencies, refusing unclassified arguments.

    ``saved`` admits retired arguments, for settings read from a saved collection.
    """
    unknown = set(generator) - set(GENERATOR_SEED_FIELDS)
    if unknown:
        raise ValueError(
            f"generator sections lack a seed-dependency declaration: {sorted(unknown)}"
        )
    projection = {}
    for section, values in generator.items():
        included, excluded = GENERATOR_SEED_FIELDS[section]
        if saved:
            included = saved_seed_fields(section, values)
        else:
            for key, reason in RETIRED_GENERATOR_FIELDS.get(section, {}).items():
                if key in values:
                    raise ValueError(f"{section}.{key}: {reason}")
            for key, default in ADDED_GENERATOR_FIELDS.get(section, {}).items():
                if key not in values:
                    raise ValueError(
                        f"{section}.{key} is missing: weathergenr 3.0.0 added it; "
                        f"add `{key}: {default}` to keep the package default"
                    )
        unknown = set(values) - included - excluded
        if unknown:
            raise ValueError(
                f"{section} fields lack a seed-dependency declaration: {sorted(unknown)}"
            )
        projection[section] = {
            key: deepcopy(value) for key, value in values.items() if key in included
        }
    if generator.get("apply_climate_perturbations", {}).get("diagnostic") is not False:
        raise ValueError(
            "apply_climate_perturbations.diagnostic must be false for the forcing return-shape contract"
        )
    return projection


def generation_configuration(config, repository, *, stage=True):
    """Resolve scheduling settings without reading generation source contents.

    ``stage`` copies the project catalogs into the execution-config store, as
    the owned launcher does for every workflow. A direct, non-producing parse
    passes ``False`` and reads them in place, like WF0-WF2 without a capture
    context, so a dry-run writes nothing into the project.
    """
    cfg = config["workflows"]["generate_scenarios"]
    unknown = set(cfg) - set(SEED_FIELDS)
    if unknown:
        raise ValueError(
            f"generation fields lack a seed-dependency declaration: {sorted(unknown)}"
        )
    project = config["project"]
    climate = config["climate"]
    recipe = normalize_forcing_recipe(climate["selected"], climate.get("forcing"))
    require_workflow_compatibility(recipe, "generate_scenarios")
    basin = config["basin"]
    sources = basin.get("sources") or {}
    catalogs = project["catalog"]
    catalogs = [catalogs] if isinstance(catalogs, str) else list(catalogs)
    from blueearth_cst.shared.named_forcings import active_forcing_name
    from blueearth_cst.shared.workflow_archive_launch import stage_shared_dependency

    staged_catalogs = [
        stage_shared_dependency(
            Path(project["project_dir"]),
            f"project_catalog_{index}",
            Path(catalog),
            catalog=True,
        )
        if stage
        else Path(catalog)
        for index, catalog in enumerate(catalogs)
    ]
    shared = dict(
        project_dir=project["project_dir"],
        model_region=basin["region"],
        data_sources=(
            str(staged_catalogs[0])
            if isinstance(project["catalog"], str)
            else [str(path) for path in staged_catalogs]
        ),
        hydrography=sources.get("hydrography", DEFAULT_HYDROGRAPHY),
        basin_index=sources.get("basin_index", DEFAULT_BASIN_INDEX),
    )
    store = climate_store_rule(
        **shared,
        clim_source=climate["selected"],
        historical_window=climate["window"],
        forcing=recipe.settings(),
        prepared_store_dir=climate.get("prepared_store_dir"),
        forcing_name=active_forcing_name(climate),
    )
    # The source extracts the store is prepared from, declared as in WF0 and
    # WF1 so WF3 extracts them when it runs first (t069).
    source_extracts = {
        key[len("extract_") :]: analysis_store_rule(
            **shared,
            source=key[len("extract_") :],
            historical_window=climate["window"],
        )
        for key in store.inputs
        if key.startswith("extract_")
    }
    _, historical_end = window_year_pair(climate["window"], "climate.window")
    region = region_rule(**shared)
    start, end = window_year_pair(
        cfg["simulation_window"], "generate_scenarios.simulation_window"
    )
    if start < historical_end:
        raise ValueError(
            f"generate_scenarios.simulation_window starts in {start}, before "
            f"climate.window ends in {historical_end}; generated weather begins "
            "where the historical record ends"
        )
    _, _, count = stress_test_grid(cfg["climate_perturbations"])
    realizations = cfg.get("n_realizations", 1)
    template = cfg.get(
        "weathergen_config",
        (Path(repository) / "config/defaults/weathergenr_config.yml").as_posix(),
    )
    from blueearth_cst.experiment.method_revisions import STOCHASTIC, method_revision

    # Checks the live generator code against its pin before any identity uses it.
    method = method_revision(STOCHASTIC)
    code = repository_code_inventory(
        Path(repository), GENERATION_CODE_ENTRIES, GENERATION_INVENTORY_EXCLUDED
    )
    request = {
        "schema_version": "generation-request/3",
        "settings": {
            "n_realizations": realizations,
            "simulation_window": {"start": start, "end": end},
            "climate_perturbations": cfg["climate_perturbations"],
            "weathergen_config": Path(template).resolve().as_posix(),
            "seed": cfg.get("seed", DEFAULT_SEED),
            "run_group_id_capacity": cfg.get(
                "unit_id_capacity", (realizations + 1) * (count + 1)
            ),
        },
        "method_revision": method,
        "source": {
            "catalogs": [Path(p).resolve().as_posix() for p in catalogs],
            "climate": climate["selected"],
            "store": Path(store.store_dir).resolve().as_posix(),
            **(
                {"forcing_extraction": recipe.extraction_dict()}
                if recipe.extraction_fingerprint
                != normalize_forcing_recipe(climate["selected"]).extraction_fingerprint
                else {}
            ),
        },
        "water_year_start": resolve_water_year_start(
            climate.get("water_year_start")
        ).upper(),
        "template": Path(template).resolve().as_posix(),
    }
    request_path = (
        Path(project["project_dir"]).resolve()
        / "scenarios"
        / "_engine"
        / "requests"
        / identity_segment(content_sha256(request), "generation_request_id")
        / "request.json"
    )
    return dict(
        config=cfg,
        project_dir=project["project_dir"],
        store=store,
        source_extracts=source_extracts,
        region=region,
        start=start,
        end=end,
        historical_end=historical_end,
        n_realizations=realizations,
        n_design_points=count,
        capacity=cfg.get("unit_id_capacity", (realizations + 1) * (count + 1)),
        template=template,
        catalogs=catalogs,
        execution_catalogs=shared["data_sources"],
        code=code,
        method=method,
        request=request,
        request_path=request_path.as_posix(),
        collection_name=validate_collection_name(
            cfg.get("name", default_stochastic_name(start, end))
        ),
        source=climate["selected"],
        recipe=recipe,
    )


def snapshot_generation_input(
    project_root: Path, source: Path
) -> tuple[Path, str, int]:
    """Pin source bytes in a project-owned, content-addressed ordinary file.

    An existing snapshot is reusable only after its bytes verify. The temporary
    copy and final path are on one filesystem; exclusive hard-link publication
    prevents an existing pinned file from being replaced by a racing writer.
    The final file is never linked to the live source.
    """
    source = Path(source)
    if source.is_symlink():
        raise ValueError("generation source cannot be a symbolic link")
    source = source.resolve(strict=True)
    if not source.is_file():
        raise ValueError("generation source must be a regular file")
    before = source.stat()
    digest = hashlib.sha256()
    project_root = Path(project_root).resolve()
    target_root = project_root / "scenarios" / "_engine" / "generation_inputs"
    temporary = target_root / f".{uuid.uuid4().hex}.copy"
    target_root.mkdir(parents=True, exist_ok=True)
    if target_root.resolve() != target_root:
        raise ValueError("generation snapshot directory cannot be redirected")
    try:
        with source.open("rb") as reader, temporary.open("xb") as writer:
            while chunk := reader.read(1024 * 1024):
                writer.write(chunk)
                digest.update(chunk)
            writer.flush()
            os.fsync(writer.fileno())
        after = source.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError("generation source changed during snapshot capture")
        sha256 = digest.hexdigest()
        size = temporary.stat().st_size
        if size != before.st_size:
            raise ValueError("generation source size changed during snapshot capture")
        with source.open("rb") as reader:
            if hashlib.file_digest(reader, "sha256").hexdigest() != sha256:
                raise ValueError(
                    "generation source bytes changed during snapshot capture"
                )
        # The repo's 12-character handle, like request and collection folders;
        # the full digest stays in the file reference, and the byte check
        # below refuses a prefix collision rather than reusing the wrong file.
        destination = (
            target_root / identity_segment(sha256, "generation_input") / source.name
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.parent.resolve() != destination.parent:
            raise ValueError(
                "generation snapshot content directory cannot be redirected"
            )
        try:
            os.link(temporary, destination)
        except FileExistsError:
            pass
        if destination.is_symlink() or not destination.is_file():
            raise ValueError("generation snapshot path is not a regular file")
        with destination.open("rb") as reader:
            verified = hashlib.file_digest(reader, "sha256").hexdigest()
        if destination.stat().st_size != size or verified != sha256:
            raise ValueError("generation snapshot bytes differ from pinned source")
        temporary.unlink()
        destination.chmod(0o444)
        return destination, sha256, size
    finally:
        temporary.unlink(missing_ok=True)


def _historical_calendar(path: Path) -> str:
    with xr.open_dataset(path) as dataset:
        if "time" not in dataset.coords or dataset.sizes["time"] < 2:
            raise ValueError("generation historical source needs a time axis")
        return str(dataset.time.dt.calendar)


# Large store files already inside the project are referenced in place by path
# and hash; generation byte-checks them at initialization, provider binding and
# publication, so a change mid-run refuses publication. Small external inputs
# (generator template, catalogs) keep a content-addressed project copy.
_IN_PLACE_ROLES = {"historical_climate", "basin_cells"}


def _generation_input(project_root: Path, role: str, original: Path) -> Path:
    if role in _IN_PLACE_ROLES:
        live = Path(original)
        if live.is_symlink():
            raise ValueError("generation source cannot be a symbolic link")
        live = live.resolve(strict=True)
        if live.is_file() and live.is_relative_to(project_root):
            return live
    return snapshot_generation_input(project_root, original)[0]


def build_candidate_intent(
    settings: dict, source_identity: str = SOURCE_IDENTITY_V4
) -> dict:
    """Freeze a v2 WF3 scientific intent from project-owned source snapshots.

    ``source_identity`` selects the source projection and with it the content
    scheme of the historical climate store; only matching an existing /3
    collection passes ``SOURCE_IDENTITY_V3``.
    """
    if source_identity not in SOURCE_CONTENT_SCHEMES:
        raise ValueError(f"cannot build a {source_identity} candidate")
    content_scheme = SOURCE_CONTENT_SCHEMES[source_identity]
    project_root = Path(settings["project_dir"]).resolve()
    store = Path(settings["store"].store_dir)
    source_paths = {
        "historical_climate": store / "extract_historical.nc",
        "basin_cells": store / "basin_cells.csv",
        "generator_template": Path(settings["template"]),
        **{f"catalog_{i}": Path(path) for i, path in enumerate(settings["catalogs"])},
    }
    sources = []
    pinned_paths = {}
    for role, original in sorted(source_paths.items()):
        pinned = _generation_input(project_root, role, original)
        pinned_paths[role] = pinned
        metadata = {}
        if role == "historical_climate":
            metadata = {
                "content_scheme": content_scheme,
                "content_sha256": netcdf_content_sha256(pinned, content_scheme),
            }
        sources.append(
            {
                "role": role,
                "original_path": str(original.resolve()),
                "file": file_reference(pinned, "project_root", project_root),
                "metadata": metadata,
            }
        )
    interpretation = generation_interpretation(
        [pinned_paths[f"catalog_{i}"] for i in range(len(settings["catalogs"]))],
        settings["source"],
        **(
            {
                "recipe": settings["recipe"],
                "climate_nc": pinned_paths["historical_climate"],
            }
            if "recipe" in settings
            else {}
        ),
    )
    for source in sources:
        if source["role"].startswith("catalog_"):
            source["metadata"]["unit_interpretation_evidence"] = interpretation.evidence
    source_inventory = {
        "sources": sources,
        "interpretation": {
            "revision": interpretation.revision,
            "variables": [
                {"name": name, "units": units}
                for name, units in sorted(interpretation.variables)
            ],
            "calendar": _historical_calendar(pinned_paths["historical_climate"]),
            "time_label": "interval_end",
        },
    }
    cfg = settings["config"]
    perturbations = deepcopy(cfg["climate_perturbations"])
    spells = perturbations.get("spell_factors") or {}
    dry = validate_spell_factor(spells.get("dry"), "spell_factors.dry")
    wet = validate_spell_factor(spells.get("wet"), "spell_factors.wet")
    perturbations["spell_factors"] = {"dry": dry, "wet": wet}
    generator = build_weathergen_config(
        settings["n_realizations"],
        perturbations,
        "",
        "run_",
        pinned_paths["generator_template"],
        settings["end"],
        0,
        settings["request"]["water_year_start"],
        dry,
        wet,
        settings["historical_end"],
    )
    generator["generate_weather"]["out_dir"] = None
    for section, keys in (
        ("generate_weather", ("plot_dpi", "plot_device")),
        ("write_netcdf", ("file_suffix", "out_dir")),
    ):
        for key in keys:
            if key in generator[section]:
                generator[section][key] = {
                    "present": True,
                    "value": generator[section][key],
                }
            else:
                generator[section][key] = {"present": False, "value": None}
    selected = [
        scientific_source_entry(
            item["role"], item["file"], item["metadata"], source_identity
        )
        for item in sources
        if item["role"] in {"basin_cells", "historical_climate"}
    ]
    window = {"start": settings["start"], "end": settings["end"]}
    material = generation_seed_material_v2(
        n_realizations=settings["n_realizations"],
        simulation_window=window,
        climate_perturbations=perturbations,
        water_year_start=settings["request"]["water_year_start"],
        method_revision=settings["method"],
        sources=selected,
        generator_settings=generator_seed_projection(generator),
    )
    requested = cfg.get("seed", DEFAULT_SEED)
    resolved = (
        automatic_seed_v2(material)
        if requested == "auto"
        else resolve_seed(requested, "")
    )
    resolution = {
        "seed_request": requested,
        "resolved_seed": resolved,
        "projection": material,
        "projection_sha256": content_sha256(material),
    }
    resolution["seed_resolution_id"] = content_sha256(resolution)
    generator["generate_weather"]["seed"] = resolved
    generation = {
        "seed": {"requested": requested, "resolved": resolved},
        "seed_resolution": resolution,
        "run_group_id_capacity": settings["capacity"],
        "weathergen": generator,
        "climate_perturbations": perturbations,
    }
    spec = {
        "scenario_type": "stochastic",
        "n_realizations": settings["n_realizations"],
        "n_design_points": settings["n_design_points"],
        "unperturbed_per_realization": 1,
        "expected_run_count": settings["n_realizations"]
        * (settings["n_design_points"] + 1),
        "simulation_window": window,
        "pairing": "paired_across_design_points",
        "row_order": "rlz-major/unperturbed-first/st-id-ascending",
    }
    rows = stochastic_rows(
        settings["n_realizations"],
        settings["n_design_points"],
        unit_id_capacity=settings["capacity"],
    )
    semantic_rows = [
        {
            "evaluate": "true",
            "type": "stochastic",
            "rlz": dict(row.payload)["rlz"],
            "st_id": dict(row.payload)["st_id"],
        }
        for row in rows
    ]
    environment = stage_environment(
        ["hydromt", "xarray", "netCDF4", "PyYAML"], include_weathergen=True
    )
    # provider_code and environment are provenance: recorded, not identity.
    documents = {
        "generation_config": generation,
        "source_inventory": source_inventory,
        "provider_code": settings["code"],
        "environment": environment,
    }
    projections = {
        "generation_config": {
            "schema_version": "generation-config-identity/2",
            "resolved_seed": resolved,
            "generator_settings": material["generator_settings"],
            "climate_perturbations": perturbations,
            "simulation_window": window,
            "n_realizations": settings["n_realizations"],
            "water_year_start": material["water_year_start"],
        },
        "source_inventory": {
            "schema_version": source_identity,
            "sources": selected,
            "interpretation": source_inventory["interpretation"],
        },
        "key_packages": key_packages(environment, GENERATION_KEY_PACKAGES),
    }
    intent = {
        "schema_version": COLLECTION_INTENT,
        "canonicalization_id": "collection-canon/1",
        "collection_id": "0" * 64,
        "provider": {"name": "weathergenr", "method_revision": settings["method"]},
        "scenario_type": "stochastic",
        "scenario_spec": spec,
        "scenario_semantics_sha256": content_sha256(semantic_rows),
        "run_count": len(rows),
        "run_group_id_capacity": settings["capacity"],
        "run_group_id_width": len(str(settings["capacity"])),
        "documents": documents,
        "document_digests": {
            name: content_sha256(value) for name, value in documents.items()
        },
        "identity_projections": projections,
        "identity_digests": {
            name: content_sha256(value) for name, value in projections.items()
        },
    }
    intent["collection_id"] = collection_id_v2(intent)
    from blueearth_cst.experiment.scenario_collection_v2 import _profile

    _profile(intent)
    return intent


def _configured_name(settings: dict) -> str:
    """The configured or default name; partial settings fall back to the method."""
    if settings.get("collection_name"):
        return settings["collection_name"]
    window = settings["request"].get("settings", {}).get("simulation_window")
    if window is None:
        return "stochastic"
    return default_stochastic_name(window["start"], window["end"])


def build_create_plan(
    settings: dict,
    intent: dict,
    *,
    data_root: str | None = None,
    record_root: str | None = None,
) -> dict:
    """Build the immutable create decision before a generation DAG is parsed.

    A new set's folder is ``scenarios/<name>``; its records sit in the folder's
    ``_engine/``. Reuse passes the found marker's own roots, so retained sets
    keep their original paths.
    """
    request = settings["request"]
    request_id = content_sha256(request)
    collection_id = intent["collection_id"]
    data = data_root or f"scenarios/{_configured_name(settings)}"
    record = record_root or f"{data}/_engine"
    rows = stochastic_rows(
        settings["n_realizations"],
        settings["n_design_points"],
        unit_id_capacity=settings["capacity"],
    )
    typed_rows = [
        {
            "run_id": row.run_id,
            "evaluate": True,
            "type": "stochastic",
            "rlz": dict(row.payload)["rlz"],
            "st_id": dict(row.payload)["st_id"],
        }
        for row in rows
    ]
    outputs = {
        "data_root": data,
        "record_root": record,
        "archive_root": f"{data}/config",
        "generator_input": f"{data}/weathergenr/weathergenr_input.yml",
        "scenario_run_lookup": f"{data}/scenario_run_lookup.csv",
        "perturbation_lookup": f"{data}/perturbation_lookup.csv",
        "series": [
            {"run_id": row.run_id, "path": f"{data}/series/{row.run_id}.nc"}
            for row in rows
        ],
        "temporary_members": [
            {
                "run_id": row.run_id,
                "path": f"{data}/weathergenr/output/{row.run_id}.nc",
            }
            for row in rows
            if not row.derived_from
        ],
        "date_products": [
            {"role": role, "path": f"{data}/weathergenr/output/{role}.csv"}
            for role in ("sim_dates", "resampled_dates")
        ],
        "diagnostic_root": f"{data}/weathergenr/plots",
    }
    return {
        "schema_version": "generation-plan/1",
        "canonicalization_id": "collection-canon/1",
        "generation_request_id": request_id,
        "request": request,
        "request_sha256": request_id,
        "collection_id": collection_id,
        "intent": intent,
        "intent_sha256": content_sha256(intent),
        "documents": intent["documents"],
        "candidate_intent": intent,
        "candidate_intent_sha256": content_sha256(intent),
        "candidate_identity_digests": intent["identity_digests"],
        "creator_archive": None,
        "source_inventory_sha256": content_sha256(
            intent["documents"]["source_inventory"]
        ),
        "decision": "create",
        "collection_revision": None,
        "rows": typed_rows,
        "outputs": outputs,
        "path_base": "project_root",
        "counts": {
            "run_count": len(rows),
            "root_count": settings["n_realizations"],
            "perturbed_count": len(rows) - settings["n_realizations"],
        },
    }


def build_reuse_plan(settings: dict, candidate: dict, marker_path: Path) -> dict:
    """Pin a verified creator while retaining this request's candidate evidence."""
    from blueearth_cst.experiment.scenario_collection_v2 import read_collection_v2

    marker = read_collection_v2(marker_path)
    if marker["collection_id"] != candidate["collection_id"]:
        raise ValueError("ready collection identity differs from candidate")
    creator = read_canonical_json(Path(marker_path).parent / "collection_intent.json")
    for field in (
        "provider",
        "scenario_type",
        "scenario_spec",
        "scenario_semantics_sha256",
        "run_count",
        "run_group_id_capacity",
        "run_group_id_width",
        "identity_projections",
        "identity_digests",
    ):
        if candidate[field] != creator[field]:
            raise ValueError(f"ready creator {field} differs from candidate")
    # The reader validated the layout: named sets keep records in <set>/_engine,
    # retained sets in scenarios/_engine/collections/<id>.
    record_dir = Path(marker_path).resolve().parent
    depth = 3 if record_dir.name == "_engine" else 4
    plan = build_create_plan(
        settings,
        candidate,
        data_root=marker["data_root"],
        record_root="/".join(record_dir.parts[-depth:]),
    )
    plan.update(
        decision="reuse_ready",
        intent=creator,
        intent_sha256=content_sha256(creator),
        documents=creator["documents"],
        # The creator's, like the documents: a content-equal re-extraction pins
        # different source bytes, which stay this request's candidate evidence.
        source_inventory_sha256=content_sha256(
            creator["documents"]["source_inventory"]
        ),
        creator_archive=marker["archive"],
        collection_revision=marker["collection_revision"],
    )
    # The creator's own generator file: sets made before the rename stored it
    # as weathergenr/weather_generation_input.yml, which their archive binds.
    (stored,) = (
        item["file"]
        for item in marker["provider_products"]
        if item["role"] == "weather_generation_input"
    )
    if stored["path_base"] != "project_root":
        raise ValueError("ready creator generator input has an unexpected base")
    plan["outputs"]["generator_input"] = stored["path"]
    return plan


def source_identity_version(intent: object) -> object:
    """The source-identity version an intent's projection records, or None."""
    projections = (
        intent.get("identity_projections") if isinstance(intent, dict) else None
    )
    inventory = (
        projections.get("source_inventory") if isinstance(projections, dict) else None
    )
    return inventory.get("schema_version") if isinstance(inventory, dict) else None


def _legacy_ready_collection(
    settings: dict, project_root: Path
) -> tuple[dict, Path] | None:
    """A ready /3 collection matching this request under its own content scheme.

    A /3 collection hashed its store under ``netcdf-content/1``, so the current
    /4 candidate never equals it. The /3 candidate is built, which hashes the
    store once more, only when the project holds a ready /3 collection.
    """
    if not any(
        source_identity_version(
            read_canonical_json(path.with_name("collection_intent.json"))
        )
        == SOURCE_IDENTITY_V3
        for path in collection_marker_paths(project_root)
        if path.with_name("collection_intent.json").is_file()
    ):
        return None
    legacy = build_candidate_intent(settings, SOURCE_IDENTITY_V3)
    marker = find_ready_marker(project_root, legacy["collection_id"])
    return None if marker is None else (legacy, marker)


def select_generation_plan(settings: dict, candidate: dict) -> dict:
    """Choose ready reuse by identity, or create under a free name.

    Reuse never depends on the name: the same content under another configured
    name reuses the existing set. A new set never adopts an existing folder.
    A ready /3 collection is matched under its own scheme; its plan then carries
    the /3 candidate (``plan["candidate_intent"]``).
    """
    project_root = Path(settings["project_dir"]).resolve()
    marker = find_ready_marker(project_root, candidate["collection_id"])
    if marker is None and source_identity_version(candidate) == SOURCE_IDENTITY_V4:
        legacy = _legacy_ready_collection(settings, project_root)
        if legacy is not None:
            candidate, marker = legacy
    if marker is not None:
        return build_reuse_plan(settings, candidate, marker)
    segment = identity_segment(candidate["collection_id"], "collection_id")
    if any(
        path.exists()
        for path in (
            project_root / "scenarios" / "_engine" / "data" / segment,
            project_root / "scenarios" / "_engine" / "collections" / segment,
            project_root / "scenarios" / segment,
        )
    ):
        raise ValueError(
            "partial collection namespace exists; a fresh project or explicit repair is required"
        )
    name = allocate_collection_name(project_root, _configured_name(settings))
    return build_create_plan(settings, candidate, data_root=f"scenarios/{name}")


def publish_plan_pointer(settings: dict, plan: dict) -> tuple[Path, str]:
    """Publish one immutable plan, then atomically replace discovery pointer."""
    pointer_path = Path(settings["request_path"])
    if (
        pointer_path.name != "request.json"
        or pointer_path.parent.name
        != identity_segment(plan["generation_request_id"], "generation_request_id")
    ):
        raise ValueError("request pointer path differs from full request identity")
    pointer_path.parent.mkdir(parents=True, exist_ok=True)
    if pointer_path.exists():
        prior = read_canonical_json(pointer_path)
        if prior.get("generation_request_id") != plan["generation_request_id"]:
            raise ValueError(
                "request short-segment collision with another full identity"
            )
    plan_bytes = canonical_json_bytes(plan)
    plan_sha256 = hashlib.sha256(plan_bytes).hexdigest()
    plan_path = pointer_path.with_name(f"{plan_sha256}.json")
    try:
        atomic_record(plan_path, plan)
    except FileExistsError:
        if plan_path.read_bytes() != plan_bytes:
            raise ValueError(
                "immutable generation plan path has different bytes"
            ) from None
    pointer = {
        "schema_version": "scenario-request/2",
        "generation_request_id": plan["generation_request_id"],
        "plan_path": plan_path.name,
        "path_base": "request_directory",
        "plan_sha256": plan_sha256,
    }
    atomic_record(pointer_path, pointer, replace=True)
    return plan_path, plan_sha256


def read_pinned_plan(path: Path, expected_sha256: str, project_root: Path) -> dict:
    """Read the exact immutable plan selected before the generation DAG.

    The request pointer is discovery state and is deliberately not read here:
    replacing it after selection cannot redirect an executing job.
    """
    path = Path(path)
    root = Path(project_root).resolve()
    if path.is_symlink() or not path.is_file():
        raise ValueError("pinned generation plan is missing or aliased")
    path = path.resolve(strict=True)
    request_root = root / "scenarios" / "_engine" / "requests"
    if path.parent.parent != request_root or path.suffix != ".json":
        raise ValueError("pinned generation plan is outside request directory")
    if not isinstance(expected_sha256, str) or len(expected_sha256) != 64:
        raise ValueError("pinned generation plan digest is invalid")
    if path.name != f"{expected_sha256}.json":
        raise ValueError("pinned generation plan filename differs from digest")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError("pinned generation plan bytes differ")
    plan = read_canonical_json(path)
    if canonical_json_bytes(plan) != data:
        raise ValueError("pinned generation plan is not canonical")
    if plan.get("schema_version") != "generation-plan/1":
        raise ValueError("unsupported generation plan")
    request_id = content_sha256(plan["request"])
    if (
        request_id != plan["generation_request_id"]
        or request_id[:12] != path.parent.name
        or plan["request_sha256"] != request_id
    ):
        raise ValueError("pinned plan request identity differs")
    if content_sha256(plan["intent"]) != plan["intent_sha256"]:
        raise ValueError("pinned plan intent digest differs")
    if (
        plan["documents"] != plan["intent"]["documents"]
        or content_sha256(plan["candidate_intent"]) != plan["candidate_intent_sha256"]
        or plan["candidate_identity_digests"]
        != plan["candidate_intent"]["identity_digests"]
        or plan["collection_id"] != plan["intent"]["collection_id"]
        or plan["collection_id"] != plan["candidate_intent"]["collection_id"]
        or plan["source_inventory_sha256"]
        != content_sha256(plan["intent"]["documents"]["source_inventory"])
    ):
        raise ValueError("pinned plan documents or candidate identity differ")
    if plan["decision"] == "create":
        if (
            plan["intent"] != plan["candidate_intent"]
            or plan["creator_archive"] is not None
            or plan["collection_revision"] is not None
        ):
            raise ValueError("create plan carries reuse evidence")
    elif plan["decision"] == "reuse_ready":
        if not isinstance(plan["creator_archive"], dict) or not isinstance(
            plan["collection_revision"], str
        ):
            raise ValueError("reuse plan lacks creator evidence")
    else:
        raise ValueError("unsupported generation plan decision")
    from blueearth_cst.experiment.scenario_collection_v2 import _profile

    _profile(plan["intent"])
    return plan
