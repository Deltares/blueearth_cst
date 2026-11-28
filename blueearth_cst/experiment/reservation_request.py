"""Early scientific request projection, independent of prepared source contents."""

import stat
from copy import deepcopy
from datetime import date, datetime
from pathlib import Path

from blueearth_cst.experiment.catalog_identity import (
    bindings_from_catalog_documents,
    catalog_input,
)
from blueearth_cst.experiment.content_identity import content_sha256
from blueearth_cst.shared.config_composition import (
    capture_configuration_sources,
    compose_captured_config,
)
from blueearth_cst.shared.model_registry import selected_model_root
from blueearth_cst.shared.project_workflows import normalize_project_workflows
from blueearth_cst.shared.provenance import file_sha256
from blueearth_cst.shared.yaml_documents import parse_yaml_document


def _ordinary_file(locator: str | Path) -> Path:
    """Reject redirected captured inputs before resolving their original locator."""
    path = Path(locator).absolute()
    for part in (path, *path.parents):
        if part.exists() or part.is_symlink():
            attributes = getattr(part.lstat(), "st_file_attributes", 0)
            if part.is_symlink() or attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                raise ValueError(f"captured input is redirected: {part}")
    path = path.resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"captured input is not an ordinary file: {path}")
    return path


def _json_value(value):
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Path):
        return value.as_posix()
    if value is None or type(value) in (str, int, float, bool):
        return value
    raise ValueError(f"unsupported semantic input value: {type(value).__name__}")


def _catalog_value(path, data=None):
    """Capture source semantics and root context without loading HydroMT."""
    original = _ordinary_file(path)
    raw = parse_yaml_document(original.read_bytes() if data is None else data)
    return _json_value(catalog_input(raw, original))


def _catalog_source_names(config, *, generate, model, documents):
    """Enumerate catalog roles before producers resolve their physical inputs."""
    from blueearth_cst.shared.forcing_recipe import normalize_forcing_recipe
    from blueearth_cst.shared.named_forcings import composed_forcing_ids
    from blueearth_cst.shared.wf3_science import (
        DEFAULT_BASIN_INDEX,
        DEFAULT_HYDROGRAPHY,
        historical_catalog_sources,
    )

    climate = config["climate"]
    selected = normalize_forcing_recipe(climate["selected"], climate.get("forcing"))
    names = {selected.precip_source, selected.orography_source}
    sources = (config.get("basin") or {}).get("sources") or {}
    hydrography = sources.get("hydrography", DEFAULT_HYDROGRAPHY)
    definitions = climate.get("forcings") or {}

    def recipe(name):
        forcing = definitions[name]
        return normalize_forcing_recipe(forcing["selected"], forcing.get("forcing"))

    if generate or model is not None:
        names.update((hydrography, sources.get("basin_index", DEFAULT_BASIN_INDEX)))
    if generate:
        default = climate.get("default_forcing")
        active = recipe(default) if default in definitions else selected
        names.update(historical_catalog_sources(active, hydrography))
    if model is not None:
        from blueearth_cst.spatial.config import parse_spatial_config

        spatial = parse_spatial_config(config["basin"], model)
        names.update(vars(spatial.sources).values())
        for name in composed_forcing_ids(climate, model) or (None,):
            active = selected if name is None else recipe(name)
            names.update(historical_catalog_sources(active, hydrography))
            names.add(active.orography_source)

        def references(value):
            if isinstance(value, dict):
                for key, child in value.items():
                    if isinstance(child, str) and key.endswith("_fn"):
                        yield child
                    else:
                        yield from references(child)
            elif isinstance(value, list):
                for child in value:
                    yield from references(child)

        names.update(references(documents))
    return {name for name in names if isinstance(name, str)}


def _local_inputs(basin):
    inputs = []
    region = basin.get("region")
    for role, locator in (
        ("region", region),
        ("output_locations", basin.get("output_locations")),
    ):
        if not isinstance(locator, str):
            continue
        path = Path(locator)
        if role == "region" and not path.is_file():
            continue  # Upstream region expressions and mappings are not files.
        original = _ordinary_file(path)
        inputs.append(
            {"role": role, "path": original.as_posix(), "sha256": file_sha256(original)}
        )
    return inputs


def generation_request(config, repository, *, captures=None):
    """Reuse the effective generator builder and its closed scientific projection."""
    from blueearth_cst.experiment.generation_plan import (
        generation_configuration,
        generator_seed_projection,
    )
    from blueearth_cst.experiment.prepare_weathergen_config import (
        build_weathergen_config,
    )
    from blueearth_cst.shared.wf3_science import (
        DEFAULT_BASIN_INDEX,
        DEFAULT_HYDROGRAPHY,
        DEFAULT_SEED,
        validate_spell_factor,
        window_year_pair,
    )

    settings = generation_configuration(config, repository, stage=False)
    if captures is not None:
        template = _ordinary_file(settings["template"])
        captures.append(("generator_template", template, template.read_bytes()))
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
        settings["template"],
        settings["end"],
        0,
        settings["request"]["water_year_start"],
        dry,
        wet,
        settings["historical_end"],
    )
    basin = config["basin"]
    climate = config["climate"]
    sources = basin.get("sources") or {}
    start, end = window_year_pair(climate["window"], "climate.window")
    return {
        "schema_version": "reservation-generation-request/2",
        "n_realizations": settings["n_realizations"],
        "simulation_window": {"start": settings["start"], "end": settings["end"]},
        "climate_perturbations": perturbations,
        "water_year_start": settings["request"]["water_year_start"],
        "requested_seed": cfg.get("seed", DEFAULT_SEED),
        "generator_settings": generator_seed_projection(generator),
        "run_group_id_capacity": settings["capacity"],
        "source_request": {
            "region": basin["region"],
            "climate_source": climate["selected"],
            "historical_window": {"start": start, "end": end},
            "hydrography": sources.get("hydrography", DEFAULT_HYDROGRAPHY),
            "basin_index": sources.get("basin_index", DEFAULT_BASIN_INDEX),
            "local_inputs": _local_inputs(basin),
        },
        # The generator's declared method revision, not its code bytes (t038).
        "method_revision": settings["method"],
    }


def delta_request(config: dict, root: Path) -> dict:
    """The delta science a pending WF4 selection is bound to (design §6.1).

    Only authored settings and the historical location: no input hashes or
    existence, so the request stays stable while WF0-WF2 produce inputs within
    one invocation. The published set is checked against it at binding.
    """
    from blueearth_cst.experiment.delta_generation import historical_binding

    settings = {
        key: value
        for key, value in config["workflows"]["generate_scenarios"][
            "delta_change"
        ].items()
        if key != "name"
    }
    historical = historical_binding(config, settings)
    path = Path(historical["path"]).resolve()
    return {
        "schema_version": "reservation-delta-request/1",
        "settings": settings,
        "historical": {
            "path": path.relative_to(root).as_posix()
            if path.is_relative_to(root)
            else path.as_posix(),
            "source": historical["source"],
            "recipe": historical["recipe"],
        },
    }


def capture_request(
    config_path, repository, *, execute_generation=False, execute_model=False
):
    """Return approved Request and exact (role, path, bytes) captures before producers."""
    from blueearth_cst.experiment.content_identity import confined_path
    from blueearth_cst.shared.snake_utils import (
        DEFAULT_WFLOW_OUTVARS,
        resolve_simulation_window,
    )
    from blueearth_cst.shared.wf3_science import window_year_pair
    from blueearth_cst.shared.workflow_config_snapshot import file_reference

    path = _ordinary_file(config_path)
    raw = normalize_project_workflows(parse_yaml_document(path.read_bytes()), path)
    simulation_stanza = raw["workflows"]["simulate_system"]
    simulation = parse_yaml_document(
        (path.parent / simulation_stanza["config_path"]).read_bytes()
    )
    need_generation = execute_generation or "scenario_collection" not in simulation
    for name in ("simulate_system", "generate_scenarios", "build_model"):
        if name == "generate_scenarios" and not need_generation:
            continue
        if name == "build_model" and not execute_model:
            continue
        _ordinary_file(path.parent / raw["workflows"][name]["config_path"])
    sections = ["project", "basin", "climate", "model", "workflows.simulate_system"]
    if need_generation:
        sections.append("workflows.generate_scenarios")
    if execute_model:
        sections.append("workflows.build_model")
    buffers = capture_configuration_sources(path, "simulate_system", sections)
    config, _ = compose_captured_config(
        buffers[0], buffers, "simulate_system", sections
    )
    root = Path(config["project"]["project_dir"]).resolve()
    captures = []
    for source in buffers:
        role = (
            "project" if source.id == "project" else source.id.removeprefix("workflow_")
        )
        captures.append((role, source.original_path, source.data))
    catalogs = config["project"]["catalog"]
    catalogs = [catalogs] if isinstance(catalogs, str) else list(catalogs)
    semantic_catalogs = []
    for index, locator in enumerate(catalogs):
        original = _ordinary_file(locator)
        data = original.read_bytes()
        semantic_catalogs.append(_catalog_value(original, data))
        captures.append((f"catalog_{index}", original, data))
    from blueearth_cst.shared.generation_config import generation_method

    delta = need_generation and generation_method(config) == "delta_change"
    basin = config.get("basin") or {}
    # Delta generation uses the retained historical extract and projection
    # products. Basin files are captured only by producers that consume them.
    local = (
        _local_inputs(basin) if execute_model or (need_generation and not delta) else []
    )
    for item in local:
        original = Path(item["path"])
        captures.append((item["role"], original, original.read_bytes()))
    generated = (
        generation_request(config, repository, captures=captures)
        if need_generation and not delta
        else None
    )
    model_request = None
    model_settings = None
    documents = {}
    if execute_model:
        model_settings = config["workflows"]["build_model"]
        # Evaluation and named retention consume historical responses; neither
        # changes the physical model or the stress-test simulation request.
        allowed = {
            "enabled",
            "engine",
            "observations",
            "simulation_window",
            "output",
            "evaluation",
            "historical_run",
            "historical_forcings",
            "forcing_plots",
            "plotting",
        }
        unknown = set(model_settings) - allowed
        if unknown:
            raise ValueError(f"unclassified build_model fields: {sorted(unknown)}")
        engine = model_settings.get("engine") or {}
        if set(engine) - {"build_config", "waterbodies_config"}:
            raise ValueError("unclassified build_model.engine fields")
        for key, role, default in (
            ("build_config", "build_template", "config/defaults/wflow_build_model.yml"),
            (
                "waterbodies_config",
                "waterbodies_template",
                "config/defaults/wflow_update_waterbodies.yml",
            ),
        ):
            original = _ordinary_file(engine.get(key, default))
            data = original.read_bytes()
            documents[key] = parse_yaml_document(data)
            captures.append((role, original, data))
        start, end = window_year_pair(
            resolve_simulation_window(config["climate"], model_settings),
            "build_model.simulation_window",
        )
        model_request = {
            "basin": dict(basin),
            "climate": {
                "selected": config["climate"]["selected"],
                "window": config["climate"]["window"],
            },
            "engine": documents,
            "simulation_window": {"start": start, "end": end},
            "local_inputs": local,
        }
        from blueearth_cst.shared.grid_output import normalize_grid_output

        grid = normalize_grid_output(model_settings.get("output"))
        from blueearth_cst.shared.csv_output import normalize_csv_output

        model_request["csv"] = normalize_csv_output(model_settings.get("output"))
        if grid is not None:
            model_request["netcdf_grid"] = grid
    workflow = config["workflows"]["simulate_system"]
    unknown = set(workflow) - {
        "enabled",
        "experiment_name",
        "operation",
        "scenario_collection",
        "indicators",
        "compute",
        "include_unperturbed",
        "initialization",
        "historical_forcing",
        "output",
        # Analysis intent, never simulation identity.
        "operations",
        "indicator_sets",
        "indicator_set_definitions",
        "indicator_selection",
        "indicator_evaluation",
    }
    if unknown:
        raise ValueError(f"unclassified simulate_system fields: {sorted(unknown)}")
    compute = workflow.get("compute") or {}
    unknown_compute = set(compute) - {
        "julia_threads",
        "max_parallel_batches",
        "batch_size_max",
        "batch_size",
        "disk_headroom_gb",
    }
    if unknown_compute:
        raise ValueError(
            f"unclassified simulate_system.compute fields: {sorted(unknown_compute)}"
        )
    manifest = None
    mode = "project-generation"
    if "scenario_collection" in workflow:
        from blueearth_cst.experiment.collection_resolution import (
            resolve_explicit_collection_v2,
        )

        selected, _ = resolve_explicit_collection_v2(
            workflow["scenario_collection"], root
        )
        manifest_path = Path(selected["manifest_path"]).resolve(strict=True)
        if not manifest_path.is_relative_to(root):
            raise ValueError("selected collection must lie in the project root")
        manifest = file_reference(manifest_path, "project_root", root)
        mode = "explicit-manifest"
    selection = {"mode": mode, "manifest": manifest}
    if delta and manifest is None:
        selection = {
            "mode": "delta-generation",
            "manifest": None,
            "delta": delta_request(config, root),
        }
    catalog_names = _catalog_source_names(
        config,
        generate=need_generation and not delta,
        model=model_settings,
        documents=documents,
    )
    request = {
        "schema_version": "experiment-request/3",
        "generation": generated,
        "selection": selection,
        "input_catalogs": {
            "archive_count": len(semantic_catalogs),
            "bindings": bindings_from_catalog_documents(
                semantic_catalogs, catalog_names
            ),
        },
        "simulation": {
            "climate_source": config["climate"]["selected"],
            "model_root": confined_path(
                root, selected_model_root(root, config).relative_to(root).as_posix()
            )
            .relative_to(root)
            .as_posix(),
            "outvars": list(
                config.get("model", {}).get("outvars", DEFAULT_WFLOW_OUTVARS)
            ),
            "model_request": model_request,
        },
    }
    from blueearth_cst.experiment.simulation_runs import include_unperturbed

    # Omission and true preserve the existing reservation identity.
    if not include_unperturbed(workflow):
        request["simulation"]["include_unperturbed"] = False
    forcing_id = config["climate"].get("forcing_id")
    if forcing_id is not None:
        # Named recipes may share a source; legacy requests keep their identity.
        request["simulation"]["historical_forcing"] = forcing_id
    if "initialization" in workflow:
        from blueearth_cst.experiment.simulation_runs import initialization

        # Omission keeps the request identity; the default is resolved and
        # recorded with the bound state file in the simulation intent.
        request["simulation"]["initialization"] = initialization(workflow)
    from blueearth_cst.shared.grid_output import normalize_grid_output

    grid = normalize_grid_output(workflow.get("output"))
    from blueearth_cst.shared.csv_output import normalize_csv_output

    request["simulation"]["csv"] = normalize_csv_output(workflow.get("output"))
    if grid is not None:
        request["simulation"]["netcdf_grid"] = grid
    request = _json_value(request)
    content_sha256(request)  # Reject non-finite/unsupported values before allocation.
    for role, original, data in captures:
        if original.read_bytes() != data:
            raise ValueError(f"{role} source changed during request capture")
    return request, captures
