"""WF0--WF2 exact capture before Snakefile parsing."""

import json
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from blueearth_cst.shared import workflow_archive_launch as launch
from blueearth_cst.shared.config_composition import load_composed_config
from blueearth_cst.shared.config_paths import (
    resolve_project_paths,
    resolve_workflow_paths,
)
from blueearth_cst.shared.project_workflows import normalize_project_workflows
from blueearth_cst.shared.workflow_archive_launch import (
    CONTEXT_ENV,
    prepare_workflow,
    require_capture,
    split_config_overrides,
)
from blueearth_cst.shared.workflow_config_snapshot import (
    read_archive,
    resolve_file_reference,
)
from scripts import run_workflows

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("schema_version", [2, 3])
@pytest.mark.parametrize("legacy", [False, True])
def test_execution_yaml_uses_public_forcing_keys(tmp_path, schema_version, legacy):
    from blueearth_cst.shared.config_composition import load_composed_config
    from blueearth_cst.shared.forcing_recipe import resolve_climate_forcing
    from blueearth_cst.shared.named_forcings import internal_climate

    recipe = {
        "precip_source": "era5",
        "temp_correction": False,
        "press_correction": False,
        "pet": {"mode": "computed", "method": "makkink"},
    }
    # The deprecated companion spelling is still accepted inside a forcing set.
    recipe["temp_pet_source" if legacy else "temp_source"] = "era5"
    climate = {"forcings": {"era5": recipe}}
    root = tmp_path / "output"
    project = {
        "schema_version": schema_version,
        "project": {"project_dir": str(root), "catalog": []},
        "basin": {"region": "{'subbasin': [1, 2]}"},
        "climate": climate,
        "model": {"outvars": ["river discharge"]},
        "workflows": {"build_model": {"enabled": True, "config_path": "workflow.yml"}},
    }
    (tmp_path / "workflow.yml").write_text("{}\n", encoding="utf-8")
    source = tmp_path / "project.yml"
    source.write_text(yaml.safe_dump(project), encoding="utf-8")
    original = source.read_bytes()
    with warnings.catch_warnings(record=True) as initial:
        warnings.simplefilter("always", FutureWarning)
        execution, _ = prepare_workflow(
            "build_model",
            source,
            root,
            command=["snakemake", "all"],
            targets=["all"],
        )
    migrations = [item for item in initial if issubclass(item.category, FutureWarning)]
    # The legacy companion spelling warns once; modern sources never warn.
    assert len(migrations) == (1 if legacy else 0)
    staged = yaml.safe_load(execution.read_bytes())["climate"]
    staged_recipe = staged["forcings"]["era5"]
    assert "temp_pet_source" not in staged_recipe
    assert staged_recipe["precip_source"] == "era5"
    assert staged_recipe["temp_source"] == "era5"
    with warnings.catch_warnings(record=True) as reparsed:
        warnings.simplefilter("always", FutureWarning)
        loaded = load_composed_config(execution, entry="build_model")
    assert not [item for item in reparsed if issubclass(item.category, FutureWarning)]
    expected, _ = resolve_climate_forcing(
        internal_climate(climate), required=True, notices=False
    )
    assert loaded["climate"] == expected
    assert source.read_bytes() == original
    record = read_archive(root, "build_model", "config/build_model")
    archived = next(
        item for item in record["source_files"] if item["role"] == "project_config"
    )
    assert (
        root / "config/build_model" / archived["archived_path"]
    ).read_bytes() == original


@pytest.mark.parametrize("workflow_name", ["analyze_climate", "build_model"])
def test_a_relative_prepared_store_resolves_beside_the_authored_file(
    tmp_path, workflow_name
):
    case = tmp_path / "case" / "default"
    case.mkdir(parents=True)
    root = case / "output"
    climate = {
        "forcings": {
            "era5": {"precip_source": "era5"},
            "ext": {"precip_source": "era5", "prepared_store_dir": "../ext"},
        },
        "default_forcing": "era5",
    }
    project = {
        "schema_version": 3,
        "project": {"project_dir": str(root), "catalog": []},
        "basin": {"region": "{'subbasin': [1, 2]}"},
        "climate": climate,
        "model": {"outvars": ["river discharge"]},
        "workflows": {workflow_name: {"enabled": True, "config_path": "workflow.yml"}},
    }
    (case / "workflow.yml").write_text("{}\n", encoding="utf-8")
    source = case / "project.yml"
    source.write_text(yaml.safe_dump(project), encoding="utf-8")

    execution, _ = prepare_workflow(
        workflow_name, source, root, command=["snakemake", "all"], targets=["all"]
    )

    # The staged copy sits under _engine/, so a relative path re-anchored there
    # names a folder that does not exist (germany-ruhr, 2026-11-30).
    expected = (tmp_path / "case" / "ext").resolve()
    staged = yaml.safe_load(execution.read_bytes())["climate"]["forcings"]
    assert Path(staged["ext"]["prepared_store_dir"]) == expected
    assert "prepared_store_dir" not in staged["era5"]
    loaded = load_composed_config(execution, entry=workflow_name)["climate"]
    body = loaded["forcings"]["ext"]
    # WF0 receives comparison recipes in their public form, under ``forcing``.
    body = body.get("forcing", body)
    assert Path(body["prepared_store_dir"]) == expected


@pytest.mark.parametrize("workflow_name", launch.WORKFLOWS)
def test_execution_inputs_ignore_source_locations_and_other_enable_flags(
    tmp_path, workflow_name
):
    project = resolve_project_paths(
        normalize_project_workflows(
            yaml.safe_load((ROOT / "test_case/project_config_rapid.yml").read_text())
        ),
        ROOT / "test_case/project_config_rapid.yml",
    )
    project_root = tmp_path / "output"
    project["project"]["project_dir"] = str(project_root)
    catalog = tmp_path / "catalog.yml"
    catalog.write_bytes((ROOT / "config/catalogs/deltares_data.yml").read_bytes())
    project["project"]["catalog"] = [str(catalog)]
    stanza = project["workflows"][workflow_name]
    workflow_file = tmp_path / "workflow.yml"
    workflow_file.write_text(
        yaml.safe_dump(
            resolve_workflow_paths(
                yaml.safe_load(
                    (ROOT / "test_case" / stanza["config_path"]).read_bytes()
                ),
                ROOT / "test_case" / stanza["config_path"],
                workflow_name,
                project["schema_version"],
            )
        ),
        encoding="utf-8",
    )
    stanza["config_path"] = str(workflow_file)
    project_file = tmp_path / "project.yml"
    project_file.write_text(yaml.safe_dump(project, sort_keys=False), encoding="utf-8")

    def prepare(path):
        return prepare_workflow(
            workflow_name,
            path,
            project_root,
            command=["snakemake", "all"],
            targets=["all"],
        )[0]

    original = prepare(project_file)
    assert not (project_root / "config/runs").exists()
    assert (
        "edit the source"
        in (project_root / "config/README.md").read_text(encoding="utf-8").lower()
    )
    original_bytes = original.read_bytes()
    original_mtime = original.stat().st_mtime_ns
    for name in ("generate_scenarios", "simulate_system"):
        project["workflows"][name]["enabled"] = not project["workflows"][name][
            "enabled"
        ]
    project_file.write_text(yaml.safe_dump(project, sort_keys=False), encoding="utf-8")
    assert prepare(project_file) == original

    relocated = tmp_path / "relocated"
    relocated.mkdir()
    moved_workflow = relocated / "renamed-workflow.yml"
    moved_workflow.write_bytes(workflow_file.read_bytes() + b"\n# relocated config\n")
    moved_catalog = relocated / "renamed-catalog.yaml"
    moved_catalog.write_bytes(catalog.read_bytes())
    stanza["config_path"] = moved_workflow.name
    project["project"]["catalog"] = [str(moved_catalog)]
    moved_project = relocated / "renamed-project.yml"
    moved_project.write_text(yaml.safe_dump(project, sort_keys=False), encoding="utf-8")
    assert prepare(moved_project) == original
    assert original.read_bytes() == original_bytes
    assert original.stat().st_mtime_ns == original_mtime
    record = read_archive(project_root, workflow_name, f"config/{workflow_name}")
    assert record["loaded_config"] == load_composed_config(
        original, entry=workflow_name
    )
    archived_project = next(
        item for item in record["source_files"] if item["role"] == "project_config"
    )
    assert archived_project["original_path"] == str(moved_project)

    project["basin"]["resolution"] *= 2
    moved_project.write_text(yaml.safe_dump(project, sort_keys=False), encoding="utf-8")
    changed = prepare(moved_project)
    assert changed != original
    moved_catalog.write_bytes(moved_catalog.read_bytes() + b"\n# dependency changed\n")
    assert prepare(moved_project) != changed
    overridden_basin = dict(project["basin"], resolution=0.025)
    overridden, _ = prepare_workflow(
        workflow_name,
        moved_project,
        project_root,
        command=["snakemake", "all"],
        targets=["all"],
        overrides={"basin": overridden_basin},
    )
    assert overridden != prepare(moved_project)
    assert yaml.safe_load(overridden.read_bytes())["basin"]["resolution"] == 0.025


def test_preparse_capture_survives_source_edit(tmp_path, capsys):
    project = resolve_project_paths(
        normalize_project_workflows(
            yaml.safe_load((ROOT / "test_case/project_config_rapid.yml").read_text())
        ),
        ROOT / "test_case/project_config_rapid.yml",
    )
    source_workflow = ROOT / "test_case/project_config_rapid_analyze_climate.yml"
    workflow = tmp_path / source_workflow.name
    workflow.write_bytes(source_workflow.read_bytes())
    catalog = tmp_path / "catalog.yml"
    catalog.write_text("meta:\n  roots: [C:/data]\nera5:\n  uri: meteo/data.nc\n")
    project_root = tmp_path / "output"
    project["project"]["project_dir"] = str(project_root)
    project["project"]["catalog"] = [str(catalog)]
    project["workflows"]["analyze_climate"]["config_path"] = str(workflow)
    project_file = tmp_path / "project_config_test.yml"
    project_file.write_text(yaml.safe_dump(project), encoding="utf-8")
    source_bytes = workflow.read_bytes()

    execution, context = prepare_workflow(
        "analyze_climate",
        project_file,
        project_root,
        command=["snakemake", "all"],
        targets=["all"],
    )
    workflow.write_bytes(source_bytes + b"\n# late comment\n")
    record = read_archive(project_root, "analyze_climate", "config/analyze_climate")
    assert record["schema_version"] == "run-record/2"
    archived = next(
        entry
        for entry in record["source_files"]
        if entry["role"] == "workflow_config_analyze_climate"
    )
    assert (
        project_root / "config/analyze_climate" / archived["archived_path"]
    ).read_bytes() == source_bytes
    execution_project = yaml.safe_load(execution.read_bytes())
    for name, stanza in execution_project["workflows"].items():
        if name != "analyze_climate":
            assert "config_path" not in stanza
    assert yaml.safe_load(
        Path(
            execution_project["workflows"]["analyze_climate"]["config_path"]
        ).read_bytes()
    ) == yaml.safe_load(source_bytes)
    assert json.loads(context.read_text())["archive_id"] == record["archive_id"]
    assert "[config_composition] skipped unreadable" not in capsys.readouterr().out


def test_shared_dependency_stages_once_across_workflows(tmp_path):
    """A dependency shared by two workflows resolves to one execution path.

    Regression for the bug where each workflow staged its own copy of the same
    data catalog under its own bundle digest: WF0/WF1/WF2 declare byte-identical
    shared-foundation rules (delineate_region and friends) over that catalog,
    so a per-workflow staging path made Snakemake see a changed input set --
    and rebuild the whole foundation -- every time a different workflow last
    ran, even with nothing to redo.
    """
    project = resolve_project_paths(
        normalize_project_workflows(
            yaml.safe_load((ROOT / "test_case/project_config_rapid.yml").read_text())
        ),
        ROOT / "test_case/project_config_rapid.yml",
    )
    project_root = tmp_path / "output"
    project["project"]["project_dir"] = str(project_root)
    project["project"]["catalog"] = [str((ROOT / "config/catalogs/deltares_data.yml"))]
    locations = tmp_path / "output_locations.csv"
    locations.write_text("id,x,y\noutlet,1,2\n", encoding="utf-8")
    project["basin"]["output_locations"] = str(locations)
    for name, stanza in project["workflows"].items():
        if "config_path" in stanza:
            stanza["config_path"] = str(
                (ROOT / "test_case" / stanza["config_path"]).resolve()
            )
    project_file = tmp_path / "project_config_test.yml"
    project_file.write_text(yaml.safe_dump(project), encoding="utf-8")

    execution_a, _ = prepare_workflow(
        "analyze_climate",
        project_file,
        project_root,
        command=["snakemake", "all"],
        targets=["all"],
    )
    execution_b, _ = prepare_workflow(
        "build_model",
        project_file,
        project_root,
        command=["snakemake", "all"],
        targets=["all"],
    )
    execution_c, _ = prepare_workflow(
        "analyze_projections",
        project_file,
        project_root,
        command=["snakemake", "all"],
        targets=["all"],
    )
    catalog_a = yaml.safe_load(execution_a.read_bytes())["project"]["catalog"][0]
    catalog_b = yaml.safe_load(execution_b.read_bytes())["project"]["catalog"][0]
    catalog_c = yaml.safe_load(execution_c.read_bytes())["project"]["catalog"][0]
    assert catalog_a == catalog_b == catalog_c
    assert Path(catalog_a).is_relative_to(
        project_root / "config/_engine/execution_configs/_shared"
    )
    locations_a = yaml.safe_load(execution_a.read_bytes())["basin"]["output_locations"]
    locations_b = yaml.safe_load(execution_b.read_bytes())["basin"]["output_locations"]
    locations_c = yaml.safe_load(execution_c.read_bytes())["basin"]["output_locations"]
    assert locations_a == locations_b == locations_c
    assert Path(locations_a).is_relative_to(
        project_root / "config/_engine/execution_configs/_shared"
    )
    # WF0 and WF1 both include basin_overview.smk, whose plot_basin_map takes
    # the discharge file as input: one staged path, or the rule reruns on
    # every switch between the two workflows (t063).
    discharge_a, discharge_b = (
        yaml.safe_load(path.read_bytes())["observations"]["river_discharge"]["path"]
        for path in (execution_a, execution_b)
    )
    assert discharge_a == discharge_b
    assert Path(discharge_a).is_relative_to(
        project_root / "config/_engine/execution_configs/_shared"
    )


def test_execution_config_schema_moves_immutable_bundle_directory(
    tmp_path, monkeypatch
):
    """A staging-format change gets a new bundle path for unchanged sources."""
    project = resolve_project_paths(
        normalize_project_workflows(
            yaml.safe_load((ROOT / "test_case/project_config_rapid.yml").read_text())
        ),
        ROOT / "test_case/project_config_rapid.yml",
    )
    project_root = tmp_path / "output"
    project["project"]["project_dir"] = str(project_root)
    project["project"]["catalog"] = [str((ROOT / "config/catalogs/deltares_data.yml"))]
    stanza = project["workflows"]["analyze_climate"]
    stanza["config_path"] = str((ROOT / "test_case" / stanza["config_path"]).resolve())
    project_file = tmp_path / "project_config_test.yml"
    project_file.write_text(yaml.safe_dump(project), encoding="utf-8")

    monkeypatch.setattr(launch, "EXECUTION_CONFIG_SCHEMA_VERSION", "legacy")
    legacy, _ = prepare_workflow(
        "analyze_climate",
        project_file,
        project_root,
        command=["snakemake", "all"],
        targets=["all"],
    )
    monkeypatch.setattr(launch, "EXECUTION_CONFIG_SCHEMA_VERSION", "current")
    current, _ = prepare_workflow(
        "analyze_climate",
        project_file,
        project_root,
        command=["snakemake", "all"],
        targets=["all"],
    )

    assert legacy.parent != current.parent
    assert legacy.is_file()
    assert current.is_file()


def test_projection_catalog_and_store_index_stage_as_siblings(tmp_path):
    """`cmip6_data.yml` and `cmip6_store_index.json` must land in ONE shared
    subfolder even though their bytes (and therefore per-file content hashes)
    differ.

    Regression: staging keyed each dependency by its OWN content hash, so the
    catalog and its store index -- deliberately bucketed together under
    "projection_catalog" -- still landed in two DIFFERENT hash subfolders
    whenever their bytes differed (always, in practice: one is YAML, the
    other a generated JSON crawl). `analyze_projections.smk` finds the index
    by guessing "beside the catalog" (`STORE_INDEX = Path(DATA_SOURCES).parent
    / "cmip6_store_index.json"`, a documented D12 invariant, not a
    coincidence), so the guess silently missed and every series was staged
    with empty pins -- degrading not just physical-identity digesting but
    calendar detection, which refuses outright when it has no pin to read a
    store from.
    """
    project = resolve_project_paths(
        normalize_project_workflows(
            yaml.safe_load((ROOT / "test_case/project_config_rapid.yml").read_text())
        ),
        ROOT / "test_case/project_config_rapid.yml",
    )
    project_root = tmp_path / "output"
    project["project"]["project_dir"] = str(project_root)
    project["project"]["catalog"] = [str((ROOT / "config/catalogs/deltares_data.yml"))]
    stanza = project["workflows"]["analyze_projections"]
    stanza["config_path"] = str((ROOT / "test_case" / stanza["config_path"]).resolve())
    catalog = tmp_path / "cmip6_data.yml"
    index = tmp_path / "cmip6_store_index.json"
    catalog.write_text(
        (ROOT / "config/catalogs/cmip6_data.yml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    # Deliberately different bytes from the catalog, as a real crawl output is.
    index.write_text('{"sources": {}}', encoding="utf-8")
    workflow_config = yaml.safe_load(
        (ROOT / "test_case" / stanza["config_path"]).read_text()
    )
    workflow_config["projections_catalog"] = str(catalog)
    workflow_file = tmp_path / "project_config_rapid_analyze_projections.yml"
    workflow_file.write_text(yaml.safe_dump(workflow_config), encoding="utf-8")
    stanza["config_path"] = str(workflow_file)
    project_file = tmp_path / "project_config_test.yml"
    project_file.write_text(yaml.safe_dump(project), encoding="utf-8")

    execution, _ = prepare_workflow(
        "analyze_projections",
        project_file,
        project_root,
        command=["snakemake", "all"],
        targets=["all"],
    )
    execution_workflow = yaml.safe_load(
        Path(
            yaml.safe_load(execution.read_bytes())["workflows"]["analyze_projections"][
                "config_path"
            ]
        ).read_bytes()
    )
    staged_catalog = Path(execution_workflow["projections_catalog"])
    staged_index = staged_catalog.parent / "cmip6_store_index.json"
    assert staged_index.is_file()
    assert staged_index.read_text(encoding="utf-8") == index.read_text(encoding="utf-8")


def test_a_staged_toolbox_projection_catalog_is_not_a_user_catalog(tmp_path):
    """The runner stages the default catalog; the copy is still the toolbox's.

    Regression (t050): `is_user_catalog` compared the PATH with the generated
    catalog, so the staged copy under `_engine/execution_configs/_shared/`
    counted as a user catalog and every fetch failed user admission.
    """
    from blueearth_cst.projections.fetch_gcm_raw import is_user_catalog

    project = resolve_project_paths(
        normalize_project_workflows(
            yaml.safe_load((ROOT / "test_case/project_config_rapid.yml").read_text())
        ),
        ROOT / "test_case/project_config_rapid.yml",
    )
    project_root = tmp_path / "output"
    project["project"]["project_dir"] = str(project_root)
    project["project"]["catalog"] = [str(ROOT / "config/catalogs/deltares_data.yml")]
    stanza = project["workflows"]["analyze_projections"]
    stanza["config_path"] = str((ROOT / "test_case" / stanza["config_path"]).resolve())
    # The rapid set omits `projections_catalog`, so composition selects the default.
    assert "projections_catalog" not in yaml.safe_load(
        Path(stanza["config_path"]).read_text()
    )
    project_file = tmp_path / "project_config_test.yml"
    project_file.write_text(yaml.safe_dump(project), encoding="utf-8")

    execution, _ = prepare_workflow(
        "analyze_projections",
        project_file,
        project_root,
        command=["snakemake", "all"],
        targets=["all"],
    )
    staged_catalog = Path(
        load_composed_config(execution, "analyze_projections")["workflows"][
            "analyze_projections"
        ]["catalog"]
    )
    assert staged_catalog.is_relative_to(project_root.resolve())
    assert not is_user_catalog(staged_catalog)


def test_raw_execution_refuses_without_capture(monkeypatch, tmp_path):
    monkeypatch.delenv(CONTEXT_ENV, raising=False)
    with pytest.raises(ValueError, match="pre-parse source capture"):
        require_capture("build_model", str(tmp_path / "project.yml"))
    require_capture("build_model", str(tmp_path / "project.yml"), dry_run=True)


def test_config_overrides_are_captured_before_forwarding():
    overrides, forwarded = split_config_overrides(
        ["--config", "debug=true", "--keep-going"]
    )
    assert overrides == {"debug": True}
    assert forwarded == ["--keep-going"]
    with pytest.raises(ValueError, match="--configfile"):
        split_config_overrides(["--configfile", "other.yml"])


def test_all_workflow_wrapper_routes_wf0_through_capture(tmp_path, monkeypatch):
    project = resolve_project_paths(
        normalize_project_workflows(
            yaml.safe_load((ROOT / "test_case/project_config_rapid.yml").read_text())
        ),
        ROOT / "test_case/project_config_rapid.yml",
    )
    output = tmp_path / "output"
    project["project"]["project_dir"] = str(output)
    for name, stanza in project["workflows"].items():
        stanza["enabled"] = name == "analyze_climate"
        if "config_path" in stanza:
            stanza["config_path"] = str(
                (ROOT / "test_case" / stanza["config_path"]).resolve()
            )
    config = tmp_path / "project_config_test.yml"
    config.write_text(yaml.safe_dump(project), encoding="utf-8")
    commands = []

    def fake_run(command, **kwargs):
        if command[0] == "git":
            return SimpleNamespace(returncode=0, stdout="a" * 40 + "\n", stderr="")
        commands.append((command, kwargs))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(
        run_workflows,
        "run_project_child",
        lambda cmd, **kwargs: fake_run(cmd, **kwargs).returncode,
    )
    assert run_workflows.run(str(config), cores=1, extra=[]) == 0
    assert len(commands) == 1
    command, kwargs = commands[0]
    assert command[command.index("--configfile") + 1] != str(config)
    assert CONTEXT_ENV in kwargs["env"]
    record = read_archive(output, "analyze_climate", "config/analyze_climate")
    assert record["schema_version"] == "run-record/2"
    assert record["invocation"]["entry_point"] == "scripts/run_workflows.py"
    invocation_paths = (output / "config/_engine/invocations").glob("*.json")
    invocations = [
        json.loads(path.read_text(encoding="utf-8")) for path in invocation_paths
    ]
    parent = next(item for item in invocations if item["workflow"] is None)
    child = next(item for item in invocations if item["workflow"] == "analyze_climate")
    assert child["invocation_id"] == record["invocation_id"]
    assert child["parent_invocation_id"] == parent["invocation_id"]
    assert resolve_file_reference(
        child["configuration"]["run_record"], {"project_root": output}
    ).is_relative_to(output / "config/_engine/snapshots/analyze_climate")


@pytest.mark.parametrize(
    "argv, expected",
    [
        (["snakemake", "all", "--dry-run"], True),
        (["snakemake", "all", "-n"], True),
        (["snakemake", "all", "--unlock"], True),
        (["snakemake", "all", "--unlock", "--dry-run"], True),
        (["snakemake", "all", "--touch"], True),
        (["snakemake", "all", "--delete-all-output"], True),
        (["snakemake", "--list-rules"], True),
        (["snakemake", "all", "-c", "3"], False),
        (["snakemake", "all", "--forceall"], False),
    ],
)
@pytest.mark.parametrize("workflow_name", launch.WORKFLOWS)
def test_non_producing_invocations_need_no_capture(
    argv, expected, workflow_name, monkeypatch
):
    from blueearth_cst.shared.workflow_archive_launch import non_producing_invocation

    assert non_producing_invocation(argv) is expected
    monkeypatch.delenv(CONTEXT_ENV, raising=False)
    monkeypatch.setattr("sys.argv", argv)
    if expected:
        assert require_capture(workflow_name, "project.yml") is None
    else:
        with pytest.raises(ValueError, match="requires scripts/run_workflow.py"):
            require_capture(workflow_name, "project.yml")


def test_a_relative_uri_catalog_stages_anchored_at_its_authored_folder(tmp_path):
    """A case catalog with relative locators runs from its staged copy.

    The copy lives under the project's ``_engine/``; without an anchor HydroMT
    would resolve each relative ``uri`` beside the copy and find nothing.
    """
    import hydromt

    data = tmp_path / "case" / "sources"
    (data / "climate").mkdir(parents=True)
    catalog = data / "local-catalog.yml"
    catalog.write_text(
        "meta:\n  version: 2022.7\n"
        "chirps:\n  data_type: RasterDataset\n"
        "  uri: climate/CHIRPS_{year}.nc\n  driver:\n    name: raster_xarray\n",
        encoding="utf-8",
    )
    staged = launch.stage_shared_dependency(
        tmp_path / "project", "project_catalog_0", catalog, catalog=True
    )

    assert yaml.safe_load(staged.read_text())["meta"]["root"] == data.as_posix()
    source = hydromt.DataCatalog(data_libs=[str(staged)]).get_source("chirps")
    assert Path(str(source.full_uri)) == data / "climate" / "CHIRPS_{year}.nc"


@pytest.mark.parametrize(
    "meta",
    ["meta:\n  roots: [C:/data, /mnt/data]\n", "meta:\n  root: C:/data\n", ""],
)
def test_an_already_resolvable_catalog_stages_byte_identically(tmp_path, meta):
    """Absolute roots, or no relative locator at all, keep the authored bytes.

    The staged path is content-addressed, so changing these bytes would reschedule
    every rule that declares an existing project's catalog.
    """
    catalog = tmp_path / "catalog.yml"
    uri = "meteo/era5.zarr" if meta else "C:/data/meteo/era5.zarr"
    catalog.write_text(f"{meta}era5:\n  uri: {uri}\n", encoding="utf-8")

    staged = launch.stage_shared_dependency(
        tmp_path / "project", "project_catalog_0", catalog, catalog=True
    )

    assert staged.read_bytes() == catalog.read_bytes()


def test_a_relative_catalog_root_is_refused(tmp_path):
    catalog = tmp_path / "catalog.yml"
    catalog.write_text(
        "meta:\n  roots: [data]\nera5:\n  uri: era5.zarr\n", encoding="utf-8"
    )

    with pytest.raises(ValueError, match="relative root"):
        launch.stage_shared_dependency(
            tmp_path / "project", "project_catalog_0", catalog, catalog=True
        )


def test_a_dry_run_plans_against_the_config_a_real_launch_staged(tmp_path):
    """Dry runs and real runs pass the same configfile and catalog paths (t069).

    Planned against the authored config, a dry run saw other catalog paths in
    the rule params than the real run recorded, and reported reruns that a
    real run would not do. The plan writes nothing.
    """
    root = tmp_path / "output"
    catalog = tmp_path / "catalog.yml"
    catalog.write_text("meta:\n  version: v1\n", encoding="utf-8")
    project = {
        "schema_version": 3,
        "project": {"project_dir": str(root), "catalog": [str(catalog)]},
        "basin": {"region": "{'subbasin': [1, 2]}"},
        "climate": {"forcings": {"era5": {"precip_source": "era5"}}},
        "model": {"outvars": ["river discharge"]},
        "workflows": {"build_model": {"enabled": True, "config_path": "workflow.yml"}},
    }
    (tmp_path / "workflow.yml").write_text("{}\n", encoding="utf-8")
    source = tmp_path / "project.yml"
    source.write_text(yaml.safe_dump(project), encoding="utf-8")

    assert launch.dry_run_execution_config("build_model", source, root) is None
    assert not (root / "config").exists()

    execution, _ = prepare_workflow(
        "build_model", source, root, command=["snakemake", "all"], targets=["all"]
    )
    before = sorted(p for p in (root / "config").rglob("*"))
    assert launch.dry_run_execution_config("build_model", source, root) == execution
    assert sorted(p for p in (root / "config").rglob("*")) == before

    catalog.write_text("meta:\n  version: v2\n", encoding="utf-8")
    assert launch.dry_run_execution_config("build_model", source, root) is None
