"""The WF3 planner emits a reader-checked v2 intent from pinned inputs."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from blueearth_cst.experiment import generation_plan
from blueearth_cst.experiment.forcing_descriptor import UnitInterpretation
from blueearth_cst.experiment.scenario_collection_v2 import _profile
from blueearth_cst.shared.config_composition import load_composed_config
from tests._v2_experiment import KEY_PACKAGES


def test_default_generator_template_is_independent_of_working_directory(
    tmp_path, monkeypatch
):
    root = Path(__file__).resolve().parents[1]
    config = load_composed_config(
        root / "test_case/project_config_rapid.yml", entry="generate_scenarios"
    )
    monkeypatch.chdir(root)
    launcher = generation_plan.generation_configuration(config, root, stage=False)
    monkeypatch.chdir(tmp_path)
    workflow = generation_plan.generation_configuration(config, root, stage=False)
    assert workflow["request_path"] == launcher["request_path"]
    assert Path(workflow["template"]).is_file()


def test_candidate_intent_uses_wf3_only_seed_projection(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load(
        (root / "test_case/project_config_rapid_generate_scenarios.yml").read_text()
    )
    project = tmp_path / "project"
    store = tmp_path / "store"
    store.mkdir()
    (store / "extract_historical.nc").write_bytes(b"historical")
    (store / "basin_cells.csv").write_bytes(b"cells")
    catalog = tmp_path / "catalog.yml"
    catalog.write_bytes(b"catalog")
    monkeypatch.setattr(
        generation_plan,
        "generation_interpretation",
        lambda *_: UnitInterpretation("fixture/1", "fixture", (("temp", "degC"),)),
    )
    monkeypatch.setattr(generation_plan, "_historical_calendar", lambda _: "standard")
    monkeypatch.setattr(generation_plan, "netcdf_content_sha256", lambda *_: "c" * 64)
    monkeypatch.setattr(
        generation_plan,
        "stage_environment",
        lambda *_args, **_kwargs: {
            "packages": {"python": "fixture", **KEY_PACKAGES},
            "locks": {"Manifest.toml": "0" * 64},
        },
    )
    settings = {
        "project_dir": project,
        "store": SimpleNamespace(store_dir=str(store)),
        "template": root / "config/defaults/weathergenr_config.yml",
        "catalogs": [catalog],
        "source": "era5",
        "config": config,
        "n_realizations": 2,
        "n_design_points": 4,
        "start": 2046,
        "end": 2054,
        "historical_end": 2016,
        "capacity": 15,
        "request": {"water_year_start": "JAN"},
        "code": [{"path": "provider.py", "sha256": "0" * 64}],
        "method": {"producer": "stochastic-collection", "revision": 1},
    }
    intent = generation_plan.build_candidate_intent(settings)
    from blueearth_cst.shared.generation_config import normalize_generation

    nested_settings = {
        **settings,
        "config": normalize_generation(
            {"method": "stochastic", "stochastic": config}, 3
        ),
    }
    nested_intent = generation_plan.build_candidate_intent(nested_settings)
    assert nested_intent["collection_id"] == intent["collection_id"]
    assert nested_intent["identity_digests"] == intent["identity_digests"]
    _profile(intent)
    assert intent["documents"]["generation_config"]["seed"] == {
        "requested": 123,
        "resolved": 123,
    }
    assert len(intent["documents"]["source_inventory"]["sources"]) == 4
    for source in intent["documents"]["source_inventory"]["sources"]:
        assert source["file"]["path"].startswith("scenarios/_engine/generation_inputs/")
        assert (project / source["file"]["path"]).is_file()
    assert not (project / "data/climate/generation_inputs").exists()
    assert any(
        item["metadata"].get("unit_interpretation_evidence") == "fixture"
        for item in intent["documents"]["source_inventory"]["sources"]
    )
    catalog.write_bytes(b"catalog\n# comment-only catalog edit\n")
    comment_only = generation_plan.build_candidate_intent(settings)
    assert comment_only["collection_id"] == intent["collection_id"]
    assert (
        comment_only["documents"]["source_inventory"]
        != intent["documents"]["source_inventory"]
    )
    monkeypatch.setattr(
        generation_plan,
        "generation_interpretation",
        lambda *_: UnitInterpretation(
            "fixture/1", "different evidence", (("temp", "degC"),)
        ),
    )
    changed_evidence = generation_plan.build_candidate_intent(settings)
    assert changed_evidence["collection_id"] == intent["collection_id"]
    assert (
        changed_evidence["documents"]["source_inventory"]
        != comment_only["documents"]["source_inventory"]
    )
    copy_template = tmp_path / "weathergen_config.yml"
    copy_template.write_bytes(
        settings["template"].read_bytes() + b"\n# comment-only template edit\n"
    )
    settings["template"] = copy_template
    template_comment = generation_plan.build_candidate_intent(settings)
    assert template_comment["collection_id"] == intent["collection_id"]
    settings["capacity"] = 16
    changed_capacity = generation_plan.build_candidate_intent(settings)
    assert changed_capacity["collection_id"] != intent["collection_id"]
    assert (
        changed_capacity["documents"]["generation_config"]["seed"]["resolved"]
        == intent["documents"]["generation_config"]["seed"]["resolved"]
    )
    settings["capacity"] = 15
    settings["template"] = root / "config/defaults/weathergenr_config.yml"
    catalog.write_bytes(b"catalog")
    relocated = tmp_path / "relocated_store"
    relocated.mkdir()
    for name in ("extract_historical.nc", "basin_cells.csv"):
        (relocated / name).write_bytes((store / name).read_bytes())
    settings["store"] = SimpleNamespace(store_dir=str(relocated))
    relocated_intent = generation_plan.build_candidate_intent(settings)
    assert relocated_intent["collection_id"] == intent["collection_id"]
    settings["store"] = SimpleNamespace(store_dir=str(store))
    settings["config"]["seed"] = "auto"
    automatic = generation_plan.build_candidate_intent(settings)
    seed_record = automatic["documents"]["generation_config"]["seed_resolution"]
    automatic_seed = seed_record["resolved_seed"]
    assert automatic_seed == int(seed_record["projection_sha256"], 16) % (2**31 - 1)
    settings["config"]["seed"] = automatic_seed
    matching_explicit = generation_plan.build_candidate_intent(settings)
    assert matching_explicit["collection_id"] == automatic["collection_id"]
    assert (
        matching_explicit["identity_projections"] == automatic["identity_projections"]
    )
    settings["request"] = {
        "schema_version": "generation-request/3",
        "settings": {},
        "method_revision": settings["method"],
        "source": {},
        "water_year_start": "JAN",
        "template": str(settings["template"]),
    }
    request_id = generation_plan.content_sha256(settings["request"])
    request_dir = project / "scenarios/_engine/requests" / request_id[:12]
    settings["request_path"] = request_dir / "request.json"
    settings["collection_name"] = "stochastic-test"
    plan = generation_plan.build_create_plan(settings, intent)
    assert plan["outputs"]["record_root"] == "scenarios/stochastic-test/_engine"
    path, digest = generation_plan.publish_plan_pointer(settings, plan)
    assert path.name == f"{digest}.json"
    assert plan["outputs"]["temporary_members"] == [
        {
            "run_id": "run_01",
            "path": "scenarios/stochastic-test/weathergenr/output/run_01.nc",
        },
        {
            "run_id": "run_06",
            "path": "scenarios/stochastic-test/weathergenr/output/run_06.nc",
        },
    ]
    assert generation_plan.publish_plan_pointer(settings, plan) == (path, digest)
    assert path.read_bytes() == generation_plan.canonical_json_bytes(plan)
    assert generation_plan.read_pinned_plan(path, digest, project) == plan
    (request_dir / "request.json").write_text("{}", encoding="utf-8")
    assert generation_plan.read_pinned_plan(path, digest, project) == plan
    pinned_stat = path.stat()
    path.write_bytes(b"{}\n")
    os.utime(path, ns=(pinned_stat.st_atime_ns, pinned_stat.st_mtime_ns))
    assert path.stat().st_mtime_ns == pinned_stat.st_mtime_ns
    with pytest.raises(ValueError, match="bytes differ"):
        generation_plan.read_pinned_plan(path, digest, project)
    data_root = project / plan["outputs"]["data_root"]
    data_root.mkdir(parents=True)
    # An occupied folder is never adopted: the new set takes the next name.
    suffixed = generation_plan.select_generation_plan(settings, intent)
    assert suffixed["outputs"]["data_root"] == "scenarios/stochastic-test-2"
    assert suffixed["collection_id"] == plan["collection_id"]


@pytest.mark.parametrize("legacy_storage", [False, True], ids=["engine-data", "legacy"])
@pytest.mark.parametrize(
    "generator_name",
    ["weathergenr_input.yml", "weather_generation_input.yml"],
    ids=["current-name", "pre-rename"],
)
def test_reuse_preserves_creator_storage_for_every_output(
    tmp_path, legacy_storage, generator_name
):
    from blueearth_cst.experiment.content_identity import read_canonical_json
    from tests._v2_experiment import build_v2_experiment

    case = build_v2_experiment(
        tmp_path, legacy_storage=legacy_storage, generator_name=generator_name
    )
    marker = read_canonical_json(case.collection_marker)
    intent = read_canonical_json(
        case.collection_marker.parent / "collection_intent.json"
    )
    settings = {
        "project_dir": case.project,
        "request": {"schema_version": "generation-request/3", "settings": {}},
        "n_realizations": 1,
        "n_design_points": 1,
        "capacity": 2,
    }
    before = {
        path: path.read_bytes() for path in case.project.rglob("*") if path.is_file()
    }
    plan = generation_plan.select_generation_plan(settings, intent)
    assert plan["decision"] == "reuse_ready"
    assert plan["collection_id"] == intent["collection_id"]
    assert plan["collection_revision"] == marker["collection_revision"]
    outputs = plan["outputs"]
    data = marker["data_root"]
    assert outputs["data_root"] == data
    for name, suffix in (
        ("archive_root", "config"),
        ("generator_input", f"weathergenr/{generator_name}"),
        ("scenario_run_lookup", "scenario_run_lookup.csv"),
        ("perturbation_lookup", "perturbation_lookup.csv"),
        ("diagnostic_root", "weathergenr/plots"),
    ):
        assert outputs[name] == f"{data}/{suffix}"
    for group in ("series", "temporary_members", "date_products"):
        assert outputs[group]
        assert all(item["path"].startswith(f"{data}/") for item in outputs[group])
    assert outputs["series"][0]["path"] == marker["series"][0]["file"]["path"]
    assert before == {
        path: path.read_bytes() for path in case.project.rglob("*") if path.is_file()
    }


def test_partial_legacy_namespace_is_not_adopted(tmp_path):
    from tests.test_scenario_collection_v2 import collection_intent_v2

    intent = collection_intent_v2()
    (tmp_path / "scenarios" / intent["collection_id"][:12]).mkdir(parents=True)
    with pytest.raises(ValueError, match="partial collection namespace"):
        generation_plan.select_generation_plan({"project_dir": tmp_path}, intent)


def test_in_project_store_files_are_referenced_in_place(tmp_path):
    project = tmp_path / "project"
    store = project / "data/climate/historical/key"
    store.mkdir(parents=True)
    historical = store / "extract_historical.nc"
    historical.write_bytes(b"historical")
    outside = tmp_path / "extract_historical.nc"
    outside.write_bytes(b"historical")
    template = tmp_path / "weathergen_config.yml"
    template.write_bytes(b"template")
    resolved = project.resolve()
    assert (
        generation_plan._generation_input(resolved, "historical_climate", historical)
        == historical.resolve()
    )
    assert not (project / "scenarios/_engine/generation_inputs").exists()
    # Outside the project, and for small external inputs, a copy is still pinned.
    for role, path in (
        ("historical_climate", outside),
        ("generator_template", template),
    ):
        pinned = generation_plan._generation_input(resolved, role, path)
        assert pinned.is_relative_to(resolved / "scenarios/_engine/generation_inputs")


def _relabelled_stores(tmp_path):
    """Two stores the real reuse writer stamps for two regions from one store."""
    import geopandas as gpd
    import hydromt  # noqa: F401 -- registers the raster accessor
    import numpy as np
    import pandas as pd
    import xarray as xr
    from shapely.geometry import box

    from blueearth_cst.climate_analysis.extract_historical_climate import (
        write_reused_store,
    )
    from blueearth_cst.shared.provenance import file_sha256

    covering = tmp_path / "covering"
    covering.mkdir()
    values = np.arange(40, dtype="float32").reshape(10, 2, 2)
    ds = xr.Dataset(
        {"precip": (("time", "latitude", "longitude"), values, {"units": "mm/day"})},
        coords={
            "time": pd.date_range("2000-01-01", periods=10),
            "latitude": [0.75, 0.25],
            "longitude": [0.25, 0.75],
        },
    )
    ds.raster.set_crs(4326)
    ds.to_netcdf(covering / "extract_historical.nc")
    stores = []
    for name, bounds in (("a", (0.1, 0.1, 0.9, 0.9)), ("b", (0.2, 0.2, 0.8, 0.8))):
        region = tmp_path / f"region_{name}.geojson"
        gpd.GeoDataFrame(geometry=[box(*bounds)], crs=4326).to_file(
            region, driver="GeoJSON"
        )
        store = tmp_path / name
        store.mkdir()
        write_reused_store(
            covering,
            store / "extract_historical.nc",
            starttime="2000-01-01",
            endtime="2000-01-10",
            clim_source="chirps",
            bbox=bounds,
            region_sha256=file_sha256(region),
            region_source=region,
            enforce_min_years=False,
        )
        (store / "basin_cells.csv").write_text(
            "latitude,longitude\n0.25,0.25\n", encoding="utf-8"
        )
        stores.append(store)
    return stores


def test_relabelled_store_keeps_seed_and_collection_but_mask_changes_them(
    tmp_path, monkeypatch
):
    import numpy as np
    import xarray as xr

    from blueearth_cst.experiment.content_identity import (
        SOURCE_IDENTITY_V3,
        SOURCE_IDENTITY_V4,
    )

    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load(
        (root / "test_case/project_config_rapid_generate_scenarios.yml").read_text()
    )
    config["seed"] = "auto"
    first, second = _relabelled_stores(tmp_path)
    catalog = tmp_path / "catalog.yml"
    catalog.write_bytes(b"catalog")
    monkeypatch.setattr(
        generation_plan,
        "generation_interpretation",
        lambda *_: UnitInterpretation("fixture/1", "fixture", (("precip", "mm/day"),)),
    )
    monkeypatch.setattr(
        generation_plan,
        "stage_environment",
        lambda *_args, **_kwargs: {
            "packages": {"python": "fixture", **KEY_PACKAGES},
            "locks": {"Manifest.toml": "0" * 64},
        },
    )

    def candidate(store, version=SOURCE_IDENTITY_V4):
        settings = {
            "project_dir": tmp_path / "project",
            "store": SimpleNamespace(store_dir=str(store)),
            "template": root / "config/defaults/weathergenr_config.yml",
            "catalogs": [catalog],
            "source": "chirps",
            "config": config,
            "n_realizations": 2,
            "n_design_points": 4,
            "start": 2046,
            "end": 2054,
            "historical_end": 2016,
            "capacity": 15,
            "request": {"water_year_start": "JAN"},
            "code": [{"path": "provider.py", "sha256": "0" * 64}],
            "method": {"producer": "stochastic-collection", "revision": 1},
        }
        intent = generation_plan.build_candidate_intent(settings, version)
        seed = intent["documents"]["generation_config"]["seed"]["resolved"]
        return intent["collection_id"], seed

    def labels(store):
        with xr.open_dataset(store / "extract_historical.nc") as opened:
            return opened.attrs["region_geojson_sha256"], opened.precip.values

    (first_label, first_values), (second_label, second_values) = map(
        labels, (first, second)
    )
    assert first_label != second_label
    np.testing.assert_array_equal(first_values, second_values)
    assert candidate(first) == candidate(second)
    # The /3 scheme hashes the labels, so the same pair keys two collections.
    first_v3, second_v3 = candidate(first, SOURCE_IDENTITY_V3)
    assert first_v3 != second_v3
    assert first_v3[0] != candidate(first)[0]
    (second / "basin_cells.csv").write_text(
        "latitude,longitude\n0.25,0.25\n0.75,0.25\n", encoding="utf-8"
    )
    changed_id, changed_seed = candidate(second)
    assert changed_id != candidate(first)[0]
    assert changed_seed != candidate(first)[1]


def test_a_ready_v3_collection_is_matched_under_its_own_scheme(tmp_path, monkeypatch):
    from blueearth_cst.experiment.content_identity import (
        SOURCE_IDENTITY_V3,
        SOURCE_IDENTITY_V4,
        canonical_json_bytes,
    )

    def intent(collection_id, version):
        return {
            "collection_id": collection_id,
            "identity_projections": {"source_inventory": {"schema_version": version}},
        }

    marker = tmp_path / "scenarios/stochastic/_engine/collection.json"
    marker.parent.mkdir(parents=True)
    marker.write_bytes(canonical_json_bytes({"collection_id": "a" * 64}))
    built, reused = [], []
    monkeypatch.setattr(
        generation_plan,
        "build_candidate_intent",
        lambda settings, version=SOURCE_IDENTITY_V4: (
            built.append(version) or intent("a" * 64, version)
        ),
    )
    monkeypatch.setattr(
        generation_plan,
        "build_reuse_plan",
        lambda settings, candidate, path: reused.append((candidate, path)) or "reuse",
    )
    settings = {"project_dir": tmp_path}
    current = intent("b" * 64, SOURCE_IDENTITY_V4)

    # A project without a /3 collection never builds the /3 candidate.
    (marker.parent / "collection_intent.json").write_bytes(
        canonical_json_bytes(intent("a" * 64, SOURCE_IDENTITY_V4))
    )
    monkeypatch.setattr(
        generation_plan, "allocate_collection_name", lambda *_: "stochastic-2"
    )
    monkeypatch.setattr(
        generation_plan, "build_create_plan", lambda *args, **kwargs: "create"
    )
    monkeypatch.setattr(generation_plan, "_configured_name", lambda _: "stochastic")
    assert generation_plan.select_generation_plan(settings, current) == "create"
    assert built == []

    (marker.parent / "collection_intent.json").write_bytes(
        canonical_json_bytes(intent("a" * 64, SOURCE_IDENTITY_V3))
    )
    assert generation_plan.select_generation_plan(settings, current) == "reuse"
    assert built == [SOURCE_IDENTITY_V3]
    candidate, path = reused[0]
    assert candidate["collection_id"] == "a" * 64
    assert path.resolve() == marker.resolve()
