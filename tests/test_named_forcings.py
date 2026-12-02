"""Named historical forcing recipes resolve to the legacy single-recipe form."""

from __future__ import annotations

import pytest

from blueearth_cst.shared import config_composition as cc
from blueearth_cst.shared.named_forcings import (
    HistoricalLayout,
    historical_forcing_ids,
)
from tests.test_config_composition import write_split

ERA5 = {"precip_source": "era5"}
CHIRPS = {
    "precip_source": "chirps",
    "temp_source": "era5",
    "orography_source": "era5_orography",
}


def _named(tmp_path, *, climate=None, build=None, simulate=None):
    return write_split(
        tmp_path,
        sections={
            "basin": {"region": "x"},
            "climate": climate
            or {
                "forcings": {"era5": {"precip_source": "era5"}, "chirps": CHIRPS},
                "default_forcing": "chirps",
            },
        },
        bodies={
            "build_model": build or {},
            "generate_scenarios": {},
            "simulate_system": simulate or {},
        },
    )


@pytest.mark.parametrize("entry", ["build_model", "generate_scenarios"])
def test_default_recipe_becomes_the_legacy_internal_form(tmp_path, entry):
    composed = cc.load_composed_config(_named(tmp_path), entry=entry)
    climate = composed["climate"]
    assert climate["selected"] == "chirps"
    assert climate["forcing_id"] == "chirps"
    assert climate["default_forcing"] == "chirps"
    assert set(climate["forcings"]) == {"era5", "chirps"}
    assert climate["forcings"]["era5"] == {"selected": "era5"}
    assert climate["sources"] == ["era5", "chirps"]
    # The resolved default equals what a one-set project produces.
    one = write_split(
        tmp_path / "one",
        sections={
            "basin": {"region": "x"},
            "climate": {"forcings": {"chirps": CHIRPS}, "default_forcing": "chirps"},
        },
        bodies={"build_model": {}, "generate_scenarios": {}},
    )
    single = cc.load_composed_config(one, entry=entry)["climate"]
    assert {k: climate.get(k) for k in ("selected", "forcing")} == {
        k: single.get(k) for k in ("selected", "forcing")
    }
    assert "forcing_id" not in single


def test_simulation_selects_a_named_recipe(tmp_path):
    path = _named(tmp_path, simulate={"historical_forcing": "era5"})
    climate = cc.load_composed_config(path, entry="simulate_system")["climate"]
    assert (climate["selected"], climate["forcing_id"]) == ("era5", "era5")
    path = _named(tmp_path / "d", simulate={"historical_forcing": "default"})
    assert (
        cc.load_composed_config(path, entry="simulate_system")["climate"]["forcing_id"]
        == "chirps"
    )


@pytest.mark.parametrize(
    "climate,match",
    [
        (
            {"forcings": {"era5": ERA5, "chirps": CHIRPS}},
            "default_forcing is required",
        ),
        ({"forcings": {"era5": ERA5}, "default_forcing": "x"}, "not one of"),
        ({"forcings": {"default": ERA5}, "default_forcing": "default"}, "reserved"),
        ({"forcings": {"Era5": ERA5}, "default_forcing": "Era5"}, "must match"),
        ({"forcings": {"era5": {}}, "default_forcing": "era5"}, "precip_source"),
        (
            {
                "forcings": {"era5": ERA5},
                "default_forcing": "era5",
                "forcing": {"precip_source": "era5"},
            },
            "retired",
        ),
        ({"sources": ["era5"], "forcings": {"era5": ERA5}}, "retired"),
        (
            {
                "forcings": {
                    "a": {"precip_source": "era5"},
                    "b": {"precip_source": "era5"},
                },
                "default_forcing": "a",
            },
            "repeats the recipe",
        ),
    ],
)
def test_ambiguous_or_malformed_named_forcings_fail(tmp_path, climate, match):
    path = _named(tmp_path, climate=climate)
    with pytest.raises(ValueError, match=match):
        cc.load_composed_config(path, entry="build_model")


@pytest.mark.parametrize(
    "requested,selected,forcing_id",
    [
        (None, "chirps", "chirps"),
        ("default", "chirps", "chirps"),
        ("era5", "era5", "era5"),
    ],
)
def test_wf4_loader_resolves_the_same_recipe_as_composition(
    tmp_path, requested, selected, forcing_id
):
    from blueearth_cst.experiment.simulation_runner import simulation_settings

    simulate = {"operation": "simulate-and-indicators"}
    if requested is not None:
        simulate["historical_forcing"] = requested
    path = _named(tmp_path, simulate=simulate)
    project, _ = simulation_settings(path)
    climate = project["climate"]
    assert (climate["selected"], climate["forcing_id"]) == (selected, forcing_id)
    assert climate["default_forcing"] == "chirps"
    composed = cc.load_composed_config(path, entry="simulate_system")["climate"]
    assert {k: climate.get(k) for k in ("selected", "forcing", "forcing_id")} == {
        k: composed.get(k) for k in ("selected", "forcing", "forcing_id")
    }
    # Indicators-only skips forcing validation but still binds the recipe ID.
    path = _named(
        tmp_path / "ind",
        simulate={**simulate, "operation": "indicators-only"},
    )
    assert simulation_settings(path)[0]["climate"]["forcing_id"] == forcing_id


def test_wf4_collection_lookup_composes_wf3_from_the_file(tmp_path, monkeypatch):
    """WF4's resolved recipe must not be fed back into WF3's composition."""
    from blueearth_cst.experiment import simulation_runner

    path = _named(
        tmp_path,
        simulate={
            "operation": "simulate-and-indicators",
            "historical_forcing": "era5",
        },
    )
    composed = cc.load_composed_config(path, entry="generate_scenarios")
    seen = {}
    original = cc.compose_config

    class Stop(Exception):
        pass

    def compose(t1, t1_path, **kwargs):
        seen["generation"] = original(t1, t1_path, **kwargs)[0]
        raise Stop

    monkeypatch.setattr(cc, "compose_config", compose)
    with pytest.raises(Stop):
        simulation_runner.resolve_selected_collection(path, tmp_path)
    assert seen["generation"]["climate"] == composed["climate"]
    assert seen["generation"]["climate"]["forcing_id"] == "chirps"


def test_wf4_loader_keeps_one_set_in_the_single_recipe_layout(tmp_path):
    from blueearth_cst.experiment.simulation_runner import simulation_settings

    path = write_split(
        tmp_path,
        sections={
            "basin": {"region": "x"},
            "climate": {"forcings": {"era5": ERA5}},
        },
        bodies={"simulate_system": {"operation": "simulate-and-indicators"}},
    )
    climate = simulation_settings(path)[0]["climate"]
    assert climate["selected"] == "era5"
    assert not {"forcing_id", "forcings", "default_forcing"} & set(climate)


def test_unknown_simulation_selection_fails(tmp_path):
    path = _named(tmp_path, simulate={"historical_forcing": "eobs"})
    with pytest.raises(ValueError, match="unknown forcing 'eobs'"):
        cc.load_composed_config(path, entry="simulate_system")


def test_one_set_projects_only_offer_default(tmp_path):
    path = write_split(
        tmp_path,
        sections={
            "basin": {"region": "x"},
            "climate": {"forcings": {"era5": ERA5}},
        },
        bodies={"simulate_system": {"historical_forcing": "era5"}},
    )
    with pytest.raises(ValueError, match="needs several climate.forcings"):
        cc.load_composed_config(path, entry="simulate_system")
    path = write_split(
        tmp_path / "ok",
        sections={
            "basin": {"region": "x"},
            "climate": {"forcings": {"era5": ERA5}},
        },
        bodies={"build_model": {}},
    )
    composed = cc.load_composed_config(path, entry="build_model")
    assert not {"forcing_id", "forcings"} & set(composed["climate"])


def test_build_model_requests_and_retained_names(tmp_path):
    climate = {
        "forcings": {"era5": {"precip_source": "era5"}, "chirps": CHIRPS},
        "default_forcing": "era5",
    }
    assert historical_forcing_ids(climate, {}) == ("era5",)
    assert historical_forcing_ids(
        climate, {"historical_forcings": ["chirps", "era5"]}
    ) == (
        "chirps",
        "era5",
    )
    with pytest.raises(ValueError, match="unknown forcing"):
        historical_forcing_ids(climate, {"historical_forcings": ["eobs"]})
    with pytest.raises(ValueError, match="needs several climate.forcings"):
        historical_forcing_ids({"sources": ["era5"]}, {"historical_forcings": ["era5"]})
    # Two or more recipes no longer need a retained-run name (D18).
    path = _named(tmp_path, build={"historical_forcings": ["era5", "chirps"]})
    cc.load_composed_config(path, entry="build_model")


def test_layouts_key_every_recipe_and_keep_tomls_at_the_model_root():
    # Layout 4 (R16): one historical/<recipe>/ folder per recipe, `default`
    # for a single recipe; the TOML stays at the model root (open point 2).
    legacy = HistoricalLayout(None)
    assert (legacy.forcing, legacy.toml, legacy.run_dir) == (
        "historical/default/forcing/inmaps_historical.nc",
        "wflow_sbm.toml",
        "historical/default/run",
    )
    named = HistoricalLayout("chirps")
    assert (named.forcing, named.toml, named.end_state) == (
        "historical/chirps/forcing/inmaps_historical.nc",
        "wflow_sbm_chirps.toml",
        "historical/chirps/run/outstate/outstates.nc",
    )
    for layout in (legacy, named):
        assert HistoricalLayout.from_toml(layout.toml) == layout
    with pytest.raises(ValueError, match="unrecognized"):
        HistoricalLayout.from_toml("wflow_sbm_Bad.toml")


def test_runner_summary_names_the_active_recipe(tmp_path):
    import scripts.run_workflows as rw

    rows = rw._consumer_forcing_rows(str(_named(tmp_path)), "build_model")
    assert rows[0] == "Historical forcing: chirps (default)"
    assert any("CHIRPS" in row for row in rows)


def test_runner_summary_lists_every_built_set(tmp_path):
    """WF1 builds every listed set, so the section names each one."""
    import scripts.run_workflows as rw

    path = _named(tmp_path, build={"historical_forcings": ["era5", "chirps"]})
    rows = rw._consumer_forcing_rows(str(path), "build_model")
    assert rows[0] == "Historical forcing: chirps (default), era5"
    assert rows[1] == (
        "chirps: rainfall CHIRPS; temperature and PET ERA5; elevation ERA5 orography"
    )
    assert rows[2].startswith("era5: rainfall ERA5; ")
    # Method rows the two sets share print once, without a set prefix.
    assert sum(row.startswith("PET method: ") for row in rows) == 1


def test_several_sets_without_a_default_still_compare(tmp_path):
    climate = {"forcings": {"era5": ERA5, "chirps": CHIRPS}}
    for entry in ("analyze_climate", "analyze_projections"):
        composed = cc.load_composed_config(
            _named(tmp_path, climate=climate), entry=entry
        )
        assert composed["climate"]["sources"] == ["era5", "chirps"]
        assert "forcing_id" not in composed["climate"]
    for entry in ("build_model", "generate_scenarios", "simulate_system"):
        with pytest.raises(ValueError, match="default_forcing is required"):
            cc.load_composed_config(_named(tmp_path, climate=climate), entry=entry)
