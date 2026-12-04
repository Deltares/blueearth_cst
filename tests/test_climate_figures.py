"""The declared climate figure names (blueearth_cst/climate_analysis/climate_figures).

Pure-Python registries the Snakefiles read at parse time; drawing lives in
``model/forcing_figures.py`` and ``climate_analysis/diagnostic_render.py``.
"""

import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from blueearth_cst.climate_analysis import climate_figures as cf

# --- the declared name set -------------------------------------------------


def test_figure_names_is_the_full_cross_product():
    names = cf.figure_names("source")
    assert len(names) == len(cf.CLIMATE_VARS) * len(cf.FIGURE_KINDS)
    assert len(set(names)) == len(names)
    assert all(name.startswith("source_") and name.endswith(".png") for name in names)


def test_every_dataset_gets_its_own_prefix():
    """The prefix is what makes a figure self-identifying once copied out of
    its directory, and what makes the two directories comparable."""
    source, forcing = cf.figure_names("source"), cf.figure_names("forcing")
    assert not set(source) & set(forcing)
    assert [n.replace("source_", "", 1) for n in source] == [
        n.replace("forcing_", "", 1) for n in forcing
    ]


def test_unknown_dataset_is_rejected():
    with pytest.raises(ValueError, match="unknown dataset"):
        cf.figure_names("wflow")


# --- the per-source subset -------------------------------------------------


@pytest.mark.parametrize("source", ["chirps", "chirps_global"])
def test_a_precip_only_source_draws_precipitation_only(source):
    """Candidate stores omit ERA5 fields; forcing stores must not plot them."""
    assert cf.source_climate_vars(source) == ("precip",)

    names = cf.figure_names("source", variables=cf.source_climate_vars(source))
    assert len(names) == len(cf.FIGURE_KINDS)
    assert all("precip" in name for name in names)
    assert not any("temp" in name or "pet" in name for name in names)


def test_a_full_source_still_draws_the_whole_set():
    assert cf.source_climate_vars("era5") == tuple(cf.CLIMATE_VARS)
    assert cf.figure_names("source", variables=cf.source_climate_vars("era5")) == (
        cf.figure_names("source")
    )


def test_variable_order_follows_the_canonical_set_not_the_caller():
    """Two callers naming the same variables must declare the same filenames."""
    assert cf.figure_names("source", variables=["pet", "precip"]) == cf.figure_names(
        "source", variables=["precip", "pet"]
    )


def test_an_unknown_variable_is_rejected():
    with pytest.raises(ValueError, match="unknown climate variables"):
        cf.figure_names("source", variables=["precip", "humidity"])


def test_an_empty_variable_set_is_rejected():
    with pytest.raises(ValueError, match="at least one"):
        cf.figure_names("source", variables=[])


@pytest.mark.parametrize("source", ["era5", "eobs", None])
def test_model_forcing_credits_its_recipe_and_omits_empty_figures(
    tmp_path, monkeypatch, source
):
    from blueearth_cst.model import forcing_figures as forcing
    from blueearth_cst.shared.forcing_recipe import normalize_forcing_recipe
    from blueearth_cst.shared.map_reference import scale_record

    # These are interval-end stamps for the full calendar year 2001.
    times = pd.date_range("2001-01-02", "2002-01-01")
    coords = {"time": times, "latitude": [51, 50], "longitude": [7, 8]}
    dims = tuple(coords)
    ds = xr.Dataset(
        {
            name: (dims, np.full((len(times), 2, 2), 1.0 if source else np.nan))
            for name in ("precip", "temp", "pet")
        },
        coords=coords,
    )
    inside = xr.ones_like(ds.precip.isel(time=0, drop=True), dtype=bool)
    reference = {
        "reference_id": "era5-reference",
        "identity": {"selected": "era5", "completeness": {}},
        "frame": {
            "extent": [6, 9, 49, 52],
            "longitude_ticks": [7, 8],
            "latitude_ticks": [50, 51],
            "aspect": 1,
        },
        "variables": {
            "precip": scale_record("precip", 300, 400),
            "temp": scale_record("temp", 0, 2),
            "pet": scale_record("pet", None, None),
        },
    }
    recipe = (
        normalize_forcing_recipe(source, {"temp_pet_source": "era5"})
        if source
        else None
    )
    root = tmp_path / "plots"
    root.mkdir()
    (root / "forcing_precip_map.png").write_bytes(b"stale figure")
    export = forcing.export_figure

    def small_export(fig, path, **options):
        if path.name == "forcing_pet_map.png":
            assert len(fig.axes) == 1  # Finite cells, but no reference colourbar.
        export(fig, path, **(options | {"dpi": 96}))

    monkeypatch.setattr(forcing, "export_figure", small_export)
    written = forcing.render_forcing_figures(
        ds,
        inside,
        root,
        {},
        1,
        reference=reference,
        validate_current=lambda: None,
        recipe=recipe,
        annotation="caption",
    )
    inventory = json.loads(
        (tmp_path / "_engine/plots/figure_captions.json").read_text(encoding="utf-8")
    )
    if source is None:
        assert not written and not list(root.glob("*.png"))
        assert len(inventory["figures"]) == 9
        assert all(
            record["availability"].startswith("unavailable:")
            for record in inventory["figures"].values()
        )
        assert all(not path.endswith(".png") for path in inventory["produced_paths"])
        return

    assert {path.name for path in written} == set(cf.figure_names("forcing"))
    for path in written:
        record = inventory["figures"][path.name]
        credit = "E-OBS" if source == "eobs" and "precip" in path.name else "ERA5"
        assert f"Wflow forcing from {credit}" in record["title"]
        assert credit in record["caption"]
        assert record["eligible_basin_years"] == [2001]
    assert inventory["figures"]["forcing_pet_map.png"]["availability"].startswith(
        "unscaled:"
    )
