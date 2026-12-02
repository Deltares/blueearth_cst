"""Figure titles name the datasets a recipe forces with, not its folder name."""

import pytest

from blueearth_cst.shared.forcing_labels import (
    dataset_name,
    forcing_label,
    variable_label,
)
from blueearth_cst.shared.forcing_recipe import normalize_forcing_recipe


@pytest.mark.parametrize(
    ("source", "forcing", "label"),
    [
        ("era5", None, "ERA5"),
        ("chirps", None, "CHIRPS with ERA5 temperature and PET"),
        (
            "eobs",
            {"temp_pet_source": "eobs", "orography_source": "eobs_orography"},
            "E-OBS",
        ),
        (
            "eobs",
            {"temp_pet_source": "era5", "orography_source": "era5_orography"},
            "E-OBS with ERA5 temperature and PET",
        ),
    ],
)
def test_forcing_label_names_rain_and_differing_companion(source, forcing, label):
    assert forcing_label(source, forcing) == label


def test_dataset_name_spells_e_obs_and_upper_cases_unknown_sources():
    assert dataset_name("eobs") == "E-OBS"
    assert dataset_name("mswep") == "MSWEP"


ERA5_ON_EOBS = normalize_forcing_recipe(
    "eobs", {"temp_pet_source": "era5", "orography_source": "era5_orography"}
).to_dict()


@pytest.mark.parametrize(
    ("variable", "recipe", "label"),
    [
        ("precip", ERA5_ON_EOBS, "E-OBS"),
        ("temp", ERA5_ON_EOBS, "ERA5 (on E-OBS grid)"),
        ("pet", ERA5_ON_EOBS, "ERA5 (on E-OBS grid)"),
        # Without a recorded recipe the store keeps its own name, never a guess.
        ("temp", None, "E-OBS"),
    ],
)
def test_variable_label_names_the_recorded_temperature_carrier(variable, recipe, label):
    assert variable_label("eobs", variable, recipe) == label


def test_recipe_label_reads_a_recorded_recipe():
    """A run's archived recipe names its datasets, e.g. for comparison legends."""
    from blueearth_cst.shared.forcing_labels import recipe_label

    recipe = normalize_forcing_recipe(
        "eobs", {"temp_pet_source": "era5", "orography_source": "era5_orography"}
    )
    assert recipe_label(recipe) == "E-OBS with ERA5 temperature and PET"
    assert recipe_label(normalize_forcing_recipe("era5", None)) == "ERA5"
