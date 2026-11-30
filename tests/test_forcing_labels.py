"""Figure titles name the datasets a recipe forces with, not its folder name."""

import pytest

from blueearth_cst.shared.forcing_labels import forcing_label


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
