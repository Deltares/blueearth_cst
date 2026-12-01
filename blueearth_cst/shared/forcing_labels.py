"""Display names of forcing datasets for figure titles, legends and captions."""

from __future__ import annotations

from collections.abc import Mapping

from blueearth_cst.shared.forcing_recipe import normalize_forcing_recipe

#: Display names of catalog datasets. ``forcing_recipe.climate_forcing_summary``
#: keeps its own copy for console rows (it sits in method-pinned closures).
DATASET_NAMES = {
    "era5": "ERA5",
    "chirps": "CHIRPS",
    "chirps_global": "CHIRPS Global",
    "eobs": "E-OBS",
}


def dataset_name(source: str) -> str:
    """Display name of one dataset (``eobs`` -> ``E-OBS``); others upper-cased."""
    return DATASET_NAMES.get(source, source.upper())


def forcing_label(
    precip_source: str, forcing: Mapping[str, object] | None = None
) -> str:
    """The datasets a recipe forces with, as in "Wflow forced by <label>".

    Names the temperature companion only when it differs from the rainfall
    dataset: ``ERA5``, ``CHIRPS with ERA5 temperature and PET``.
    """
    recipe = normalize_forcing_recipe(precip_source, forcing)
    rain = DATASET_NAMES.get(recipe.precip_source, recipe.precip_source)
    companion = DATASET_NAMES.get(recipe.temp_pet_source, recipe.temp_pet_source)
    if companion == rain:
        return rain
    weather = "temperature and PET" if recipe.pet_mode == "computed" else "temperature"
    return f"{rain} with {companion} {weather}"
