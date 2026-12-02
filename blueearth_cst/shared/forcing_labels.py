"""Display names of forcing datasets for figure titles, legends and captions."""

from __future__ import annotations

from collections.abc import Mapping

from blueearth_cst.shared.forcing_recipe import (
    ForcingRecipe,
    normalize_forcing_recipe,
    read_forcing_recipe,
)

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


def carried_label(carrier: str, grid: str) -> str:
    """A field from ``carrier`` on ``grid``'s cells: ``ERA5 (on E-OBS grid)``.

    A dataset on its own grid keeps its plain display name.
    """
    if carrier == grid:
        return dataset_name(grid)
    return f"{dataset_name(carrier)} (on {dataset_name(grid)} grid)"


def variable_label(
    source: str,
    variable: str,
    recipe: ForcingRecipe | Mapping[str, object] | None = None,
) -> str:
    """Display name of the dataset behind one variable of ``source``'s store.

    Precipitation comes from ``source`` itself. Temperature and PET come from
    the recorded recipe's ``temp_pet_source`` (direct PET from ``pet_source``),
    regridded to ``source``'s grid when that differs. Without a recorded
    recipe the store's own name is kept, never a guessed carrier.

    Args:
        source: The store's (precipitation) dataset key, e.g. ``eobs``.
        variable: ``precip``, ``temp`` or ``pet``.
        recipe: The store's recorded forcing recipe, a ``ForcingRecipe`` or
            its archived mapping, or None when none was recorded.

    Returns:
        The display label, e.g. ``ERA5 (on E-OBS grid)``.
    """
    if variable == "precip" or recipe is None:
        return dataset_name(source)
    if isinstance(recipe, Mapping):
        recipe = read_forcing_recipe(recipe)
    carrier = recipe.temp_pet_source
    if variable == "pet" and recipe.pet_mode == "direct":
        carrier = recipe.pet_source
    return carried_label(carrier, source)


def recipe_label(recipe: ForcingRecipe | Mapping[str, object]) -> str:
    """:func:`forcing_label` of a RECORDED recipe (a run's archived provenance).

    For legends that name a forcing set by its datasets rather than by its id:
    ``eobs_rain`` reads ``E-OBS with ERA5 temperature and PET``.
    """
    if isinstance(recipe, Mapping):
        recipe = read_forcing_recipe(recipe)
    rain = DATASET_NAMES.get(recipe.precip_source, recipe.precip_source)
    companion = DATASET_NAMES.get(recipe.temp_pet_source, recipe.temp_pet_source)
    if companion == rain:
        return rain
    weather = "temperature and PET" if recipe.pet_mode == "computed" else "temperature"
    return f"{rain} with {companion} {weather}"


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
