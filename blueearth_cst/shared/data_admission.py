"""Admission contracts for gridded data a workflow stores or reuses.

One function per data class returns the named failures of a dataset, or an
empty list when it is admitted. Writers call it on what they produced; reuse
calls it on a candidate before handing it to a consumer, so both apply one
contract. A pass establishes data validity only: a contract cannot show that
two extraction methods are equivalent, which is what the producer's method
revision is for.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from blueearth_cst.shared.forcing_data import (
    recipe_unit_profiles,
    source_unit_profile,
    validate_canonical_units,
    validate_daily_fields,
)
from blueearth_cst.shared.forcing_sources import EOBS_VERSION

if TYPE_CHECKING:
    import xarray as xr
    from geopandas import GeoDataFrame

    from blueearth_cst.shared.forcing_recipe import ForcingRecipe

#: Physical bounds of the canonical historical variables (mm/day, degC, hPa,
#: W/m2), outward of the observed records. They catch unconverted or
#: mislabelled units (kelvin, pascal, J/m2), not unusual climate.
HISTORICAL_BOUNDS = {
    "precip": (0.0, 2000.0),
    "pet": (0.0, 100.0),
    "temp": (-95.0, 65.0),
    "temp_min": (-95.0, 65.0),
    "temp_max": (-95.0, 65.0),
    "press_msl": (800.0, 1150.0),
    "kin": (0.0, 1500.0),
    "kout": (0.0, 1500.0),
}

#: Unit profiles whose labels are checked on the stored variables. Reviewed
#: arithmetic profiles convert values without relabelling them.
_LABELLED_PROFILES = {"canonical-daily/1", f"reviewed-eobs-v{EOBS_VERSION}/1"}


def historical_variables(recipe: ForcingRecipe, forcing_required: bool) -> tuple:
    """Variables a historical store for ``recipe`` must hold."""
    if forcing_required or recipe.uses_eobs:
        return recipe.required_variables
    return ("precip",)


def _grid_failures(dataset: xr.Dataset) -> list[str]:
    for name in ("latitude", "longitude"):
        if name not in dataset.coords:
            return [f"grid: missing {name} axis"]
        values = np.asarray(dataset[name].values)
        steps = np.diff(values)
        if values.ndim != 1 or not (np.all(steps > 0) or np.all(steps < 0)):
            return [f"grid: {name} is not a 1-D monotonic axis"]
    crs = dataset.raster.crs
    if crs is None or not crs.is_geographic:
        return [f"grid: expected a geographic CRS, found {crs}"]
    return []


def _unit_failures(dataset, recipe, forcing_required, entries) -> list[str]:
    try:
        if forcing_required or recipe.uses_eobs:
            profiles = recipe_unit_profiles(entries, recipe)
        else:
            source = recipe.precip_source
            profiles = {
                "precipitation": {
                    "source": source,
                    "variables": ["precip"],
                    "profile": source_unit_profile(
                        entries[source], ("precip",), source=source
                    ),
                }
            }
    except (KeyError, ValueError) as error:
        return [f"units: {error}"]
    failures = []
    for evidence in profiles.values():
        if evidence["profile"] not in _LABELLED_PROFILES:
            continue
        try:
            validate_canonical_units(
                dataset, evidence["variables"], source=evidence["source"]
            )
        except ValueError as error:
            failures.append(f"units: {error}")
    return failures


def _coverage_failures(dataset, cells, window) -> list[str]:
    failures = []
    if cells is not None:
        for name, wanted in zip(("latitude", "longitude"), cells, strict=True):
            held = np.asarray(dataset[name].values)
            missing = ~np.isin(np.asarray(wanted, dtype=held.dtype), held)
            if missing.any():
                failures.append(f"coverage: {int(missing.sum())} {name} cells missing")
    if window is not None:
        start, end = (pd.Timestamp(bound).normalize() for bound in window)
        times = pd.DatetimeIndex(dataset["time"].values)
        if times.empty or times[0] > start or times[-1] < end:
            held = f"{times[0].date()}..{times[-1].date()}" if len(times) else "none"
            failures.append(
                f"coverage: holds {held}, needs {start.date()}..{end.date()}"
            )
    return failures


def _plausibility_failures(dataset, variables, domain) -> list[str]:
    mask = (
        None
        if domain is None
        else dataset.raster.geometry_mask(domain, all_touched=True)
    )
    failures = []
    for name in variables:
        low, high = HISTORICAL_BOUNDS[name]
        values = dataset[name] if mask is None else dataset[name].where(mask)
        observed = (float(values.min().compute()), float(values.max().compute()))
        if observed[0] < low or observed[1] > high:
            failures.append(
                f"plausibility: {name} spans {observed[0]:g}..{observed[1]:g}, "
                f"outside {low:g}..{high:g}"
            )
    return failures


def admit_historical(
    dataset: xr.Dataset,
    *,
    recipe: ForcingRecipe,
    forcing_required: bool = True,
    entries: Mapping[str, Mapping[str, Any]] | None = None,
    domain: GeoDataFrame | None = None,
    cells: tuple[Sequence[float], Sequence[float]] | None = None,
    window: tuple[str, str] | None = None,
) -> list[str]:
    """Named failures of a historical climate store; empty when admitted.

    Checks, each reported under its name: ``variables`` (the recipe's
    required set), ``grid`` (geographic, 1-D monotonic axes), ``time`` (unique,
    contiguous daily midnight labels on a supported calendar), ``units`` (each
    role's unit profile from the current catalog ``entries``, with labels
    checked where the profile is identity arithmetic), ``coverage`` (the
    output ``cells`` as ``(latitudes, longitudes)`` and the ``window`` of first
    and last required labels), ``completeness`` (finite values, and
    nonnegative PET, over every cell the current ``domain`` touches) and
    ``plausibility`` (:data:`HISTORICAL_BOUNDS` over the same cells).

    A precipitation-only comparison store (``forcing_required`` false) skips
    completeness: it feeds figures whose own coverage limits apply. Omitted
    ``entries``, ``cells`` or ``window`` skip that check.
    """
    variables = historical_variables(recipe, forcing_required)
    missing = sorted(set(variables) - set(dataset.data_vars))
    if missing:
        return [f"variables: missing {missing}"]
    failures = _grid_failures(dataset)
    try:
        validate_daily_fields(dataset, (), source="store")
    except ValueError as error:
        failures.append(f"time: {error}")
    if entries is not None:
        failures += _unit_failures(dataset, recipe, forcing_required, entries)
    failures += _coverage_failures(dataset, cells, window)
    if failures:
        return failures
    if forcing_required or recipe.uses_eobs:
        try:
            validate_daily_fields(dataset, variables, source="store", domain=domain)
        except ValueError as error:
            failures.append(f"completeness: {error}")
    return failures + _plausibility_failures(dataset, variables, domain)


def catalog_entries(catalogs, names) -> dict[str, dict[str, Any]]:
    """Resolved entries HydroMT selects for ``names``, for unit profiles."""
    import hydromt

    from blueearth_cst.shared.forcing_data import selected_source_entry

    catalog = hydromt.DataCatalog(data_libs=catalogs)
    return {
        name: selected_source_entry(catalog, name)
        for name in dict.fromkeys(names)
        if name is not None
    }
