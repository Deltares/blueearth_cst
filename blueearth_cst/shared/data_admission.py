"""Admission contracts for gridded data a workflow stores or reuses.

One function per data class returns the named failures of a dataset, or an
empty list when it is admitted. Writers call it on what they produced; reuse
calls it on a candidate before handing it to a consumer, so both apply one
contract. A pass establishes data validity only: a contract cannot show that
two extraction methods are equivalent, which is what the producer's method
revision is for.

The change-factor contract of delta generation is
``experiment.delta_factors.admit_change_factors``, kept beside the delta
method so that method's pinned code does not reach these modules.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from blueearth_cst.shared.forcing_data import (
    _UNIT_LABELS,
    CANONICAL_UNITS,
    recipe_unit_profiles,
    source_unit_profile,
    validate_canonical_units,
    validate_daily_fields,
)
from blueearth_cst.shared.forcing_sources import EOBS_VERSION
from blueearth_cst.shared.interval_end import described_days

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


#: Share of a year's finite basin cell-days on which ``temp_min`` may exceed
#: ``temp_max`` before the year is refused. Genuine daily extremes never
#: invert, and extraction lapse-corrects and reprojects both alike, so a clean
#: store holds none; 1 % tolerates float32 noise at near-equal cells. A source
#: with the two variables swapped scores near 100 %.
TEMPERATURE_ORDER_TOLERANCE = 0.01


def _source_files(entry: Mapping[str, Any] | None, years: Sequence[int]) -> str:
    """The resolved file(s) behind ``years`` of a catalog ``entry``, if known."""
    uri = (entry or {}).get("uri")
    if not uri:
        return ""
    if "{year}" in uri:
        return ", ".join(uri.replace("{year}", str(year)) for year in years)
    return str(uri)


def _temperature_order_failures(dataset, domain, source, entry) -> list[str]:
    """Years in which ``temp_min`` exceeds ``temp_max`` beyond the tolerance.

    Years are those of the days the ``interval_end`` stamps describe, so the
    stamp that ends a window's last day never forms a one-day year of its own.
    """
    if not {"temp_min", "temp_max"} <= set(dataset.data_vars):
        return []
    tmin, tmax = dataset["temp_min"], dataset["temp_max"]
    valid = tmin.notnull() & tmax.notnull()
    if domain is not None:
        valid = valid & dataset.raster.geometry_mask(domain, all_touched=True)
    spatial = [dim for dim in tmin.dims if dim != "time"]
    daily = pd.DataFrame(
        {
            "inverted": ((tmin > tmax) & valid).sum(spatial).compute().values,
            "valid": valid.sum(spatial).compute().values,
        },
        index=described_days(dataset["time"].values),
    )
    yearly = daily.groupby(daily.index.year).sum()
    yearly = yearly[yearly["valid"] > 0]
    share = yearly["inverted"] / yearly["valid"]
    refused = share[share > TEMPERATURE_ORDER_TOLERANCE]
    if refused.empty:
        return []
    years = [int(year) for year in refused.index]
    shares = ", ".join(f"{year} {refused[year]:.0%}" for year in years)
    files = _source_files(entry, years)
    return [
        f"consistency: {source} temp_min exceeds temp_max on more than "
        f"{TEMPERATURE_ORDER_TOLERANCE:.0%} of basin cell-days ({shares}); "
        "the source likely swaps them" + (f" in {files}" if files else "")
    ]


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
    nonnegative PET, over every cell the current ``domain`` touches),
    ``plausibility`` (:data:`HISTORICAL_BOUNDS` over the same cells) and
    ``consistency`` (no year with ``temp_min`` above ``temp_max`` on more than
    :data:`TEMPERATURE_ORDER_TOLERANCE` of those cell-days, naming the
    temperature source and, from its ``entries`` uri, the file).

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
    source = recipe.temp_pet_source
    return (
        failures
        + _plausibility_failures(dataset, variables, domain)
        + _temperature_order_failures(
            dataset, domain, source, (entries or {}).get(source)
        )
    )


#: Labels the reviewed ERA5 adapter leaves on values it converted to canonical
#: units: toolbox ERA5 stores keep the source labels. Accepted on a prepared
#: store beside the canonical labels; plausibility then decides the scale.
_CONVERTED_SOURCE_LABELS = {
    "temp": {"K"},
    "temp_min": {"K"},
    "temp_max": {"K"},
    "press_msl": {"Pa"},
    "kin": {"J m**-2"},
    "kout": {"J m**-2"},
}


def _label_failures(dataset, variables) -> list[str]:
    failures = []
    for name in variables:
        attrs = dataset[name].attrs
        labels = [attrs[key] for key in ("units", "unit") if key in attrs]
        accepted = _UNIT_LABELS[CANONICAL_UNITS[name]] | _CONVERTED_SOURCE_LABELS.get(
            name, set()
        )
        if name == "pet":
            accepted = accepted | {"mm"}
        if not labels or any(label not in accepted for label in labels):
            failures.append(
                f"units: {name} labelled {labels}, expected {CANONICAL_UNITS[name]}"
            )
    return failures


def admit_prepared_store(
    dataset: xr.Dataset,
    *,
    recipe: ForcingRecipe,
    forcing_required: bool = True,
    domain: GeoDataFrame | None = None,
    cells: tuple[Sequence[float], Sequence[float]] | None = None,
    window: tuple[str, str] | None = None,
) -> list[str]:
    """Named failures of a prepared store of unknown lineage; empty when admitted.

    The checks of :func:`admit_historical`, with ``units`` decided from the
    stored labels instead of catalog profiles, since no catalog produced the
    store: each required variable must carry a canonical label or one the
    reviewed ERA5 adapter leaves on converted values (:data:`HISTORICAL_BOUNDS`
    catch values left in those source units). A precipitation value in the
    wrong scale but labelled mm/day is not detected. A store that records its
    extraction recipe must match ``recipe`` (:func:`recorded_recipe_failures`);
    one that records none is admitted with a notice row.
    """
    variables = historical_variables(recipe, forcing_required)
    failures = admit_historical(
        dataset,
        recipe=recipe,
        forcing_required=forcing_required,
        domain=domain,
        cells=cells,
        window=window,
    )
    recipe_failures, unverified = recorded_recipe_failures(
        dataset.attrs, recipe, forcing_required
    )
    if any(failure.startswith("variables:") for failure in failures):
        return recipe_failures + failures
    failures = recipe_failures + _label_failures(dataset, variables) + failures
    if not failures and unverified is not None:
        from blueearth_cst.shared.snake_utils import log_row

        log_row(
            f"Prepared store recipe not verified: {unverified}; admitted by contract",
            module="extract",
        )
    return failures


_ABSENT = "absent"


def _same_json(left: Any, right: Any) -> bool:
    """JSON equality that keeps booleans apart from numbers."""
    return type(left) is type(right) and left == right


def recorded_recipe_failures(
    attrs: Mapping[str, Any], recipe: ForcingRecipe, forcing_required: bool = True
) -> tuple[list[str], str | None]:
    """Compare a store's recorded extraction recipe with the configured ``recipe``.

    The record is the store's ``forcing_extraction`` attribute, which the
    recipe route writes and every slice keeps. The comparison covers the
    extraction projection (``ForcingRecipe.extraction_dict``): the fields that
    change stored values. Preparation-only settings (pressure correction, a
    same-source lapse correction) are outside it and never refuse. A store
    serving precipitation only is compared on ``precip_source`` alone.

    Returns ``(failures, unverified)``: one failure naming every differing
    field, or none; ``unverified`` is why no comparison was possible (no or
    unreadable record), else None.
    """
    import json

    raw = attrs.get("forcing_extraction")
    if raw is None:
        return [], "no forcing_extraction attribute"
    try:
        recorded = json.loads(raw)
    except (TypeError, ValueError):
        return [], "forcing_extraction attribute is not JSON"
    configured = recipe.extraction_dict()
    schema = configured["schema_version"]
    if not isinstance(recorded, dict) or recorded.get("schema_version") != schema:
        found = recorded.get("schema_version") if isinstance(recorded, dict) else None
        return [], f"forcing_extraction schema {found!r} is not {schema}"
    if historical_variables(recipe, forcing_required) == ("precip",):
        keys = ["precip_source"]
    else:
        keys = sorted((set(recorded) | set(configured)) - {"schema_version"})
    differing = [
        f"{key} store {recorded.get(key, _ABSENT)}, set {configured.get(key, _ABSENT)}"
        for key in keys
        if not _same_json(recorded.get(key, _ABSENT), configured.get(key, _ABSENT))
    ]
    if not differing:
        return [], None
    return [
        "recipe: the store was extracted with another forcing recipe ("
        + "; ".join(differing)
        + "); relabel the forcing set to the store's recipe or point "
        "prepared_store_dir at a store extracted with this one"
    ], None


#: Plausibility guards for monthly CMIP6 source variables after the catalog
#: adapter (mm/day, degC, hPa, W/m2). They catch unconverted or mislabelled
#: units and signs; the precipitation floor tolerates model round-off below
#: zero. Variables not listed are checked for finiteness only.
PROJECTION_BOUNDS = {
    "precip": (-0.1, 2000.0),
    "temp": (-95.0, 65.0),
    "temp_min": (-95.0, 65.0),
    "temp_max": (-95.0, 65.0),
    "press": (300.0, 1150.0),
    "press_msl": (800.0, 1150.0),
    "kin": (0.0, 1500.0),
    "kout": (0.0, 1500.0),
}

#: Spacing of a monthly or daily time axis, in days.
_PROJECTION_STEP_DAYS = (0.9, 31.5)


def _projection_time_failures(dataset, window) -> list[str]:
    if "time" not in dataset.coords:
        return ["time: no time axis"]
    times = pd.DatetimeIndex(dataset["time"].values)
    if times.empty:
        return ["time: empty time axis"]
    if not times.is_unique or not times.is_monotonic_increasing:
        return ["time: labels are not unique and increasing"]
    failures = []
    if times.size > 1:
        step = float(np.median(np.diff(times.values) / np.timedelta64(1, "D")))
        low, high = _PROJECTION_STEP_DAYS
        if not low <= step <= high:
            failures.append(f"time: median step {step:g} days is not daily or monthly")
    if not str(dataset.attrs.get("cst_calendar", "")).strip():
        failures.append("time: calendar not declared (cst_calendar)")
    if window is not None:
        recorded = dataset.attrs.get("cst_acquisition_window", "")
        if recorded != " / ".join(window):
            failures.append(
                f"coverage: acquisition window {recorded!r}, needs {' / '.join(window)!r}"
            )
        start, end = (pd.Timestamp(bound) for bound in window)
        if times[0] < start or times[-1] > end + pd.Timedelta(days=1):
            failures.append(
                f"coverage: holds {times[0].date()}..{times[-1].date()}, "
                f"outside {start.date()}..{end.date()}"
            )
    return failures


def admit_projection_raw(
    dataset: xr.Dataset,
    *,
    variables: Sequence[str],
    units: Mapping[str, str] | None = None,
    window: tuple[str, str] | None = None,
    bbox: Sequence[float] | None = None,
    buffer: int = 0,
    region_fingerprint: str | None = None,
) -> list[str]:
    """Named failures of a raw CMIP6 slice for one request; empty when admitted.

    Checks, each reported under its name: ``variables`` (the requested source
    variables), ``units`` (each variable's ``units`` label equals the
    configured one; the adapter converts values without relabelling them),
    ``grid`` (the recorded native axes exist and are 1-D and strictly
    monotonic; regular spacing is not required, so Gaussian latitudes pass),
    ``time`` (unique increasing daily or monthly labels, declared calendar),
    ``coverage`` (the recorded acquisition ``window`` and, for ``bbox``, the
    request's native cells inside the stored ones, decided by
    ``native_cells.request_selection`` with the fetch's own selection),
    ``completeness`` (every variable finite in at least one request cell at
    every time step, so every month has a basin mean) and ``plausibility``
    (:data:`PROJECTION_BOUNDS` over the request cells).

    A slice that starts or ends inside its window passes: the store is short,
    and a fresh read returns the same steps. Omitted ``units``, ``window`` or
    ``bbox`` skip that check; without ``bbox`` completeness and plausibility
    cover every stored cell.
    """
    from blueearth_cst.projections import native_cells

    missing = sorted(set(variables) - set(dataset.data_vars))
    if missing:
        return [f"variables: missing {missing}"]
    failures = []
    if units is not None:
        failures += [
            f"units: {name} labelled {dataset[name].attrs.get('units')!r}, "
            f"expected {label!r}"
            for name, label in units.items()
            if name in dataset and dataset[name].attrs.get("units") != label
        ]
    record = native_cells.read_record(dataset.attrs)
    if record is None:
        failures.append(f"grid: no readable {native_cells.CELLS_ATTR} record")
    else:
        for name in ("y", "x"):
            dim = record[name].get("dim")
            values = np.asarray(dataset[dim].values) if dim in dataset.coords else None
            steps = np.diff(values) if values is not None and values.ndim == 1 else None
            if steps is None or not (np.all(steps > 0) or np.all(steps < 0)):
                failures.append(f"grid: {dim} is not a 1-D monotonic native axis")
    failures += _projection_time_failures(dataset, window)
    selection = {}
    if bbox is not None and record is not None and not failures:
        chosen = native_cells.request_selection(
            dataset, bbox, buffer, region_fingerprint
        )
        if chosen is None:
            failures.append(
                "coverage: the request's native cells are not inside the stored "
                "cells (or an edge sits at a rounding tie)"
            )
        else:
            selection = chosen
    if failures:
        return failures
    cells = dataset.isel(selection) if selection else dataset
    spatial = [record[name]["dim"] for name in ("y", "x")]
    for name in variables:
        field = cells[name]
        finite = np.isfinite(field).any(dim=spatial)
        if not bool(finite.all()):
            failures.append(
                f"completeness: {name} has {int((~finite).sum())} time step(s) "
                "without a finite value in the request cells"
            )
            continue
        if name in PROJECTION_BOUNDS:
            low, high = PROJECTION_BOUNDS[name]
            observed = (float(field.min()), float(field.max()))
            if observed[0] < low or observed[1] > high:
                failures.append(
                    f"plausibility: {name} spans {observed[0]:g}..{observed[1]:g}, "
                    f"outside {low:g}..{high:g}"
                )
    return failures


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
