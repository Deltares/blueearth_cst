"""User change-factor files as the projection source of a delta collection.

``delta_change.factors_path`` names a netCDF of monthly change factors
prepared outside the toolbox, so delta generation needs no projection
analysis run. The file is admitted by the change-factor contract
(:func:`admit_change_factors`) and each run is adapted to the WF2
member-grid schema, so ``delta_wf2.member_factors`` maps it onto the
historical grid and applies the dry-reference policy exactly as for WF2
members.

File shape: dimensions ``run``, ``month`` (1..12) and two spatial axes with a
CRS; per-run coordinates ``model``, ``scenario``, ``member``, ``window_id``,
``reference_start``/``reference_end`` and ``future_start``/``future_end``
(years); variables ``temp_change`` (additive, degC or K), ``precip_change``
(ratio ``1`` or percent ``%``), and optionally ``precip_reference`` and
``precip_future`` (monthly means, mm/day). A missing ratio is a dry month
only where ``precip_reference`` holds its reference mean; the policy then
decides, and capping needs ``precip_future``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import xarray as xr

from blueearth_cst.shared.provenance import file_sha256


def precipitation_ratio(factors: xr.Dataset) -> xr.DataArray:
    """``precip_change`` as a ratio, converting a declared percent change."""
    change = factors["precip_change"]
    if change.attrs.get("units") in {"%", "percent"}:
        return 1.0 + change / 100.0
    return change


#: Spellings of mm/day (as ``forcing_data`` accepts them for historical data).
_MM_PER_DAY = {"mm/day", "mm d-1", "mm d**-1", "mm day-1"}
#: Accepted unit labels of a change-factor file (delta change).
CHANGE_FACTOR_UNITS = {
    "temp_change": {"degC", "K", "degree_Celsius", "degrees_Celsius"},
    "precip_change": {"1", "ratio", "%", "percent"},
    "precip_reference": _MM_PER_DAY,
    "precip_future": _MM_PER_DAY,
}
#: Run coordinates a change-factor file declares for each member and window.
CHANGE_FACTOR_RUN_COORDS = (
    "model",
    "scenario",
    "member",
    "window_id",
    "reference_start",
    "reference_end",
    "future_start",
    "future_end",
)
#: Plausibility guards: an additive temperature change (K) and a precipitation
#: ratio. They catch absolute values or percentages read as ratios.
CHANGE_FACTOR_BOUNDS = {"temp_change": (-30.0, 30.0), "precip_ratio": (0.0, 20.0)}


def admit_change_factors(dataset: xr.Dataset, min_reference: float) -> list[str]:
    """Named failures of a user change-factor file; empty when admitted.

    Checks, each reported under its name: ``variables`` (``temp_change`` and
    ``precip_change``), ``units`` (:data:`CHANGE_FACTOR_UNITS`: additive
    degC/K, ratio or percent, mm/day reference and future means), ``grid``
    (a CRS and 1-D monotonic spatial axes), ``time`` (a ``month`` axis of
    exactly 1..12), ``coverage`` (the :data:`CHANGE_FACTOR_RUN_COORDS` on a
    ``run`` axis, unique members per window, ordered periods, one reference
    period), ``completeness`` (every run and month has finite temperature
    change, and a missing precipitation ratio only where the reference mean is
    below ``min_reference`` mm/day, a dry month) and ``plausibility``
    (:data:`CHANGE_FACTOR_BOUNDS`, nonnegative means). Coverage of the basin's
    cells and the dry-reference policy are decided when the factors are mapped
    onto the historical grid.
    """
    import hydromt  # noqa: F401 -- registers the raster accessor

    missing = sorted({"temp_change", "precip_change"} - set(dataset.data_vars))
    if missing:
        return [f"variables: missing {missing}"]
    failures = []
    for name, accepted in CHANGE_FACTOR_UNITS.items():
        if name in dataset and dataset[name].attrs.get("units") not in accepted:
            failures.append(
                f"units: {name} labelled {dataset[name].attrs.get('units')!r}, "
                f"expected one of {sorted(accepted)}"
            )
    try:
        crs = dataset.raster.crs
        dims = (dataset.raster.y_dim, dataset.raster.x_dim)
    except Exception as error:  # the raster accessor names what it cannot find
        return failures + [f"grid: {error}"]
    if crs is None:
        failures.append("grid: no CRS")
    for dim in dims:
        steps = np.diff(np.asarray(dataset[dim].values, dtype=float))
        if not (np.all(steps > 0) or np.all(steps < 0)):
            failures.append(f"grid: {dim} is not a 1-D monotonic axis")
    months = dataset["month"].values.tolist() if "month" in dataset.coords else None
    if months != list(range(1, 13)):
        failures.append(f"time: month axis {months}, expected 1..12")
    absent = [c for c in CHANGE_FACTOR_RUN_COORDS if c not in dataset.coords]
    if "run" not in dataset.dims or absent:
        failures.append(f"coverage: no run axis with coordinates {absent or ['run']}")
    if failures:
        return failures
    runs = [
        tuple(dataset[name].values[i].item() for name in CHANGE_FACTOR_RUN_COORDS)
        for i in range(dataset.sizes["run"])
    ]
    if len({run[:4] for run in runs}) != len(runs):
        failures.append("coverage: a model/scenario/member/window_id repeats")
    if any(run[4] > run[5] or run[6] > run[7] for run in runs):
        failures.append("coverage: a period starts after it ends")
    windows = {}
    for run in runs:
        windows.setdefault(run[3], set()).add(run[4:])
    if any(len(periods) != 1 for periods in windows.values()):
        failures.append("coverage: one window_id carries different periods")
    if len({run[4:6] for run in runs}) != 1:
        failures.append("coverage: windows disagree on the reference period")
    spatial = list(dims)
    if not bool(np.isfinite(dataset["temp_change"]).any(dim=spatial).all()):
        failures.append("completeness: temp_change has a run and month without values")
    ratio = precipitation_ratio(dataset)
    unexplained = ratio.isnull()
    if "precip_reference" in dataset:
        reference = dataset["precip_reference"]
        unexplained = unexplained & ~(reference < min_reference)
    # A cell with no value in any month is outside the product's domain.
    unexplained = unexplained & ratio.notnull().any("month")
    if bool(unexplained.any()):
        failures.append(
            "completeness: precip_change is missing where no reference mean "
            f"below {min_reference:g} mm/day makes it a dry month"
        )
    for name, values in (
        ("temp_change", dataset["temp_change"]),
        ("precip_ratio", ratio),
    ):
        low, high = CHANGE_FACTOR_BOUNDS[name]
        observed = (float(values.min()), float(values.max()))
        if observed[0] < low or observed[1] > high:
            failures.append(
                f"plausibility: {name} spans {observed[0]:g}..{observed[1]:g}, "
                f"outside {low:g}..{high:g}"
            )
    for name in ("precip_reference", "precip_future"):
        if name in dataset and float(dataset[name].min()) < 0:
            failures.append(f"plausibility: {name} is negative")
    return failures


def _period(start: int, end: int) -> dict:
    """A window part in the shape ``delta_wf2.resolve_windows`` returns."""
    return {
        "configured": [start, end],
        "effective": [f"{start:04d}-01-01", f"{end:04d}-12-31"],
        "labels": [start, end],
    }


def member_changes(factors: xr.Dataset, index: int, min_reference: float):
    """Run ``index`` of an admitted factor file in the WF2 member-grid schema."""
    import hydromt  # noqa: F401 -- registers the raster accessor

    run = factors.isel(run=index, drop=True)
    ratio = precipitation_ratio(factors).isel(run=index, drop=True)
    reference = (
        run["precip_reference"]
        if "precip_reference" in run
        # Without reference means a missing ratio is a gap, never a dry month.
        else xr.ones_like(ratio).where(ratio.notnull())
    )
    future = (
        run["precip_future"] if "precip_future" in run else xr.full_like(ratio, np.nan)
    )
    changes = xr.Dataset(
        {
            "temp_monthly": run["temp_change"].assign_attrs(units="degC"),
            "precip_monthly_ratio": ratio.assign_attrs(min_reference=min_reference),
            "precip_monthly_reference": reference,
            "precip_monthly_future": future,
        }
    )
    changes.raster.set_crs(factors.raster.crs)
    return changes


def resolve_factor_file(path: Path, min_reference: float) -> dict:
    """Admit a factor file and select its windows and members.

    Returns the selection ``delta_wf2.resolve_windows`` returns for WF2
    products, with each member's adapted dataset under ``changes`` and the
    file's checksum. ``min_reference`` (mm/day) labels withheld ratios when the
    file's ``precip_change`` carries no ``min_reference`` of its own. Raises
    ValueError naming every failed check.
    """
    path = Path(path).resolve(strict=True)
    with xr.open_dataset(path) as opened:
        factors = opened.load()
    declared = factors["precip_change"].attrs if "precip_change" in factors else {}
    threshold = float(declared.get("min_reference", min_reference))
    failures = admit_change_factors(factors, threshold)
    if failures:
        raise ValueError(
            f"change factors {path} fail admission: " + "; ".join(failures)
        )
    windows: dict[str, dict] = {}
    members = []
    for index in range(factors.sizes["run"]):
        coords = {
            name: factors[name].values[index].item()
            for name in ("model", "scenario", "member", "window_id")
        }
        window_id = str(coords["window_id"])
        entry = windows.setdefault(
            window_id,
            {
                "window_id": window_id,
                "names": [window_id],
                "reference": _period(
                    int(factors["reference_start"].values[index]),
                    int(factors["reference_end"].values[index]),
                ),
                "future": _period(
                    int(factors["future_start"].values[index]),
                    int(factors["future_end"].values[index]),
                ),
                "members": 0,
                "unavailable": [],
            },
        )
        entry["members"] += 1
        members.append(
            {key: str(value) for key, value in coords.items()}
            | {
                "source_path": path,
                "changes": member_changes(factors, index, threshold),
            }
        )
    entries = list(windows.values())
    return {
        "windows": entries,
        "members": members,
        "reference": entries[0]["reference"],
        "water_year_start": "Jan",
        "variable_spec": {},
        "sha256": file_sha256(path),
    }
