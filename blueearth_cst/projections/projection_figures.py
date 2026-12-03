# -*- coding: utf-8 -*-
"""Pure WF2 suite folder/product contracts and configured-horizon parsing.

Folder declarations use distinct resolved analysis windows. Availability
tables decide which products are drawn; captions retain configured labels.
Scenario is the suite color channel; artists reuse WF0 publication tokens."""

from __future__ import annotations

import re
from collections.abc import Sequence

# Re-export for existing callers; the shared YAML owns the IPCC mapping.
from blueearth_cst.shared.plot_colors import SCENARIO_COLORS as SCENARIO_COLORS


def scenario_label(scenario: str) -> str:
    """Display name of a CMIP6 experiment (``ssp126`` -> ``SSP1-2.6``).

    Experiments outside the IPCC palette keep their literal ID.
    """
    if scenario == "ssp534-over":
        return "SSP5-3.4-OS"
    if scenario == "ssp370-lowNTCF":
        return "SSP3-7.0-LowNTCF"
    return (
        f"SSP{scenario[3]}-{int(scenario[4:]) / 10:.1f}"
        if scenario in SCENARIO_COLORS
        else scenario
    )


# Logical product keys remain independent of their public output filenames.
FIGURE_FILENAMES = {
    "availability.png": "cmip6_ensemble_coverage.png",
    "horizon-summary.png": "cmip6_precip_temp_change_horizons_basin.png",
    "spread-partition.png": "cmip6_precip_temp_spread_partition_basin.png",
    "water-balance.png": "cmip6_pet_water_balance_change_basin.png",
    "running-mean.png": "cmip6_precip_temp_anomaly_running_mean_basin.png",
    "trajectory-temperature.png": "cmip6_temp_annual_anomaly_basin.png",
    "trajectory-precipitation.png": "cmip6_precip_annual_anomaly_basin.png",
    "annual-temperature.png": "cmip6_temp_annual_basin.png",
    "annual-precipitation.png": "cmip6_precip_annual_basin.png",
    "change-temperature.png": "cmip6_temp_seasonal_change_basin.png",
    "change-precipitation-pct.png": "cmip6_precip_seasonal_change_basin.png",
    "values-precipitation-total.png": "cmip6_precip_seasonal_total_basin.png",
    "values-temperature-mean.png": "cmip6_temp_seasonal_mean_basin.png",
    "seasonal-cycle-temperature.png": "cmip6_temp_monthly_cycle_basin.png",
    "seasonal-cycle-precipitation.png": "cmip6_precip_monthly_cycle_basin.png",
    "monthly-change-temperature.png": "cmip6_temp_monthly_change_basin.png",
    "monthly-change-precipitation.png": "cmip6_precip_monthly_change_basin.png",
    "values-temperature-sd.png": "cmip6_temp_seasonal_sd_basin.png",
    "values-precipitation-sd.png": "cmip6_precip_seasonal_sd_basin.png",
    "values-precipitation-cv.png": "cmip6_precip_seasonal_cv_basin.png",
    "variability-member-ratios.png": "cmip6_precip_temp_variability_ratio_basin.png",
    "change-factor-cloud.png": "cmip6_precip_temp_change_cloud_basin.png",
    "change-factor-cloud-seasonal.png": "cmip6_precip_temp_change_cloud_seasonal_basin.png",
    "sign-agreement.png": "cmip6_precip_temp_sign_agreement_basin.png",
    # Filenames map back to one product key, so the full-period combined
    # cloud keeps a distinct name from the per-window cloud.
    "change-factor-cloud-combined.png": "cmip6_precip_temp_change_cloud_periods_basin.png",
}
FIGURE_KEYS = {filename: key for key, filename in FIGURE_FILENAMES.items()}


def figure_key(filename: str) -> str:
    """Resolve a canonical filename to the renderer's logical product key."""
    return FIGURE_KEYS[filename]


def period_folder(window_id: str) -> str:
    """Canonical folder for a resolved start/end analysis-window identity."""
    return f"period_{window_id.replace('-', '_')}"


_SUITE_PRODUCT_KEYS = {
    "F3.1": {"folder_kind": "full_period", "filenames": ("availability.png",)},
    "F3.4": {
        "folder_kind": "full_period",
        "filenames": ("trajectory-temperature.png", "trajectory-precipitation.png"),
    },
    "F3.4b": {
        "folder_kind": "full_period",
        "filenames": ("annual-temperature.png", "annual-precipitation.png"),
    },
    "F3.2": {
        "folder_kind": "period",
        "filenames": (
            "change-temperature.png",
            "change-precipitation-pct.png",
            "values-precipitation-total.png",
            "values-temperature-mean.png",
        ),
    },
    "F3.3": {
        "folder_kind": "period",
        "filenames": (
            "seasonal-cycle-temperature.png",
            "seasonal-cycle-precipitation.png",
            "monthly-change-temperature.png",
            "monthly-change-precipitation.png",
        ),
    },
    "F3.5a": {
        "folder_kind": "period",
        "filenames": (
            "values-temperature-sd.png",
            "values-precipitation-sd.png",
            "values-precipitation-cv.png",
        ),
    },
    "F3.5c": {"folder_kind": "period", "filenames": ("variability-member-ratios.png",)},
    "F3.6b": {
        "folder_kind": "period",
        "filenames": ("change-factor-cloud.png", "change-factor-cloud-seasonal.png"),
    },
    "F5.1": {"folder_kind": "period", "filenames": ("sign-agreement.png",)},
    "combined-cloud": {
        "folder_kind": "full_period",
        "filenames": ("change-factor-cloud-combined.png",),
    },
    "horizon-diagnostics": {
        "folder_kind": "full_period",
        "filenames": (
            "horizon-summary.png",
            "spread-partition.png",
            "water-balance.png",
            "running-mean.png",
        ),
    },
}

SUITE_PRODUCTS = {
    key: {
        **product,
        "filenames": tuple(FIGURE_FILENAMES[name] for name in product["filenames"]),
    }
    for key, product in _SUITE_PRODUCT_KEYS.items()
}


def suite_folders(horizons, water_year_start="Jan", reference_window=(1985, 2014)):
    """One owned folder for each distinct resolved analysis window."""
    from blueearth_cst.projections.get_change_climate_proj import analysis_windows

    records = analysis_windows(horizons, water_year_start, reference_window)
    return [
        "full_period",
        *dict.fromkeys(period_folder(r["window_id"]) for r in records.values()),
    ]


def parse_horizon_period(period: Sequence[int] | str) -> tuple[int, int]:
    """Return one inclusive ``(start_year, end_year)`` horizon pair.

    R01 delivers ``future_horizons`` as lists (``[2070, 2090]``); pre-R01
    configs delivered comma-separated strings (``"2070, 2090"``). Both are
    accepted, because a project config written against either is still valid.
    """
    values = period.split(",") if isinstance(period, str) else list(period)
    if len(values) != 2:
        raise ValueError(f"horizon period must contain two years, got {period!r}")
    try:
        start, end = (int(value) for value in values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"horizon years must be integers, got {period!r}") from exc
    if start > end:
        raise ValueError(f"horizon start must not exceed end, got {start}-{end}")
    return start, end


def sanitize_horizon_name(name: str) -> str:
    """Sanitize a configured horizon name into a portable directory name.

    A horizon name is free text in the config, and it reaches the filesystem
    here. Anything outside ``[a-z0-9]`` collapses to a single underscore, so a name
    that would otherwise produce an unopenable path on win-64 is caught at parse
    time rather than at the moment a figure is written.
    """
    slug = re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")
    if not slug:
        raise ValueError(f"horizon name has no portable characters: {name!r}")
    return slug


def horizon_directory(name: str, period: Sequence[int] | str) -> str:
    """Return ``<sanitized_name>_<start>_<end>`` for one horizon.

    The years are in the directory name, not only the horizon's label, because
    a project that redefines ``far`` from 2070-2090 to 2060-2080 would otherwise
    overwrite the old figure in place and leave nothing saying the window moved.
    """
    start, end = parse_horizon_period(period)
    return f"{sanitize_horizon_name(name)}_{start}_{end}"
