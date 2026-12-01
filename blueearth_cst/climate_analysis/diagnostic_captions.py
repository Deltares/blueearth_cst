"""Unnumbered scientific captions reused by Markdown, JSON and optional PNG bands."""

from blueearth_cst.climate_analysis.diagnostic_figures import View
from blueearth_cst.shared.forcing_labels import dataset_name

DESCRIPTIONS = {
    "seasonal": (
        "Monthly precipitation climatology. Lines show the mean monthly total; bands span the "
        "10th–90th percentiles across available years. Months follow the reporting-year order."
    ),
    "temperature": (
        "Monthly temperature climatology. The line shows mean monthly temperature and the "
        "band spans the 10th–90th percentiles across available years."
    ),
    "timing": (
        "Timing of cumulative annual precipitation reaching 25%, 50% and 75% of each year's total. "
        "Unfilled boxes span the interquartile range, whiskers the observed range, vertical lines the median, "
        "and numeric labels the mean day of the reporting year."
    ),
    "anomaly": (
        "Monthly precipitation departures from the calendar-month mean in the reference period. "
        "Brown indicates drier and teal wetter months; gray marks unavailable monthly totals. "
        "The continuous colour scale is symmetric about zero, spans all pooled finite departures, "
        "and is shared across sources and years. No temporal smoothing is applied."
    ),
    "spi": (
        "Standardized Precipitation Index at 3-, 6- and 12-month accumulation scales. "
        "Red indicates dryness, blue wetness and gray unavailable values; the distribution is fitted "
        "by calendar month using the reference period."
    ),
    "drought-events": (
        "Drought-event duration and accumulated SPI deficit for SPI-3 and SPI-12. "
        "Events are consecutive months below zero that reach SPI ≤ −1. Filled markers show complete "
        "events; hatched markers show truncated events that touch a data gap or "
        "record boundary, so their full duration and accumulated deficit are unknown."
    ),
    "extreme-intensity": (
        "Annual precipitation extremes and wet-day intensity: (a) maximum one-day precipitation "
        "(Rx1day), (b) maximum five-day precipitation (Rx5day), calculated from complete five-day "
        "windows within each reporting year, and (c) simple daily intensity index (SDII), the mean "
        "precipitation on observed wet days in each valid reporting year. Points show annual "
        "values; gaps indicate unavailable estimates. Panels share the year axis; units and "
        "vertical scales are specific to each index."
    ),
    "extreme-Wet days": (
        "Annual wet-day count, scaled from observed days to the full reporting year. "
        "Gaps indicate years without a valid estimate."
    ),
    "spell": (
        "Empirical pre-step exceedance of dry-spell length on a logarithmic probability axis; "
        "probabilities below 0.002 are omitted from the display. "
        "A dry day falls below the wet-day threshold; spells touching gaps or record edges "
        "are excluded."
    ),
    "acf": (
        "Autocorrelation of monthly precipitation anomalies at lags of 1–12 months. "
        "Pearson correlations use only pairs with usable monthly totals. Shading shows approximate "
        "pointwise 95% limits under no serial correlation (±1.96/√n, where n is the valid pair count "
        "at each lag); these limits are not adjusted for multiple comparisons."
    ),
    "slopes": (
        "Theil–Sen trends in annual precipitation, wet days and Rx1day. Points are slope estimates "
        "and whiskers are 95% intervals adjusted for lag-1 serial dependence; filled points "
        "have a two-sided Mann–Kendall p < 0.05."
    ),
    "series": (
        "Annual precipitation totals and descriptive Theil–Sen trend lines. End labels give "
        "the slope per decade; totals are shown only for valid reporting years."
    ),
    "pt": (
        "Seasonal precipitation anomalies against temperature anomalies. Precipitation is relative "
        "to its reference-season mean and temperature is an absolute departure; each point is a "
        "reporting year. The precipitation axis varies by season."
    ),
}


TITLES = {
    "seasonal": "Monthly precipitation climatology",
    "temperature": "Monthly temperature climatology",
    "timing": "Seasonal timing of precipitation accumulation",
    "anomaly": "Monthly precipitation anomalies",
    "spi": "Standardized Precipitation Index",
    "drought-events": "Drought-event duration and accumulated deficit",
    "extreme-intensity": "Annual precipitation extremes and wet-day intensity",
    "extreme-Wet days": "Annual wet-day count",
    "spell": "Dry-spell length exceedance",
    "acf": "Monthly precipitation anomaly autocorrelation",
    "slopes": "Annual precipitation and extreme-index trends",
    "series": "Annual precipitation totals and trends",
    "pt": "Seasonal precipitation and temperature anomalies",
    "spi-checks": "Reference-period SPI normality checks",
    "sensitivity": "Sensitivity of climate trends to the fitting period",
    "map-precip": "Native-grid annual precipitation climatology",
    "map-temp": "Native-grid annual temperature climatology",
    "map-pet": "Native-grid annual potential evapotranspiration climatology",
}


def title(
    name: str, sources: list[str], period, support: str, *, regridded: bool = False
) -> str:
    """Use the WF0 plot — dataset (years) format; support stays in captions.

    ``regridded`` drops "Native-grid" from a map borrowed onto another
    dataset's grid; its source label names that grid instead.
    """
    text = TITLES[name]
    if regridded:
        text = text.removeprefix("Native-grid ").capitalize()
    return f"{text} — {', '.join(sources)} ({period[0]}–{period[-1]})"


def pt_temperature_label(view: View) -> str | None:
    """The dataset behind the P–T scatter's temperature anomalies, if any."""
    source = next(
        (
            view.results[s].get("t_source")
            for s in view.sources
            if view.results[s].get("pt") is not None
        ),
        None,
    )
    if not source:
        return None
    return view.temp_label(source) if source in view.labels else dataset_name(source)


def caption(name: str, view: View) -> str:
    """Describe the displayed result and essential encodings in journal style."""
    descriptions = {
        "anomaly": "Monthly precipitation anomalies relative to the calendar-month mean. White marks the near-zero range shown on the scale. Brown indicates drier and teal wetter conditions. Gray denotes unavailable estimates. Colour limits cover the 95th percentile of displayed absolute anomalies, rounded outward. The darkest shades mark months beyond those limits.",
        "extreme-intensity": "Annual maximum one-day precipitation (a, Rx1day), maximum five-day precipitation (b, Rx5day), and mean wet-day intensity (c, SDII). Dashed lines show Theil–Sen trends.",
        "acf": "Autocorrelation of monthly precipitation anomalies. Shading indicates approximate pointwise 95% limits under no serial correlation.",
        "spell": "Dry-spell duration exceedance probabilities. Spells touching data gaps or record boundaries are excluded; probabilities below 0.002 are outside the displayed range.",
    }
    plotted = (
        [source for source in view.sources if view.results[source]["tclim"] is not None]
        if name == "temperature"
        else view.sources
    )
    label = view.temp_label if name == "temperature" else view.labels.__getitem__
    sources = ", ".join(label(source) for source in plotted)
    text = descriptions.get(name, DESCRIPTIONS[name])
    text += f" {sources}, {view.years[0]}–{view.years[-1]}."
    temperature = pt_temperature_label(view) if name == "pt" else None
    if temperature and sources != temperature:
        text += f" Temperature: {temperature}."
    if name in {"anomaly", "spi", "pt"}:
        text += f" Reference period: {view.reference[0]}–{view.reference[1]}."
    if name in {"extreme-intensity", "extreme-Wet days", "spell"}:
        text += f" Wet-day threshold: {view.wet_mm:g} mm."
    return text


def caption_details(name: str, view: View) -> str:
    """Retain methodological and coverage details separately from the short caption."""
    plotted = (
        [s for s in view.sources if view.results[s]["tclim"] is not None]
        if name == "temperature"
        else view.sources
    )
    label = view.temp_label if name == "temperature" else view.labels.__getitem__
    sources = ", ".join(label(s) for s in plotted)
    identity = f"{sources}; "
    period = f"{view.years[0]}–{view.years[-1]}"
    support = (
        view.support.replace("_", " ")
        .replace("avg", "average")
        .replace("equal-weight cells", "equally weighted grid cells")
    )
    context = f"{identity}{period}; {support}."
    detail = DESCRIPTIONS[name]
    if name.startswith("extreme-"):
        detail += (
            " Dashed lines show Theil–Sen trends; source-colored labels give slopes "
            "per decade."
        )
    if name == "anomaly":
        detail += f" Requested reference: {view.reference[0]}–{view.reference[1]}."
        for source in plotted:
            month_support = view.results[source]["anomaly_reference_support"]
            usable = [row for row in month_support if row["count"]]
            if usable:
                start = min(row["start"] for row in usable)
                end = max(row["end"] for row in usable)
                counts = [row["count"] for row in month_support]
                detail += (
                    f" {view.labels[source]} usable reference totals: {start}–{end}; "
                    f"{min(counts)}–{max(counts)} observations per calendar month "
                    "(span may contain gaps)."
                )
            else:
                detail += f" {view.labels[source]}: no usable reference totals."
    if name == "spi":
        if view.reference[0] == view.years[0] and view.reference[1] == view.years[-1]:
            context = f"{identity}{period} (reference period); {support}."
        else:
            detail += f" Reference: {view.reference[0]}–{view.reference[1]}."
    if name == "spi":
        distribution = view.results[view.sources[0]]["spi_dist"]
        detail += (
            f" Fit: {'Pearson III' if distribution == 'pearson3' else distribution}."
        )
    if name in {"extreme-intensity", "extreme-Wet days", "spell"}:
        detail += f" Wet day: ≥{view.wet_mm:g} mm."
    if name == "spell":
        counts = ", ".join(
            f"{view.labels[s]} {view.results[s]['n_spells']}" for s in view.sources
        )
        detail += f" Complete spells: {counts}."
    if name == "acf":
        pairs = []
        for s in view.sources:
            values = view.results[s]["acf"]["pairs"]
            pairs.append(f"{view.labels[s]} {values.min()}–{values.max()}")
        detail += f" Valid monthly observation pairs per lag: {', '.join(pairs)}."
    if name == "pt":
        temperature = pt_temperature_label(view)
        if temperature:
            detail += f" Temperature source: {temperature}."
    return f"{detail} {context}"
