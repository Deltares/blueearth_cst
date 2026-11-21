"""Evaluate and publish run-level response indicators for a WF1 forcing recipe."""

import csv
import json
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from blueearth_cst.experiment import (
    indicator_registry,
    indicator_sets,
    return_level_validation,
)
from blueearth_cst.experiment.export_wflow_results import _format_value
from blueearth_cst.indicators import loader
from blueearth_cst.indicators.series import ResponseSeries
from blueearth_cst.indicators.temporal import resolve_month_reference
from blueearth_cst.model.historical_comparison import complete_reporting_years
from blueearth_cst.shared.response_tables import (
    ResponseRequest,
    open_table_responses,
    read_table_record,
)
from blueearth_cst.shared.snake_utils import (
    water_year_end_anchor,
    water_year_start_number,
)

DICTIONARY_COLUMNS = (
    "indicator",
    "title",
    "description",
    "variable",
    "output_units",
    "method",
    "parameters",
    "status",
    "reason",
)


def _reporting_series(
    series: tuple[ResponseSeries, ...], water_year_start: str
) -> tuple[ResponseSeries, ...]:
    """Keep only complete dates of the assessment water years."""
    first = series[0].time[0]
    last = series[0].time[-1]
    try:
        years = complete_reporting_years(first, last, water_year_start)
    except ValueError:
        return ()
    month = water_year_start_number(water_year_start)
    start = pd.Timestamp(years["start"], month, 1)
    stop = pd.Timestamp(years["end"] + 1, month, 1)
    keep = (series[0].time >= start) & (series[0].time < stop)
    return tuple(
        replace(
            item,
            time=item.time[keep],
            values=item.values[keep],
            missing=item.missing[keep],
        )
        for item in series
    )


def _write_csv(path: Path, columns: tuple[str, ...], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def publish_historical_indicators(
    record_path: Path,
    output_dir: Path,
    *,
    project: dict,
    settings: dict,
    selection: indicator_sets.Selection,
    forcing_id: str | None,
    water_year_start: str,
) -> dict[str, list[str]]:
    """Write named run-level indicator tables and return unavailable indicators."""
    record = read_table_record(record_path)
    locations = {
        token: item["locations"] for token, item in record["variables"].items()
    }
    project = {**project, "climate": {"forcing_id": forcing_id}}
    sets = indicator_sets.selected_sets(
        project,
        settings,
        selection,
        simulation_path=True,
        retained_variables=lambda: list(locations),
        legacy_context="",
    )
    required_variables = {
        requirement.variable
        for selected in sets
        for declaration in selected.declarations
        for requirement in declaration.requirements
    }
    if any(item.reference for selected in sets for item in selected.declarations):
        required_variables.add("q")
    variables = tuple(sorted(required_variables & locations.keys()))
    run_id = f"run_{forcing_id or 'default'}"
    series = (
        _reporting_series(
            open_table_responses(run_id, record_path, ResponseRequest(variables)),
            water_year_start,
        )
        if variables
        else ()
    )
    anchor = water_year_end_anchor(water_year_start)
    missing_by_set = {}
    products = {}
    prepared = {}
    references = {}
    validation = None
    for selected in sets:
        rows = defaultdict(list)
        dictionary = []
        for item in sorted(selected.indicators, key=lambda item: item.indicator):
            declaration = item.declaration
            token = declaration.table_variable
            required = {
                requirement.variable for requirement in declaration.requirements
            }
            if declaration.reference:
                required.add("q")
            missing = sorted(required - locations.keys())
            if missing:
                reason = ", ".join(f"missing_response:{key}" for key in missing)
            else:
                reason = "" if series else "no_complete_reporting_year"
            primary = sorted(map(str, locations.get(token, ())))
            scope = "group" if declaration.grain == "bundle" else "run"
            identifier = {
                f"{scope}_id": f"group_{forcing_id or 'default'}"
                if scope == "group"
                else run_id
            }
            entries = rows[token, scope]
            blocked = dict.fromkeys(primary, reason) if reason else {}
            if not reason:
                for location, cause in loader.unavailable(declaration, primary):
                    blocked.update(
                        dict.fromkeys(
                            primary if location is None else [str(location)], cause
                        )
                    )
            unblocked = set(primary) - blocked.keys()
            if unblocked:
                reference = None
                if declaration.reference:
                    which = "wet" if declaration.statistic == "wetmonth_mean" else "dry"
                    if which not in references:
                        references[which] = asdict(
                            resolve_month_reference(
                                [item for item in series if item.variable == "q"],
                                expected_run_ids=(run_id,),
                                which=which,
                            )
                        )
                    reference = references[which]
                inputs = [
                    item
                    for item in series
                    if item.variable in required and item.location_id in unblocked
                ]
                if scope == "group" and validation is None:
                    validation = return_level_validation.build_declaration()
                result = loader.evaluate(
                    declaration,
                    inputs,
                    anchor=anchor,
                    reference=reference,
                    expected_run_ids=(run_id,),
                    validation=validation,
                    _prepared=prepared,
                )
                for location, value in result.values.items():
                    location = str(location)
                    status = result.statuses[location]
                    if status == "unavailable":
                        refusal = result.metadata.get("refusals", {}).get(location, {})
                        blocked[location] = refusal.get(
                            "reason", "calculation_unavailable"
                        )
                        continue
                    entries.append(
                        {
                            "indicator": item.indicator,
                            "location": location,
                            **identifier,
                            "value": _format_value(np.float32(value)),
                            "status": status,
                            "reason": "",
                        }
                    )
            for location, cause in sorted(blocked.items()):
                entries.append(
                    {
                        "indicator": item.indicator,
                        "location": location,
                        **identifier,
                        "value": "",
                        "status": "unavailable",
                        "reason": cause,
                    }
                )
            gaps = sorted({reason, *blocked.values()} - {""})
            if gaps:
                missing_by_set.setdefault(selected.set_id, []).append(item.indicator)
            dictionary.append(
                {
                    "indicator": item.indicator,
                    "title": item.title,
                    "description": item.description,
                    "variable": token,
                    "output_units": indicator_registry.output_units(declaration),
                    "method": item.method,
                    "parameters": json.dumps(item.parameters, sort_keys=True),
                    "status": (
                        "partial"
                        if primary and set(primary) - blocked.keys()
                        else "unavailable"
                    )
                    if gaps
                    else "available",
                    "reason": ", ".join(gaps),
                }
            )
        products[selected.set_id] = dictionary, rows
    if not selection.partial and missing_by_set:
        unavailable = ", ".join(
            f"{set_id}/{name}"
            for set_id, names in missing_by_set.items()
            for name in names
        )
        raise ValueError(
            f"Historical indicators unavailable in strict mode: {unavailable}"
        )
    for set_id, (dictionary, rows) in products.items():
        target = output_dir / set_id
        target.mkdir(parents=True, exist_ok=True)
        _write_csv(target / "indicators.csv", DICTIONARY_COLUMNS, dictionary)
        for (token, scope), entries in rows.items():
            entries.sort(key=lambda row: (row["indicator"], row["location"]))
            columns = (
                "indicator",
                "location",
                f"{scope}_id",
                "value",
                "status",
                "reason",
            )
            _write_csv(target / f"{token}_{scope}_indicators.csv", columns, entries)
    return missing_by_set


if __name__ == "__main__":
    from blueearth_cst.shared.snake_utils import listed, log_row, plural, tee_to_log

    sm = globals()["snakemake"]
    with tee_to_log(sm.log[0]):
        selection = indicator_sets.parse_selection(
            sm.params.settings, sm.params.config_path
        )
        if {
            source.set_id: source.sha256 for source in selection.sets
        } != sm.params.sources:
            raise ValueError("Indicator definitions changed after workflow planning")
        target = Path(sm.output.sets)
        gaps = publish_historical_indicators(
            Path(sm.input.response_record),
            target,
            project=sm.params.project,
            settings=sm.params.settings,
            selection=selection,
            forcing_id=sm.params.forcing_id,
            water_year_start=sm.params.water_year_start,
        )
        for set_id, names in gaps.items():
            log_row(
                f"{set_id}: unavailable indicators {listed(names)}",
                module="indicators",
                level="WARNING",
            )
        log_row(
            f"Wrote {plural(len(selection.sets), 'indicator set')} → {target}",
            module="indicators",
        )
