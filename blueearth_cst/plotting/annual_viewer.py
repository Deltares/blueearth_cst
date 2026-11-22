"""Prepare the annual response explorer from saved scenario and indicator tables."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

from blueearth_cst.experiment.named_export import atomic_bytes, read_current_publication
from blueearth_cst.projections.change_factor_table import TABLE_COLUMNS_ANNUAL
from blueearth_cst.shared.plot_colors import load_palette
from blueearth_cst.shared.workflow_config_snapshot import resolve_file_reference


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _document(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _finite(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Expected a finite number, found {value!r}")
    return number


def annual_design(path: Path) -> dict[str, tuple[float, float]]:
    """Return the imposed mean changes shared by all twelve months at each point."""
    months = defaultdict(dict)
    for row in _rows(path):
        group, month = row["st_id"], int(row["month"])
        if month in months[group]:
            raise ValueError(f"Repeated month {month} for design point {group}")
        months[group][month] = tuple(
            _finite(row[k])
            for k in ("precip_change", "temp_change", "precip_variance_change")
        )
    design = {}
    for group, settings in months.items():
        if set(settings) != set(range(1, 13)) or len(set(settings.values())) != 1:
            raise ValueError(
                f"Design point {group} needs twelve identical monthly settings for an annual surface"
            )
        precip, temp, variance = settings[1]
        if variance != 0:
            raise ValueError(
                "The two-axis viewer requires unchanged precipitation variance"
            )
        design[group] = (precip, temp)
    if not design or len(set(design.values())) != len(design):
        raise ValueError(
            "Annual design points need distinct temperature and precipitation coordinates"
        )
    return design


def projections(path: Path) -> tuple[list[dict], int]:
    """Pair annual mean changes with identical model, member, scenario and windows."""
    identity = (
        "model",
        "scenario",
        "member",
        "horizon",
        "reference_window",
        "horizon_window",
    )
    pairs = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if set(rows.fieldnames or ()) != set(TABLE_COLUMNS_ANNUAL):
            raise ValueError(f"Expected an annual change-factor table at {path}")
        for row in rows:
            var = row["variable"]
            if row["statistic"] != "mean" or var not in {"precip", "temp"}:
                continue
            key = tuple(row[k] for k in identity)
            if var in pairs[key]:
                raise ValueError(f"Repeated {var} change for {key}")
            value = None
            if row["status"] == "ok":
                if row["relative_units"] != {"precip": "%", "temp": "degC"}[var]:
                    raise ValueError(f"Unexpected {var} change units for {key}")
                value = _finite(row["relative_value"])
            pairs[key][var] = value
    points = [
        dict(zip(identity, key, strict=True), **pair)
        for key, pair in sorted(pairs.items())
        if pair.get("temp") is not None and pair.get("precip") is not None
    ]
    return points, len(pairs) - len(points)


def _publication(experiment: Path, name: str, simulation: str, design: dict) -> dict:
    record = read_current_publication(experiment, name)
    manifest = _document(experiment / record["indicator_manifest"]["path"])
    if manifest["simulation_id"] != simulation:
        raise ValueError(f"{name} belongs to a different simulation")
    folder = experiment / "results/indicator_sets" / name
    metrics = {
        r["indicator"]: {
            "id": r["indicator"],
            "title": r["title"],
            "unit": r["output_units"],
            "description": r["description"],
            "relative": r["output_units"]
            in {
                "1",
                "dimensionless",
                "%",
                "percent",
                "mm",
                "mm/year",
                "mm/season",
                "days/season",
                "m3 s-1",
                "m3/s",
            },
            "reason": r["unavailable_reason"],
            "rows": [],
        }
        for r in _rows(folder / "indicators.csv")
    }
    groups = {r["group_id"]: r for r in _rows(folder / "group_metadata.csv")}
    for filename in sorted(record["files"]):
        if filename.endswith("_group_indicators.csv"):
            for row in _rows(folder / filename):
                group = groups[row["group_id"]]
                reference = group["is_reference"] == "true"
                x, y = (None, None) if reference else design[group["st_id"]]
                metrics[row["indicator"]]["rows"].append(
                    {
                        "location": row["location"],
                        "group": row["group_id"],
                        "x": x,
                        "y": y,
                        "reference": reference,
                        "value": _finite(row["value"])
                        if row["status"] == "available"
                        else None,
                        "status": row["status"],
                        "reason": row["reason"],
                    }
                )
    return {
        "name": name,
        "publication": record["publication_id"],
        "metrics": list(metrics.values()),
    }


def viewer_data(experiment: Path, projection_path: Path | None = None) -> dict:
    experiment = experiment.resolve()
    project = experiment.parent.parent
    anchors = {"project_root": project}
    sim = _document(experiment / "_engine/simulation.json")
    intent = _document(resolve_file_reference(sim["intent"], anchors))
    binding = intent["collection"]
    collection = _document(resolve_file_reference(binding["manifest"], anchors))
    if (
        sim["status"] != "ready"
        or sim["simulation_id"] != intent["simulation_id"]
        or any(
            collection[k] != binding[k]
            for k in ("collection_id", "collection_revision")
        )
    ):
        raise ValueError("Experiment and scenario set records disagree")
    if not collection.get("perturbation_lookup"):
        raise ValueError("This experiment has no stochastic perturbation grid")
    design = annual_design(
        resolve_file_reference(collection["perturbation_lookup"], anchors)
    )
    pointers = sorted(
        (experiment / "_engine/indicator_sets/names").glob("*/current.json")
    )
    sets = [
        _publication(experiment, p.parent.name, sim["simulation_id"], design)
        for p in pointers
    ]
    if not sets:
        raise ValueError("This experiment has no published named indicator sets")
    locations = {
        r["location"]
        for item in sets
        for metric in item["metrics"]
        for r in metric["rows"]
    }
    inventory = _document(resolve_file_reference(sim["response_inventory"], anchors))
    locations.update(str(series["location_id"]) for series in inventory["series"])
    registry = project / "data/spatial/location_registry.csv"
    station_names = {
        row["wflow_id"]: row["station_name"].replace("_", " ")
        for row in (_rows(registry) if registry.is_file() else [])
        if row.get("wflow_id") in locations and row.get("station_name")
    }
    if projection_path is None:
        matches = sorted(
            project.glob(
                "data/climate/projections/*/summary/*_change_factors_annual.csv"
            )
        )
        if len(matches) > 1:
            raise ValueError(
                "Multiple annual projection tables found. Select one with --projections."
            )
        projection_path = matches[0] if matches else None
    points, omitted = projections(projection_path) if projection_path else ([], 0)
    generation = _document(resolve_file_reference(collection["intent"], anchors))
    return {
        "experiment": experiment.name,
        "simulation": sim["simulation_id"],
        "sets": sets,
        "locations": sorted(locations),
        "stationNames": station_names,
        "grid": list(design.values()),
        "projections": points,
        "window": generation["scenario_spec"]["simulation_window"],
        "omitted": omitted,
        "projectionFile": projection_path.name if projection_path else None,
        "colors": load_palette()["scenarios"],
    }


def write_viewer(
    experiment: Path, output: Path, projection_path: Path | None = None
) -> None:
    if output.suffix.lower() != ".html":
        raise ValueError("Choose an .html output file")
    if any(
        output.resolve().is_relative_to((experiment / p).resolve())
        for p in ("results/indicator_sets", "_engine")
    ):
        raise ValueError(
            "Choose an output outside the indicator sets and engine records"
        )
    data = viewer_data(experiment, projection_path)
    template = (
        Path(__file__).with_name("annual-viewer.html").read_text(encoding="utf-8")
    )
    payload = json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_bytes(output, template.replace("__VIEWER_DATA__", payload).encode("utf-8"))
