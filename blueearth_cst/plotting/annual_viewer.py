"""Prepare the response surface explorer from saved scenario and indicator tables."""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

from blueearth_cst.experiment.legacy_indicator_names import indicator_names
from blueearth_cst.experiment.named_export import read_current_publication
from blueearth_cst.plotting.viewer_io import (
    DEFAULT_OUTPUT,
    check_output,
    confined,
    document,
    local_reason,
    write_html,
)
from blueearth_cst.plotting.viewer_products import (
    ANNUAL_PROJECTION_SUFFIX,
    annual_projection_table,
    projection_inventory,
    projection_reason,
    projection_units,
    verify_projection,
)
from blueearth_cst.shared.plot_colors import load_palette
from blueearth_cst.shared.workflow_config_snapshot import resolve_file_reference

RESULT_ERRORS = (OSError, ValueError, KeyError, TypeError, csv.Error)


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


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
    points, omitted, _ = annual_projection_table(path)
    return points, omitted


def publication_names(experiment: Path) -> list[str]:
    """Find candidate named pointers from both retained directory layouts."""
    names = set()
    for layout in ("indicator_sets", "metric_sets"):
        parent = experiment / "_engine" / layout / "names"
        try:
            confined(parent, experiment)
        except ValueError:
            continue
        for folder in parent.glob("*"):
            if (folder / "current.json").is_file() or (
                folder / "current.json"
            ).is_symlink():
                names.add(folder.name)
    return sorted(names)


def checked_publication(
    experiment: Path, name: str, simulation: str
) -> tuple[dict, Path]:
    """Verify one named publication and bind it to this experiment's simulation."""
    current = experiment / "_engine/indicator_sets/names" / name / "current.json"
    current_target = confined(current, experiment)
    if current.is_symlink() and not current_target.is_file():
        raise ValueError(f"{name}: broken current pointer")
    legacy = not current_target.exists()
    layout = "metric_sets" if legacy else "indicator_sets"
    confined(
        experiment / "_engine" / layout / "names" / name / "current.json", experiment
    )
    folder = experiment / "results" / layout / name
    if confined(folder, experiment) != folder:
        raise ValueError(f"{name}: the published results directory is aliased")
    for entry in folder.iterdir():
        confined(entry, folder)
    record = read_current_publication(experiment, name)
    manifest = document(
        confined(experiment / record["indicator_manifest"]["path"], experiment)
    )
    if manifest["simulation_id"] != simulation:
        raise ValueError(f"{name} belongs to a different simulation")
    return record, folder


def saved_publications(
    experiment: Path, names: list[str], simulation_id: str
) -> tuple[dict[str, tuple[dict, Path]], dict[str, str]]:
    """Keep successful publications and report verification failures by set."""
    publications = {}
    errors = {}
    for name in names:
        try:
            publications[name] = checked_publication(experiment, name, simulation_id)
        except RESULT_ERRORS as error:
            errors[name] = (
                f"Current publication could not be verified. {local_reason(error, experiment)}"
            )
    return publications, errors


def _publication(name: str, record: dict, folder: Path, design: dict) -> dict:
    """Read available annual values from an already verified named publication."""
    legacy = folder.parent.name == "metric_sets"
    dictionary = (
        "metrics.csv"
        if legacy and "metrics.csv" in record["files"]
        else "indicators.csv"
    )
    definitions = _rows(folder / dictionary)
    if legacy:
        definitions = indicator_names(definitions)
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
        for r in definitions
    }
    groups = {r["group_id"]: r for r in _rows(folder / "group_metadata.csv")}
    for filename in sorted(record["files"]):
        if filename.endswith(("_group_indicators.csv", "_group_metrics.csv")):
            for raw_row in _rows(folder / filename):
                row = indicator_names(raw_row) if legacy else raw_row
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


def simulation(experiment: Path) -> dict:
    """Read a simulation marker and check its binding to the retained intent."""
    project = experiment.parent.parent
    anchors = {"project_root": project}
    sim = document(confined(experiment / "_engine/simulation.json", experiment))
    intent = document(
        confined(resolve_file_reference(sim["intent"], anchors), experiment)
    )
    if (
        sim["status"] != "ready"
        or sim["simulation_id"] != intent["simulation_id"]
        or intent.get("experiment_name", experiment.name) != experiment.name
    ):
        raise ValueError("Experiment simulation and intent disagree")
    return sim


def _surface_inputs(experiment: Path, sim: dict) -> tuple[dict, dict]:
    """Read the bound annual design and generation window."""
    anchors = {"project_root": experiment.parent.parent}
    intent = document(resolve_file_reference(sim["intent"], anchors))
    binding = intent["collection"]
    marker = resolve_file_reference(binding["manifest"], anchors)
    collection = document(marker)
    anchors["record_directory"] = marker.parent
    if any(
        collection[k] != binding[k] for k in ("collection_id", "collection_revision")
    ):
        raise ValueError("Experiment and scenario set records disagree")
    if not collection.get("perturbation_lookup"):
        raise ValueError("This experiment has no stochastic perturbation grid")
    design = annual_design(
        resolve_file_reference(collection["perturbation_lookup"], anchors)
    )
    generation = document(resolve_file_reference(collection["intent"], anchors))
    return design, generation["scenario_spec"]["simulation_window"]


def projection_choices(project: Path) -> list[dict]:
    """Prepare independent annual overlay choices, including unavailable ensembles."""
    choices = []
    for unit in projection_units(project):
        path = unit
        try:
            record = projection_inventory(unit)
            summary = confined(unit / "summary", unit)
            matches = set(summary.glob(f"*{ANNUAL_PROJECTION_SUFFIX}"))
            if record is not None:
                matches.update(
                    unit / name
                    for name in record["files"]
                    if Path(name).parent == Path("summary")
                    and name.endswith(ANNUAL_PROJECTION_SUFFIX)
                )
            if not matches:
                continue
            if len(matches) != 1:
                raise ValueError(
                    "Multiple annual change-factor tables in this ensemble."
                )
            path = matches.pop()
            verify_projection(path, unit, record)
            points, omitted = projections(path)
            if not points:
                raise ValueError(
                    f"No paired annual changes ({omitted} incomplete pairs)."
                )
        except (OSError, ValueError, csv.Error, TypeError) as error:
            choices.append(
                {"label": unit.name, "reason": projection_reason(error, path, project)}
            )
        else:
            choices.append(
                {
                    "label": unit.name,
                    "file": path.name,
                    "points": points,
                    "omitted": omitted,
                }
            )
    return choices


def surface_data(
    experiment: Path,
    sim: dict,
    publications: dict[str, tuple[dict, Path]],
    choices: list[dict],
) -> tuple[dict, dict[str, str]]:
    """Prepare the explorer and identify sets that cannot supply its values."""
    project = experiment.parent.parent
    anchors = {"project_root": project}
    design, window = _surface_inputs(experiment, sim)
    sets = []
    errors = {}
    for name, (record, folder) in publications.items():
        try:
            sets.append(_publication(name, record, folder, design))
        except RESULT_ERRORS as error:
            errors[name] = local_reason(error, project)
    if not sets:
        reason = next(
            iter(errors.values()),
            "This experiment has no published named indicator sets",
        )
        raise ValueError(reason)
    locations = {
        r["location"]
        for item in sets
        for metric in item["metrics"]
        for r in metric["rows"]
    }
    inventory = document(
        confined(resolve_file_reference(sim["response_inventory"], anchors), experiment)
    )
    locations.update(str(series["location_id"]) for series in inventory["series"])
    registry = project / "data/spatial/location_registry.csv"
    try:
        rows = _rows(confined(registry, project)) if registry.is_file() else []
    except (OSError, ValueError, csv.Error):
        rows = []
    station_names = {
        row["wflow_id"]: row["station_name"].replace("_", " ")
        for row in rows
        if row.get("wflow_id") in locations and row.get("station_name")
    }
    eligible = [choice for choice in choices if "points" in choice]
    selected = eligible[0] if len(eligible) == 1 else {}
    data = {
        "experiment": experiment.name,
        "simulation": sim["simulation_id"],
        "sets": sets,
        "locations": sorted(locations),
        "stationNames": station_names,
        "grid": list(design.values()),
        "projections": selected.get("points", []),
        "window": window,
        "omitted": selected.get("omitted", 0),
        "projectionFile": selected.get("file"),
        "projectionChoices": choices,
        "colors": load_palette()["scenarios"],
    }
    return data, errors


def viewer_data(experiment: Path, projection_path: Path | None = None) -> dict:
    """Read the annual explorer payload for direct experiment mode."""
    experiment = experiment.resolve()
    sim = simulation(experiment)
    publications, verification_errors = saved_publications(
        experiment, publication_names(experiment), sim["simulation_id"]
    )
    if not publications and verification_errors:
        raise ValueError(next(iter(verification_errors.values())))
    if projection_path is None:
        choices = projection_choices(experiment.parent.parent)
    else:
        points, omitted = projections(projection_path)
        choices = [
            {
                "label": projection_path.name,
                "file": projection_path.name,
                "points": points,
                "omitted": omitted,
            }
        ]
    data, errors = surface_data(experiment, sim, publications, choices)
    data["setWarnings"] = verification_errors | errors
    return data


def write_viewer(
    experiment: Path, output: Path, projection_path: Path | None = None
) -> None:
    """Publish the annual explorer through the direct experiment entry point."""
    experiment = experiment.resolve()
    project = experiment.parent.parent
    default = experiment / "results" / DEFAULT_OUTPUT
    if output.absolute() == default:
        confined(output, experiment)
    target = output.resolve()
    if target.is_relative_to(project):
        parts = tuple(part.casefold() for part in target.relative_to(project).parts)
        if (
            len(parts) == 4
            and parts[0] == "experiments"
            and parts[2:] == ("results", DEFAULT_OUTPUT)
        ):
            if target != default.resolve():
                raise ValueError(
                    "Choose an output different from another experiment's viewer"
                )
    check_output(output, project, "annual-viewer.html")
    data = viewer_data(experiment, projection_path)
    write_html(output, "annual-viewer.html", "__VIEWER_DATA__", data)
