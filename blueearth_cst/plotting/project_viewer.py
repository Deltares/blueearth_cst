"""Build an offline index of the available results in one CST output directory."""

import csv
from collections import Counter
from datetime import datetime
from pathlib import Path

from blueearth_cst.plotting import annual_viewer, viewer_products
from blueearth_cst.plotting.viewer_io import (
    DEFAULT_OUTPUT,
    check_output,
    confined,
    document,
    local_reason,
    relative_href,
    write_html,
)

OVERVIEW = "project-viewer.html"
DETAIL = "annual-viewer.html"
RESULT_ERRORS = annual_viewer.RESULT_ERRORS


def _invocation_outcomes(project: Path) -> dict:
    """Index terminal WF4 outcomes by set and the exact retained publication."""
    outcomes = {}
    directory = project / "config/_engine/invocations"
    try:
        confined(directory, project)
    except ValueError:
        return outcomes
    for path in sorted(directory.glob("*.json")):
        try:
            record = document(confined(path, directory))
            if (
                record.get("schema_version") != "invocation/1"
                or record.get("workflow") != "simulate_system"
                or record.get("mode") != "execute"
                or record.get("status") not in {"failed", "succeeded"}
                or record.get("work_performed") == "no"
                or not isinstance(record.get("indicator_set_outcomes"), list)
            ):
                continue
            end = datetime.fromisoformat(record["ended_at_utc"])
            if end.tzinfo is None:
                continue
        except (OSError, ValueError, KeyError, TypeError):
            continue
        experiment = record.get("experiment_name")
        experiment = experiment if isinstance(experiment, str) else None
        for outcome in record["indicator_set_outcomes"]:
            if not isinstance(outcome, dict):
                continue
            status = outcome.get("status")
            if status == "failed" and record["status"] == "failed":
                identity = outcome.get("prior_publication_id")
            elif status in ("current", "partial"):
                identity = outcome.get("publication_id")
            else:
                continue
            name = outcome.get("set_id")
            if not isinstance(identity, str) or not isinstance(name, str):
                continue
            key = (experiment, name, identity)
            previous = outcomes.get(key)
            # Older histories record timestamps only to the second. In a tie,
            # avoid claiming a failure when a successful reuse is recorded.
            entry = (end, status != "failed")
            if previous is None or entry > previous:
                outcomes[key] = entry
    return outcomes


def _set_group(
    name: str, record: dict, folder: Path, output: Path, latest_failed: bool
) -> dict:
    """Expose the verified named tables and dictionary availability."""
    dictionary = "metrics.csv" if "metrics.csv" in record["files"] else "indicators.csv"
    items = [
        viewer_products.product(
            folder / filename,
            folder,
            output,
            "table",
            "Indicator dictionary and availability"
            if filename == dictionary
            else Path(filename).stem.replace("_", " ").capitalize(),
        )
        | {"subsection": viewer_products.response_topic(Path(filename))}
        for filename in sorted(
            record["files"], key=lambda filename: filename != dictionary
        )
    ]
    summary = f"Publication {record['publication_id'][:12]}"
    try:
        with (folder / dictionary).open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream, strict=True))
        available = sum(row["availability"] == "available" for row in rows)
        summary += f" · {available} of {len(rows)} indicators available"
    except (OSError, ValueError, KeyError, csv.Error):
        summary += " · Availability could not be read"
    group = {"label": name, "summary": summary, "products": items}
    if latest_failed:
        group["latestUpdateFailure"] = (
            "The previous verified publication is still available."
        )
    return group


def _experiment_groups(
    project: Path, output: Path, experiments: list[Path]
) -> list[dict]:
    """Verify publications individually and refresh the eligible detail pages."""
    candidates = []
    identities: Counter = Counter()
    for experiment in experiments:
        try:
            names = annual_viewer.publication_names(experiment)
        except (OSError, ValueError):
            names = []
        if not names:
            continue
        publications = {}
        errors = {}
        try:
            sim = annual_viewer.simulation(experiment)
        except RESULT_ERRORS as error:
            sim = None
            errors = dict.fromkeys(
                names,
                f"Experiment simulation could not be verified. {local_reason(error, project)}",
            )
        if sim is not None:
            publications, errors = annual_viewer.saved_publications(
                experiment, names, sim["simulation_id"]
            )
            for name, (record, _) in publications.items():
                identities[name, record["publication_id"]] += 1
        candidates.append((experiment, names, sim, publications, errors))

    outcomes = _invocation_outcomes(project)
    choices = (
        annual_viewer.projection_choices(project)
        if any(item[3] for item in candidates)
        else []
    )
    groups = []
    for experiment, names, sim, publications, errors in candidates:
        children = []
        for name in names:
            if name in errors:
                children.append(
                    {
                        "label": name,
                        "products": [
                            {
                                "kind": "table",
                                "label": "Published indicator tables",
                                "subsection": "Published indicators",
                                "reason": errors[name],
                            }
                        ],
                    }
                )
                continue
            record, folder = publications[name]
            identity = (name, record["publication_id"])
            matched = [outcomes.get((experiment.name, *identity))]
            if identities[identity] == 1:
                matched.append(outcomes.get((None, *identity)))
            latest = max((item for item in matched if item is not None), default=None)
            children.append(
                _set_group(
                    name, record, folder, output, latest is not None and not latest[1]
                )
            )

        group = {"label": experiment.name, "groups": children}
        if publications:
            link = {"kind": "explorer", "label": "Open annual response explorer"}
            detail = experiment / "results" / DEFAULT_OUTPUT
            try:
                confined(detail, experiment)
                data, surface_errors = annual_viewer.surface_data(
                    experiment, sim, publications, choices
                )
                check_output(detail, project, DETAIL)
                href = relative_href(detail, output)
                write_html(detail, DETAIL, "__VIEWER_DATA__", data)
            except RESULT_ERRORS as error:
                link["reason"] = local_reason(error, project)
            else:
                link["href"] = href
                for child in children:
                    if child["label"] in surface_errors:
                        child["products"].append(
                            {
                                "kind": "explorer",
                                "label": "Annual surface for this set",
                                "reason": surface_errors[child["label"]],
                            }
                        )
            group["products"] = [link]
        groups.append(group)
    return groups


def write_project_viewer(project: Path, output: Path) -> None:
    """Publish a project overview and refresh the available annual explorers."""
    project = project.resolve(strict=True)
    if not project.is_dir():
        raise ValueError(f"Project output directory is not a directory: {project}")
    # Path.is_dir() alone does not establish that the root can be listed.
    next(project.iterdir(), None)
    check_output(output, project, OVERVIEW)
    relative_href(project, output)
    experiments = viewer_products.folders(project / "experiments", project)
    if any(
        output.resolve() == (experiment / "results" / DEFAULT_OUTPUT).resolve()
        for experiment in experiments
    ):
        raise ValueError("Choose a project output different from the experiment viewer")
    sections = {
        "historical-climate": viewer_products.historical(project, output),
        "model-performance": viewer_products.models(project, output),
        "climate-projections": viewer_products.projection_groups(project, output),
        "scenario-sets": viewer_products.scenarios(project, output),
        "experiments": _experiment_groups(project, output, experiments),
    }
    write_html(
        output,
        OVERVIEW,
        "__PROJECT_VIEWER_DATA__",
        {
            "version": 1,
            "project": (
                f"{project.parent.parent.name} · {project.parent.name}"
                if project.name.casefold() == "outputs" and project.parent.parent.name
                else project.name
            ),
            "sections": sections,
        },
    )
