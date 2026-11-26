"""Build an offline index of the available results in one CST output directory."""

import csv
import io
from collections import Counter
from datetime import datetime
from itertools import islice
from pathlib import Path
from urllib.parse import unquote

import yaml

from blueearth_cst.experiment.indicator_sets import load_unique_yaml
from blueearth_cst.plotting import annual_viewer, viewer_products
from blueearth_cst.plotting.catalogue_render import render_catalogue
from blueearth_cst.plotting.viewer_io import (
    DEFAULT_OUTPUT,
    check_output,
    confined,
    document,
    local_reason,
    publish_html,
    relative_href,
    write_html,
)
from blueearth_cst.shared.workflow_config_snapshot import resolve_file_reference

OVERVIEW = "project-viewer.html"
DETAIL = "annual-viewer.html"
RESULT_ERRORS = annual_viewer.RESULT_ERRORS


_WORKFLOW_SECTIONS = {
    "analyze_climate": "historical-climate",
    "build_model": "model-performance",
    "analyze_projections": "climate-projections",
    "generate_scenarios": "scenario-sets",
    "simulate_system": "experiments",
}


def _execution_records(project: Path) -> list[dict]:
    """Read real project executions, including parent records with launch failures."""
    records = []
    directory = project / "config/_engine/invocations"
    try:
        confined(directory, project)
    except ValueError:
        return records
    for path in sorted(directory.glob("*.json")):
        try:
            record = document(confined(path, directory))
        except (OSError, ValueError):
            continue
        if (
            record.get("schema_version") == "invocation/1"
            and record.get("mode") == "execute"
        ):
            records.append(record)
    return records


def _timestamp(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        stamp = datetime.fromisoformat(value)
    except ValueError:
        return None
    return stamp if stamp.tzinfo is not None else None


def _execution_status(record: dict, end: datetime | None) -> tuple[str, str]:
    if record.get("status") == "failed":
        return "incomplete", "The latest execution failed."
    if (
        record.get("status") != "succeeded"
        or end is None
        or record.get("exit_code") != 0
    ):
        return "incomplete", "The latest execution has no confirmed successful finish."
    if record.get("targets") != ["all"]:
        return (
            "incomplete",
            "The execution record does not confirm the full workflow target.",
        )
    outcomes = record.get("indicator_set_outcomes", [])
    if record.get("workflow") == "simulate_system" and (
        not isinstance(outcomes, list)
        or any(
            not isinstance(item, dict) or item.get("status") != "current"
            for item in outcomes
        )
    ):
        return (
            "incomplete",
            "The latest execution did not finish every selected indicator set.",
        )
    return (
        "complete",
        "The latest execution finished its configured workflow successfully.",
    )


def _workflow_statuses(records: list[dict], sections: dict) -> dict:
    """Summarise the latest actual attempt for each workflow, including failed launches."""
    latest = {}
    for record in records:
        end = _timestamp(record.get("ended_at_utc"))
        start = _timestamp(record.get("started_at_utc")) or end
        if start is None:
            continue
        name = record.get("workflow")
        if name is None:
            failures = record.get("launch_failures")
            if not isinstance(failures, list):
                continue
            attempts = [
                (
                    failure.get("workflow"),
                    ("incomplete", "The latest execution failed to launch."),
                )
                for failure in failures
                if isinstance(failure, dict)
            ]
        else:
            attempts = [(name, _execution_status(record, end))]
        for workflow, (state, reason) in attempts:
            if not isinstance(workflow, str) or workflow not in _WORKFLOW_SECTIONS:
                continue
            # The newest start owns the status, even if an older run finished later.
            # If timestamps are indistinguishable, avoid an unconfirmed check mark.
            entry = (start, end or start, state == "incomplete", state, reason)
            if workflow not in latest or entry > latest[workflow]:
                latest[workflow] = entry

    statuses = {}
    for workflow, section in _WORKFLOW_SECTIONS.items():
        if workflow in latest:
            state, reason = latest[workflow][-2:]
        elif sections[section]:
            state, reason = (
                "incomplete",
                "Saved results exist, but there is no recorded completion.",
            )
        else:
            state, reason = (
                "not-started",
                "No execution or saved workflow results were found.",
            )
        statuses[section] = {"state": state, "reason": reason}
    return statuses


def _invocation_outcomes(records: list[dict]) -> dict:
    """Index terminal WF4 outcomes by set and the exact retained publication."""
    outcomes = {}
    for record in records:
        try:
            if (
                record.get("workflow") != "simulate_system"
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


def _run_groups(experiment: Path, sim: dict, output: Path) -> list[dict]:
    """Follow the ready simulation's inventory to its per-run response tables."""
    try:
        inventory_path = resolve_file_reference(
            sim["response_inventory"], {"project_root": experiment.parent.parent}
        )
        if inventory_path != experiment / "_engine/response_inventory.json":
            raise ValueError("Response inventory belongs to another experiment.")
        inventory = document(inventory_path)
        if inventory["simulation_id"] != sim["simulation_id"]:
            raise ValueError("Response inventory belongs to another simulation.")
        artifacts = inventory["artifacts"]
        if not isinstance(artifacts, list):
            raise ValueError("Invalid simulation run inventory.")
    except RESULT_ERRORS as error:
        return [
            {
                "label": "Simulation runs",
                "products": [
                    {
                        "kind": "table",
                        "label": "Run time series",
                        "reason": local_reason(error, experiment.parent.parent),
                    }
                ],
            }
        ]
    groups = []
    for artifact in artifacts:
        run_id = "Unknown run"
        try:
            run_id = artifact["run_id"]
            if (
                not isinstance(run_id, str)
                or Path(run_id).name != run_id
                or run_id in {".", "..", ""}
            ):
                raise ValueError("Invalid simulation run name.")
            run = confined(experiment / "simulations" / run_id, experiment)
            record = resolve_file_reference(
                artifact["file"], {"experiment_root": experiment}
            )
            if (
                record
                != experiment / "_engine/simulations" / run_id / "response_tables.json"
            ):
                raise ValueError("Response record belongs to another run.")
            items = viewer_products.response_tables(record, run, output)
        except RESULT_ERRORS as error:
            items = [
                {
                    "kind": "table",
                    "label": "Run time series",
                    "reason": local_reason(error, experiment.parent.parent),
                }
            ]
        groups.append({"label": run_id, "products": items})
    return groups


def _experiment_groups(
    project: Path, output: Path, experiments: list[Path], outcomes: dict
) -> list[dict]:
    """Verify publications individually and refresh the eligible detail pages."""
    candidates = []
    identities: Counter = Counter()
    for experiment in experiments:
        try:
            names = annual_viewer.publication_names(experiment)
        except (OSError, ValueError):
            names = []
        if not names and not (experiment / "_engine/simulation.json").is_file():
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
            link = {"kind": "explorer", "label": "Open response surface explorer"}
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
        if sim is not None:
            group["runs"] = _run_groups(experiment, sim, output)
        if children or group.get("runs"):
            groups.append(group)
    return groups


def _table_previews(groups: list[dict], project: Path, output: Path) -> None:
    """Embed a bounded excerpt of each linked table so it opens offline."""
    for group in groups:
        for item in group.get("products", []):
            if item["kind"] != "table" or "href" not in item:
                continue
            path = confined(output.parent / unquote(item["href"]), project)
            try:
                with path.open("rb") as stream:
                    chunk = stream.read(32769)
                if len(chunk) > 32768:
                    chunk = chunk[:32768].rpartition(b"\n")[0]
                rows = csv.reader(
                    io.StringIO(chunk.decode("utf-8-sig"), newline=""),
                    delimiter="\t" if path.suffix.lower() == ".tsv" else ",",
                    strict=True,
                )
                preview = [
                    [
                        value if len(value) <= 240 else value[:239] + "…"
                        for value in row[:10]
                    ]
                    for row in islice(rows, 6)
                ]
                if preview and preview[0]:
                    item["tablePreview"] = preview
            except (OSError, ValueError, csv.Error):
                continue
        for key in ("groups", "runs"):
            _table_previews(group.get(key, []), project, output)


def read_project_text(path: Path) -> dict[str, str]:
    """Read the optional Overview title and summary from a YAML text file.

    Values are plain text; line breaks and repeated spaces become one space.

    Raises:
        ValueError: The file is not a mapping of only `title` and `summary` to
            nonempty strings.
    """
    try:
        text = load_unique_yaml(path.read_bytes())
    except (yaml.YAMLError, ValueError, TypeError) as error:
        raise ValueError(f"{path}: not valid YAML: {error}") from error
    if not isinstance(text, dict):
        raise ValueError(f"{path}: expected a mapping with title and summary")
    if unknown := set(text) - {"title", "summary"}:
        raise ValueError(
            f"{path}: unknown keys {sorted(map(str, unknown))}; "
            "use only title and summary"
        )
    for key, value in text.items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{path}: {key} must be nonempty text, got {value!r}")
    return {key: " ".join(value.split()) for key, value in text.items()}


def collect_project_results(
    project: Path, output: Path, text: dict[str, str] | None = None
) -> dict:
    """Collect catalogue facts with links relative to the intended HTML output.

    Eligible annual experiment pages are refreshed so their links are usable.
    The document at `output` is written by the caller. `text` holds the case's
    own Overview `title` and `summary`, as returned by `read_project_text`.
    """
    project = project.resolve(strict=True)
    if not project.is_dir():
        raise ValueError(f"Project output directory is not a directory: {project}")
    # Path.is_dir() alone does not establish that the root can be listed.
    next(project.iterdir(), None)
    relative_href(project, output)
    experiments = viewer_products.folders(project / "experiments", project)
    if any(
        output.resolve() == (experiment / "results" / DEFAULT_OUTPUT).resolve()
        for experiment in experiments
    ):
        raise ValueError("Choose a project output different from the experiment viewer")
    records = _execution_records(project)
    sections = {
        "basin-and-locations": viewer_products.basin_overview(project, output),
        "historical-climate": viewer_products.historical(project, output),
        "model-performance": viewer_products.models(project, output),
        "climate-projections": viewer_products.projection_groups(project, output),
        "scenario-sets": viewer_products.scenarios(project, output),
        "experiments": _experiment_groups(
            project, output, experiments, _invocation_outcomes(records)
        ),
    }
    for groups in sections.values():
        _table_previews(groups, project, output)
    return {
        "version": 1,
        "project": (
            f"{project.parent.parent.name} · {project.parent.name}"
            if project.name.casefold() == "outputs" and project.parent.parent.name
            else project.name
        ),
        **(text or {}),
        "locations": viewer_products.reporting_locations(project),
        "climateSources": viewer_products.climate_sources(project),
        "sections": sections,
        "workflowStatuses": _workflow_statuses(records, sections),
    }


def write_project_viewer(
    project: Path, output: Path, text: dict[str, str] | None = None
) -> dict[str, list[dict]]:
    """Publish the overview and return its inventory for optional desktop browsing."""
    check_output(output, project.resolve(strict=True), OVERVIEW)
    data = collect_project_results(project, output, text)
    publish_html(output, render_catalogue(data))
    return data["sections"]
