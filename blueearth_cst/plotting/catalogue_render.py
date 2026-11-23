"""Render the offline catalogue from the saved project results inventory."""

import json
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

_TEMPLATE_ROOT = Path(__file__).parent


def _counts(section: str, groups: list[dict]) -> dict[str, int]:
    """Count linked products once per chapter, including named sets and runs."""
    sets = [child for group in groups for child in group.get("groups", [])]
    runs = [child for group in groups for child in group.get("runs", [])]
    counts = {}
    if section == "climate-projections":
        counts["projection ensemble"] = len(groups)
    elif section == "experiments":
        counts.update(
            {"experiment": len(groups), "indicator set": len(sets), "run": len(runs)}
        )
    found: dict[str, set[str]] = {"figure": set(), "table": set()}
    for group in [*groups, *sets, *runs]:
        for item in group.get("products", []):
            if item["kind"] in found and item.get("href"):
                found[item["kind"]].add(item["href"])
    return counts | {kind: len(paths) for kind, paths in found.items()}


def catalogue_chapters(sections: dict, statuses: dict) -> list[dict]:
    """Join shared workflow descriptions and chapter facts in reading order."""
    definitions = json.loads(
        (_TEMPLATE_ROOT / "catalogue/workflows.json").read_text(encoding="utf-8")
    )
    chapters = []
    for definition in definitions:
        section = definition["id"]
        groups = sections[section]
        chapters.append(
            definition
            | {
                "has_results": bool(groups),
                "counts": _counts(section, groups),
                "status": statuses.get(section),
            }
        )
    return chapters


def render_catalogue(data: dict) -> str:
    """Generate the landing page and chapter headers and embed the result browser."""
    env = Environment(
        loader=FileSystemLoader(_TEMPLATE_ROOT),
        autoescape=True,
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
    )
    env.policies["json.dumps_kwargs"] = {
        "allow_nan": False,
        "ensure_ascii": False,
        "separators": (",", ":"),
    }
    statuses = data["workflowStatuses"]
    return env.get_template("project-viewer.html").render(
        data=data,
        chapters=catalogue_chapters(data["sections"], statuses),
        completed=sum(item["state"] == "complete" for item in statuses.values()),
    )
