"""Render the offline catalogue from the saved project results inventory."""

import json
import re
from collections.abc import Iterable
from pathlib import Path
from urllib.parse import unquote

from jinja2 import Environment, FileSystemLoader, StrictUndefined

_TEMPLATE_ROOT = Path(__file__).parent
_CHAPTER_KEYS = {
    "id",
    "nav",
    "title",
    "sourceLabel",
    "provides",
    "intro",
    "missing",
    "highlights",
}
# The Overview and Data pages present this section; it has no chapter page.
_BASIN_SECTION = "basin-and-locations"
# The unnumbered landing page, then the numbered Introduction with its nested pages.
# Each id names its template and its address.
_OVERVIEW = {"id": "overview", "nav": "Overview"}
_INTRODUCTION = {
    "id": "introduction",
    "nav": "Introduction",
    "pages": (
        {"id": "data", "nav": "Data"},
        {"id": "workflows", "nav": "Workflows"},
        {"id": "models", "nav": "Models"},
    ),
}
_CHAPTER_FACTS = {
    _BASIN_SECTION: (),
    "historical-climate": ("Climate sources", "Climate window", "Subbasins"),
    "model-performance": ("Hydrological models", "Forcing sets", "Reporting locations"),
    "climate-projections": ("Projection ensembles", "Projection periods"),
    "scenario-sets": ("Scenario sets",),
    "experiments": ("Experiments", "Indicator sets", "Simulation runs"),
}
_OVERVIEW_FACTS = (
    "Climate sources",
    "Climate window",
    "Projection periods",
    "Scenario sets",
    "Simulation runs",
)
_PROJECT_SUMMARY = (
    "This project examines how a water system responds to changes in temperature and "
    "precipitation, from the basin's historical climate to the simulated responses to "
    "the tested climate scenarios."
)
_SOURCE_PERIOD = re.compile(r"_(\d{4})(\d{4})_(\d{4})(\d{4})$")
# Model folder names under models/hydrology, as readers know the models.
_MODEL_NAMES = {"wflow": "Wflow-SBM"}
# A listing fact with a single name reads in the singular.
_SINGULAR = {
    "Climate sources": "Climate source",
    "Hydrological models": "Hydrological model",
    "Forcing sets": "Forcing set",
    "Projection ensembles": "Projection ensemble",
}


def _check_keys(
    item: object, required: set[str], optional: set[str], where: str
) -> None:
    """Refuse a definition that is not an object with exactly the known keys."""
    if not isinstance(item, dict):
        raise ValueError(f"{where}: expected an object")
    if unknown := set(item) - required - optional:
        raise ValueError(f"{where}: unknown keys {sorted(unknown)}")
    if missing := required - set(item):
        raise ValueError(f"{where}: missing keys {sorted(missing)}")


def _check_pattern(item: dict, allowed: set[str], where: str) -> None:
    """Refuse an unusable pattern, or a named group with no defined meaning."""
    try:
        groups = set(re.compile(item["match"]).groupindex)
    except (re.error, TypeError) as error:
        raise ValueError(
            f"{where}: invalid pattern {item['match']!r}: {error}"
        ) from error
    if unknown := groups - allowed:
        raise ValueError(f"{where}: unknown named groups {sorted(unknown)}")
    if "variantLabel" in item and "variant" not in groups:
        raise ValueError(f"{where}: variantLabel needs a 'variant' group in match")


def validate_definitions(definitions: list[dict]) -> list[dict]:
    """Check the curated chapter definitions and return them unchanged.

    Raises:
        ValueError: A key is unknown or missing, or a match pattern is unusable.
    """
    for number, chapter in enumerate(definitions, 1):
        where = f"workflows.json chapter {number}"
        _check_keys(chapter, _CHAPTER_KEYS, {"table"}, where)
        where = f"workflows.json {chapter['id']}"
        for index, highlight in enumerate(chapter["highlights"], 1):
            at = f"{where} highlight {index}"
            _check_keys(highlight, {"title", "match"}, {"variantLabel"}, at)
            _check_pattern(highlight, {"variant"}, at)
        if "table" in chapter:
            _check_keys(chapter["table"], {"title", "match"}, set(), f"{where} table")
            _check_pattern(chapter["table"], set(), f"{where} table")
    return definitions


def _filename(href: str) -> str:
    """Decode the file name of a relative product link."""
    return unquote(href.rsplit("/", 1)[-1])


def _linked(groups: Iterable[dict], kind: str | None = None) -> list[dict]:
    """List the linked products of these groups, optionally of one kind."""
    return [
        item
        for group in groups
        for item in group.get("products", [])
        if item.get("href") and kind in (None, item["kind"])
    ]


def _display_name(label: str) -> str:
    """Shorten a source label by dropping its period suffix."""
    return _SOURCE_PERIOD.sub("", label)


def _model_view_names(labels: list[str]) -> list[str]:
    """Name "<model> · <forcing>" views by forcing alone when one model is shown."""
    parts = [label.partition(" · ") for label in labels]
    models = {model for model, separator, _ in parts if separator}
    names = []
    for label, (model, separator, rest) in zip(labels, parts, strict=True):
        if not separator:
            names.append(label)
        elif len(models) > 1:
            names.append(f"{_MODEL_NAMES.get(model, model)} · {rest}")
        else:
            names.append(rest if rest == "Forcing comparison" else f"Forcing: {rest}")
    return names


def _variant_name(captured: str, item: dict) -> str:
    """Prefer the inventory's own name for a captured subbasin or location."""
    word = rf"(?<!\w){re.escape(captured)}(?!\w)"
    subsection = item.get("subsection", "")
    if re.search(rf"{word}$", subsection):
        return subsection
    prefix, colon, _ = item["label"].partition(":")
    if colon and re.search(word, prefix):
        return prefix
    return captured[:1].upper() + captured[1:]


def _figure(highlight: dict, figures: list[dict]) -> dict | None:
    """Resolve one highlight to its first figure or to all of its variants."""
    pattern = re.compile(highlight["match"])
    variants = []
    for item in figures:
        match = pattern.search(_filename(item["href"]))
        if match is None:
            continue
        variant = {
            key: item[key] for key in ("label", "href", "caption") if key in item
        }
        if captured := match.groupdict().get("variant"):
            variant["name"] = _variant_name(captured, item)
        variants.append(variant)
        if "variant" not in pattern.groupindex:
            break
    if not variants:
        return None
    figure = {"title": highlight["title"], "variants": variants}
    if "variantLabel" in highlight:
        figure["variantLabel"] = highlight["variantLabel"]
    return figure


def _key_table(definition: dict, group: dict) -> dict | None:
    """Find the key table in a group, then in its indicator sets, default first."""
    sets = sorted(group.get("groups", []), key=lambda item: item["label"] != "default")
    for owner in [group, *sets]:
        for item in _linked([owner], "table"):
            if re.search(definition["match"], _filename(item["href"])):
                table = {"title": definition["title"]} | {
                    key: item[key]
                    for key in ("label", "href", "caption", "tablePreview")
                    if key in item
                }
                if owner is not group:
                    # Several sets publish the same file name; keep the set visible.
                    table["label"] = f"{owner['label']} · {item['label']}"
                if failure := owner.get("latestUpdateFailure"):
                    table["notice"] = failure
                return table
    return None


def chapter_views(definition: dict, groups: list[dict]) -> list[dict]:
    """Resolve a chapter's curated figures and key table for each result group.

    Args:
        definition: A validated chapter from `workflows.json`.
        groups: The chapter's top-level inventory groups.

    Returns:
        One view per group with a resolved figure, table or explorer, in
        inventory order.
    """
    labels = [group["label"] for group in groups]
    names = (
        _model_view_names(labels)
        if definition["id"] == "model-performance"
        else [_display_name(label) for label in labels]
    )
    views = []
    for group, name in zip(groups, names, strict=True):
        figures = _linked([group], "figure")
        resolved = [_figure(item, figures) for item in definition["highlights"]]
        view = {
            "key": group["label"],
            "name": name,
            "figures": [figure for figure in resolved if figure],
        }
        if "table" in definition and (table := _key_table(definition["table"], group)):
            view["table"] = table
        if explorers := _linked([group], "explorer"):
            view["explorers"] = [
                {"label": item["label"], "href": item["href"]} for item in explorers
            ]
        if view["figures"] or "table" in view or explorers:
            views.append(view)
    return views


def _named(names: Iterable[str]) -> str:
    """List distinct names in sorted order, preceded by their number when several."""
    unique = sorted(set(names))
    listing = ", ".join(unique)
    return f"{len(unique)} ({listing})" if len(unique) > 1 else listing


def _historical_period(groups: list[dict]) -> str:
    """Describe the shared period, or one per source where they differ."""
    periods = {}
    for group in groups:
        if match := _SOURCE_PERIOD.search(group["label"]):
            start, start_day, end, end_day = match.groups()
            periods[group["label"]] = (
                f"{start}–{end}"
                if (start_day, end_day) == ("0101", "1231")
                else f"{start}-{start_day[:2]}-{start_day[2:]} to "
                f"{end}-{end_day[:2]}-{end_day[2:]}"
            )
    if len(set(periods.values())) == 1:
        return next(iter(periods.values()))
    return "; ".join(
        f"{_display_name(label)} {period}" for label, period in periods.items()
    )


def _facts(sections: dict, labels: Iterable[str]) -> list[dict[str, str]]:
    """Derive the requested facts, leaving out those the inventory cannot support."""
    historical = sections["historical-climate"]
    models = sections["model-performance"]
    projections = sections["climate-projections"]
    experiments = sections["experiments"]
    sets = [child for group in experiments for child in group.get("groups", [])]
    runs = [child for group in experiments for child in group.get("runs", [])]
    # Model labels read "<model> · <forcing>"; the comparison is not a forcing.
    pairs = [
        (model, forcing)
        for model, separator, forcing in (
            group["label"].partition(" · ") for group in models
        )
        if separator
    ]
    subbasins = {
        item["subsection"]
        for item in _linked(historical)
        if re.fullmatch(r"Subbasin \d+", item.get("subsection", ""))
    }
    station = re.compile(r"comparison_discharge_\w+_station([^._]+)\.")
    locations = {
        match[1]
        for item in _linked(models, "figure")
        if (match := station.match(_filename(item["href"])))
    }
    periods = {
        f"{match[1]}–{match[2]}"
        for item in _linked(projections)
        if (match := re.search(r"/period_(\d{4})_(\d{4})/", item["href"]))
    }
    scenario_sets = [
        group
        for group in sections["scenario-sets"]
        if any(item["label"] == "Scenario run lookup" for item in _linked([group]))
    ]
    values = {
        "Subbasins": len(subbasins),
        "Climate sources": _named(
            _display_name(group["label"])
            for group in historical
            if _SOURCE_PERIOD.search(group["label"])
        ),
        "Climate window": _historical_period(historical),
        "Hydrological models": _named(
            _MODEL_NAMES.get(model, model) for model, _ in pairs
        ),
        "Forcing sets": _named(
            forcing for _, forcing in pairs if forcing != "Forcing comparison"
        ),
        "Reporting locations": len(locations),
        "Projection ensembles": _named(
            group["label"] for group in projections if _linked([group])
        ),
        "Projection periods": ", ".join(sorted(periods)),
        "Scenario sets": len(scenario_sets),
        "Experiments": len(experiments),
        "Indicator sets": sum(bool(_linked([child])) for child in sets),
        "Simulation runs": sum(bool(_linked([child])) for child in runs),
    }
    facts = []
    for label in labels:
        if not values[label]:
            continue
        value = str(values[label])
        # A listing of several names starts with their number, "2 (chirps, era5)".
        if label in _SINGULAR and not re.match(r"\d+ \(", value):
            label = _SINGULAR[label]
        facts.append({"label": label, "value": value})
    return facts


def overview_facts(sections: dict) -> list[dict[str, str]]:
    """Summarise the whole project for the landing page."""
    return _facts(sections, _OVERVIEW_FACTS)


def _counts(section: str, groups: list[dict]) -> dict[str, int]:
    """Count linked products once per chapter, including named sets and runs."""
    sets = [child for group in groups for child in group.get("groups", [])]
    runs = [child for group in groups for child in group.get("runs", [])]
    counts = {}
    if section == "climate-projections":
        counts["projection ensemble"] = len(groups)
    elif section == "experiments":
        counts.update(
            {
                "experiment": len(groups),
                "indicator set": len(sets),
                "simulation run": len(runs),
            }
        )
    found: dict[str, set[str]] = {"figure": set(), "table": set()}
    for group in [*groups, *sets, *runs]:
        for item in group.get("products", []):
            if item["kind"] in found and item.get("href"):
                found[item["kind"]].add(item["href"])
    return counts | {kind: len(paths) for kind, paths in found.items()}


def catalogue_chapters(sections: dict, statuses: dict) -> list[dict]:
    """Join shared workflow descriptions and chapter facts in reading order."""
    definitions = validate_definitions(
        json.loads(
            (_TEMPLATE_ROOT / "catalogue/workflows.json").read_text(encoding="utf-8")
        )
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
                "views": chapter_views(definition, groups),
                "facts": _facts(sections, _CHAPTER_FACTS[section]),
            }
        )
    return chapters


def _section_numbers(entries: Iterable[dict], parent: str = "") -> dict[str, str]:
    """Number the contents entries and the pages nested under them, by id."""
    numbers = {}
    for position, entry in enumerate(entries, 1):
        number = f"{parent}.{position}" if parent else str(position)
        numbers[entry["id"]] = number
        numbers |= _section_numbers(entry.get("pages", ()), number)
    return numbers


def render_catalogue(data: dict) -> str:
    """Render the landing page and the chapter pages and embed the result browser."""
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
    chapters = catalogue_chapters(data["sections"], statuses)
    (basin,) = (item for item in chapters if item["id"] == _BASIN_SECTION)
    pages = [item for item in chapters if item is not basin]
    numbered = [_INTRODUCTION, *pages]
    return env.get_template("project-viewer.html").render(
        data=data,
        project_title=data.get("title", data["project"]),
        project_summary=data.get("summary", _PROJECT_SUMMARY),
        chapters=chapters,
        chapter_by_id={chapter["id"]: chapter for chapter in chapters},
        pages=pages,
        contents=[_OVERVIEW, *numbered],
        plain_pages=[_INTRODUCTION, *_INTRODUCTION["pages"]],
        numbers=_section_numbers(numbered),
        basin=basin,
        maps=[figure for view in basin["views"] for figure in view["figures"]],
        locations=data.get("locations", []),
        sources=data.get("climateSources", []),
        views={chapter["id"]: chapter["views"] for chapter in chapters},
        overview_facts=overview_facts(data["sections"]),
        completed=sum(item["state"] == "complete" for item in statuses.values()),
    )
