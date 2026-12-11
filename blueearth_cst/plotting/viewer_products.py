"""Discover retained WF0–WF3 products for the project viewer."""

import csv
import math
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

from yaml import YAMLError

from blueearth_cst.climate_analysis.diagnostic_outputs import SOURCE_COMPARISON
from blueearth_cst.climate_analysis.diagnostic_source_summary import (
    DISPLAY_HEADERS,
    FOOTNOTE_COLUMN,
    TABLE_STEM,
)
from blueearth_cst.experiment.collection_index import collection_marker_paths
from blueearth_cst.experiment.collection_method import (
    DELTA_CHANGE,
    STOCHASTIC,
    collection_method,
)
from blueearth_cst.experiment.scenario_collection_v2 import read_collection_v2
from blueearth_cst.plotting.figure_titles import figure_engine_dir
from blueearth_cst.plotting.viewer_io import (
    confined,
    document,
    local_reason,
    relative_href,
)
from blueearth_cst.projections.change_factor_table import TABLE_COLUMNS_ANNUAL
from blueearth_cst.shared import product_record
from blueearth_cst.shared.layout_paths import ANALYSIS_DIR
from blueearth_cst.shared.provenance import file_sha256
from blueearth_cst.shared.response_tables import read_table_record, table_root
from blueearth_cst.shared.workflow_config_snapshot import resolve_file_reference

FIGURES = {".png", ".svg", ".jpg", ".jpeg", ".webp", ".pdf"}
TABLES = {".csv", ".tsv"}
REPORTS = {".md", ".html", ".txt"}
ANNUAL_PROJECTION_SUFFIX = "_change_factors_annual.csv"


_RESPONSE_VARIABLES = {
    "aet": "Actual evapotranspiration",
    "gwr": "Groundwater recharge",
    "pet": "Potential evapotranspiration",
    "precip": "Precipitation",
    "q": "Discharge",
}


def response_topic(path: Path) -> str:
    """Keep each variable's figures and run/group indicator tables together."""
    for token in path.stem.split("_"):
        if token in _RESPONSE_VARIABLES:
            return _RESPONSE_VARIABLES[token]
    return "Indicators and metadata"


def _climate_topic(path: Path) -> str:
    """Group historical products by spatial support and basin diagnostic."""
    if "subbasins" in path.parts:
        for part in path.parts:
            if part.startswith("subbasin_"):
                return "Subbasin " + part.removeprefix("subbasin_")
        suffix = path.stem.rsplit("_", 1)[-1]
        if suffix.startswith("sub") and suffix[3:].isdigit():
            return "Subbasin " + suffix[3:]
        return "Subbasin results"
    if "locations" in path.parts:
        return "Reporting locations"
    if "indices" in path.parts or any(
        term in path.stem
        for term in ("spi", "spell", "drought", "indices", "intensity")
    ):
        return "Extremes and drought"
    return "Basin climate"


def _model_topic(path: Path) -> str:
    """Match hydrologic evaluation figures with their supporting tables."""
    if "budyko" in path.stem:
        return "Water balance"
    return response_topic(path)


def _comparison_topic(path: Path) -> str:
    """Keep the discharge diagnostics for each temporal scale together."""
    if "flow_duration" in path.stem:
        return "Flow duration"
    if "daily" in path.stem:
        return "Daily discharge"
    if "monthly" in path.stem or "seasonal" in path.stem:
        return "Monthly and seasonal discharge"
    return "Coverage and performance"


def _projection_topic(path: Path) -> str:
    """Group projection figures and factor tables by temporal scale."""
    name = path.stem
    if name in {"availability", "composition", "members"} or "coverage" in name:
        return "Ensemble coverage"
    if "variability" in name or name.endswith(("_cv_basin", "_sd_basin")):
        return "Climate variability"
    if (
        name in {"sign_agreement", "changes", "change_summary", "model_changes"}
        or "precip_temp" in name
    ):
        return "Cross-variable changes"
    if "monthly" in name or name.startswith("climatology"):
        return "Monthly climate and changes"
    if "annual" in name or name in {"member_anomalies", "trajectory_range"}:
        return "Annual climate and changes"
    if "seasonal" in name:
        return "Seasonal climate and changes"
    return "Reports and supporting files"


def _scenario_topic(path: Path) -> str:
    """Group retained generator diagnostics by the quantity being assessed."""
    name = path.stem
    if name.startswith("perturbation_"):
        return "Climate perturbations"
    if "correlation" in name:
        return "Correlations"
    if "spell" in name or "wetdry" in name:
        return "Wet and dry spells"
    if "annual" in name:
        return "Annual patterns"
    return "Generator diagnostics"


def annual_projection_table(
    path: Path,
) -> tuple[list[dict], int, set[tuple[str, str]]]:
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
        rows = csv.DictReader(stream, strict=True)
        if len(rows.fieldnames or ()) != len(TABLE_COLUMNS_ANNUAL) or set(
            rows.fieldnames or ()
        ) != set(TABLE_COLUMNS_ANNUAL):
            raise ValueError("Expected an annual change-factor table.")
        for row in rows:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(
                    f"Invalid annual change-factor row at line {rows.line_num}"
                )
            var = row["variable"]
            if row["statistic"] != "mean" or var not in {"precip", "temp"}:
                continue
            key = tuple(row[k] for k in identity)
            if any(not field for field in key):
                raise ValueError(
                    "Incomplete projection model, member or window identity"
                )
            if var in pairs[key]:
                raise ValueError(f"Repeated {var} change for {key}")
            value = None
            if row["status"] == "ok":
                if row["relative_units"] != {"precip": "%", "temp": "degC"}[var]:
                    raise ValueError(f"Unexpected {var} change units for {key}")
                value = float(row["relative_value"])
                if not math.isfinite(value):
                    raise ValueError(f"Non-finite {var} change for {key}")
            pairs[key][var] = value
    points = [
        dict(zip(identity, key, strict=True), **pair)
        for key, pair in sorted(pairs.items())
        if pair.get("temp") is not None and pair.get("precip") is not None
    ]
    windows = {(key[-2], key[-1]) for key in pairs}
    return points, len(pairs) - len(points), windows


def projection_reason(error: BaseException, path: Path, project: Path) -> str:
    """Identify an unavailable projection product by its project-relative path."""
    message = (
        error.strerror if isinstance(error, OSError) else local_reason(error, project)
    )
    return f"{path.relative_to(project).as_posix()}: {message or str(error)}"


def folders(path: Path, root: Path) -> list[Path]:
    """List ordinary result directories without following linked directories."""
    try:
        confined(path, root)
        return sorted(
            child
            for child in path.iterdir()
            if child.is_dir()
            and not (child.is_symlink() or child.is_junction())
            and not child.name.startswith(("_", "."))
        )
    except (OSError, ValueError):
        return []


def _kind(path: Path) -> str | None:
    """Classify supported presentation products by file extension."""
    suffix = path.suffix.lower()
    if suffix in FIGURES:
        return "figure"
    if suffix in TABLES:
        return "table"
    if suffix in REPORTS:
        return "report"
    return None


def _label(path: Path) -> str:
    """Provide a readable filename when the producer has no title."""
    return path.stem.replace("_", " ").replace("-", " ").capitalize()


def product(path: Path, root: Path, output: Path, kind: str, label: str) -> dict:
    """Link an accessible product or report its local failure."""
    item = {"kind": kind, "label": label}
    if kind == "figure" and path.suffix.lower() in FIGURES - {".pdf"}:
        item["preview"] = True
    try:
        confined(path, root)
        if not path.is_file():
            raise ValueError("The saved file is missing.")
        with path.open("rb") as stream:
            if not stream.read(1):
                raise ValueError("The saved file is empty.")
        item["href"] = relative_href(path, output)
    except OSError:
        item["reason"] = "The saved file could not be opened."
    except ValueError as error:
        item["reason"] = str(error)
    return item


def _paths(directory: Path, root: Path) -> list[Path]:
    """Collect presentation candidates without descending into linked directories."""
    try:
        confined(directory, root)
        files = []
        for current, dirs, names in directory.walk():
            dirs[:] = [
                name
                for name in dirs
                if not name.startswith(("_", "."))
                and not (current / name).is_junction()
            ]
            files.extend(current / name for name in names if _kind(Path(name)))
        return sorted(files)
    except (OSError, ValueError):
        return []


def _figure_metadata(path: Path, unit: Path, cache: dict) -> dict:
    """Look up a figure using the owning family's inventory and key convention."""
    metadata = {}
    try:
        engine = figure_engine_dir(path.parent)
    except ValueError:
        return metadata
    plots = next(parent for parent in path.parents if parent.name == "plots")
    while engine.is_relative_to(unit):
        for filename, field in (
            ("figure_titles.json", "title"),
            ("figure_captions.json", "caption"),
        ):
            record = engine / filename
            if record not in cache:
                try:
                    value = document(confined(record, unit)).get("figures", {})
                except (OSError, ValueError):
                    value = {}
                cache[record] = value if isinstance(value, dict) else {}
            for key in (
                path.relative_to(unit).as_posix(),
                path.relative_to(plots).as_posix(),
                path.name,
            ):
                entry = cache[record].get(key)
                if isinstance(entry, dict) and isinstance(entry.get(field), str):
                    metadata.setdefault(field, entry[field])
                    break
        if engine == unit / "_engine/plots":
            break
        engine = engine.parent
    return metadata


def _products(
    paths: list[Path], unit: Path, output: Path, topic_for: Callable[[Path], str]
) -> list[dict]:
    """Build a stable, topic-labelled inventory of saved products."""
    result = []
    cache: dict = {}
    for path in paths:
        kind = _kind(path)
        if kind is None:
            continue
        metadata = _figure_metadata(path, unit, cache) if kind == "figure" else {}
        item = product(path, unit, output, kind, metadata.get("title") or _label(path))
        if metadata.get("caption"):
            item["caption"] = metadata["caption"]
        local_path = (
            path.relative_to(unit) if path.is_relative_to(unit) else Path(path.name)
        )
        item["subsection"] = topic_for(local_path)
        result.append(item)
    return result


def _diagnostics(
    unit: Path, output: Path, topic_for: Callable[[Path], str]
) -> list[dict]:
    """Discover plots and tables owned by one historical output unit."""
    figures = [
        path
        for path in _paths(unit / "plots", unit)
        if path.name not in {"figure_titles.md", "figure_captions.md"}
    ]
    figures.sort(key=lambda path: "_precip_annual_mean_map_basin" not in path.name)
    return _products(figures + _paths(unit / "tables", unit), unit, output, topic_for)


def historical(project: Path, output: Path) -> list[dict]:
    """Browse WF0 diagnostics without treating shared forcing as evidence."""
    units = folders(project / ANALYSIS_DIR, project)
    groups = []
    for unit in sorted(
        units, key=lambda path: (not path.name.startswith("era5_"), path.name)
    ):
        items = _diagnostics(unit, output, _climate_topic)
        for filename, title, topic in (
            (
                "basin_cells.csv",
                "Climate grid cells intersecting the basin",
                "Basin climate",
            ),
            ("dataset_comparison.csv", "Climate source comparison", "Source coverage"),
            ("locations.csv", "Comparison locations", "Reporting locations"),
        ):
            path = unit / filename
            if path.is_file():
                items.append(
                    product(path, unit, output, "table", title) | {"subsection": topic}
                )
        if items:
            label = (
                "Historical source comparison"
                if unit.name == "source_comparison"
                else unit.name
            )
            groups.append({"label": label, "products": items})
    return groups


# The model-building workflow draws these maps from the inputs of its model.
_MODEL_MAP_TOPICS = {"Land cover and vegetation", "Soils"}


def _basin_topic(path: Path) -> str:
    if path.name.startswith("soil_"):
        return "Soils"
    if path.name.startswith(("lai_", "land_cover")):
        return "Land cover and vegetation"
    if path.name in {"subbasins.png", "location_registry.csv"}:
        return "Subbasins and reporting locations"
    return "Terrain and drainage"


def _spatial_products(project: Path, output: Path) -> list[dict]:
    """List the basin's maps, spatial tables and location registry."""
    spatial = project / "data/spatial"
    if spatial not in folders(project / "data", project):
        return []
    plots = [
        path for path in _paths(spatial / "plots", spatial) if _kind(path) == "figure"
    ]
    plots.sort(key=lambda path: path.name != "elevation_basin.png")
    paths = plots + _paths(spatial / "tables", spatial)
    registry = spatial / "location_registry.csv"
    if registry.is_file():
        paths.append(registry)
    return _products(paths, spatial, output, _basin_topic)


def basin_overview(project: Path, output: Path) -> list[dict]:
    """Browse the terrain, subbasins and locations even before a model is built."""
    products = [
        item
        for item in _spatial_products(project, output)
        if item["subsection"] not in _MODEL_MAP_TOPICS
    ]
    return [{"label": "Basin overview", "products": products}] if products else []


def reporting_locations(project: Path) -> list[dict[str, str]]:
    """Read the registry columns that tell a reader where results are reported.

    A registry that cannot be read gives no rows; its file stays in the inventory.
    """
    path = project / "data/spatial/location_registry.csv"
    try:
        with confined(path, project).open(encoding="utf-8-sig", newline="") as stream:
            return [
                {
                    "name": row["station_name"],
                    "id": row["wflow_id"],
                    "subbasin": row["subbasin_id"],
                    "role": row["location_role"].replace("_", " ").capitalize(),
                    "longitude": f"{float(row['snapped_x']):.4f}",
                    "latitude": f"{float(row['snapped_y']):.4f}",
                }
                for row in csv.DictReader(stream, strict=True)
            ]
    except (OSError, ValueError, KeyError, TypeError, AttributeError, csv.Error):
        return []


def climate_sources(project: Path) -> list[dict[str, str]]:
    """Describe the compared historical climate sources, keyed by display header.

    Only a comparison of two or more sources writes the table. A table that cannot
    be read gives no rows; its file stays in the inventory.
    """
    path = project / "data/climate/historical" / SOURCE_COMPARISON / f"{TABLE_STEM}.csv"
    # The readiness columns check the forcing contract, not the sources themselves.
    columns = {**DISPLAY_HEADERS, FOOTNOTE_COLUMN: "Remarks"}
    try:
        with confined(path, project).open(encoding="utf-8-sig", newline="") as stream:
            return [
                {label: row[name] for name, label in columns.items()}
                for row in csv.DictReader(stream, strict=True)
            ]
    except (OSError, ValueError, KeyError, TypeError, AttributeError, csv.Error):
        return []


def response_tables(record_path: Path, run: Path, output: Path) -> list[dict]:
    """Expose the variables in one retained response record, confined to its run."""
    try:
        if table_root(record_path, document(record_path)) != run.resolve():
            raise ValueError("Response tables point outside the selected run.")
        record = read_table_record(record_path)
        return [
            product(
                run / entry["path"], run, output, "table", _RESPONSE_VARIABLES[variable]
            )
            | {
                "subsection": "Simulated time series",
                "caption": f"Units: {entry['units']}",
            }
            for variable, entry in record["variables"].items()
        ]
    except (OSError, ValueError, KeyError, TypeError) as error:
        return [
            {
                "kind": "table",
                "label": "Simulated time series",
                "subsection": "Simulated time series",
                "reason": local_reason(error, run),
            }
        ]


def models(project: Path, output: Path) -> list[dict]:
    """Browse the model's input maps, then its results by model and forcing."""
    maps = [
        item
        for item in _spatial_products(project, output)
        if item["subsection"] in _MODEL_MAP_TOPICS
    ]
    groups = [{"label": "Land cover and soils", "products": maps}] if maps else []
    for model in folders(project / "models/hydrology", project):
        model_groups = []
        for forcing in folders(model / "historical", model):
            topic_for = (
                _comparison_topic
                if forcing.name == "forcing_comparison"
                else _model_topic
            )
            items = _diagnostics(forcing, output, topic_for)
            run = forcing / "run"
            record = run / "_engine/response_tables.json"
            if record.is_file() and record.resolve().is_relative_to(forcing.resolve()):
                items.extend(response_tables(record, run, output))
            if items:
                label = (
                    "Forcing comparison"
                    if forcing.name == "forcing_comparison"
                    else forcing.name
                )
                model_groups.append(
                    {"label": f"{model.name} · {label}", "products": items}
                )
        groups.extend(model_groups)
    return groups


def projection_inventory(unit: Path) -> dict | None:
    """Read a WF2 production record at its owning product boundary."""
    path = unit / product_record.RECORD_DIRECTORY / product_record.RECORD_NAME
    confined(path, unit)
    if path.exists():
        document(path)  # Supply a local schema error for non-object JSON.
    record = product_record.read_record(unit)
    if record is not None and not isinstance(record.get("files"), dict):
        raise ValueError("Invalid projection production inventory.")
    return record


def verify_projection(path: Path, unit: Path, record: dict | None) -> None:
    """Verify an inventoried WF2 file independently of its siblings."""
    confined(path, unit)
    if record is None:
        return
    name = path.relative_to(unit).as_posix()
    entry = record["files"].get(name)
    if not isinstance(entry, dict):
        raise ValueError("The file is missing from the retained inventory.")
    if path.stat().st_size != entry.get("size_bytes") or file_sha256(path) != entry.get(
        "sha256"
    ):
        raise ValueError("File digest differs from the retained inventory.")


def projection_units(project: Path) -> list[Path]:
    """List saved ensemble directories."""
    return folders(project / "data/climate/projections", project)


def _projection_paths(unit: Path, record: dict | None) -> list[Path]:
    """Include both present products and expected inventory entries."""
    roots = ("plots", "summary", "analysis")
    paths = {path for directory in roots for path in _paths(unit / directory, unit)}
    report = unit / "report.md"
    if report.exists():
        paths.add(report)
    if record:
        for name in record["files"]:
            relative = Path(name)
            if (
                not relative.is_absolute()
                and ".." not in relative.parts
                and _kind(relative)
                and (name == "report.md" or relative.parts[0] in roots)
            ):
                paths.add(unit / relative)
    return sorted(paths)


def _projection_periods(unit: Path, record: dict | None) -> str:
    """Describe the distinct effective windows in the verified analysis record."""
    path = unit / "_engine/analysis_record.json"
    try:
        verify_projection(path, unit, record)
        analysis = document(path)
    except (OSError, ValueError):
        return ""
    windows = analysis.get("windows")
    if not isinstance(windows, list):
        return ""
    periods = []
    for window in windows:
        effective = window.get("effective") if isinstance(window, dict) else None
        if not isinstance(effective, dict):
            continue
        reference, future = effective.get("reference"), effective.get("future")
        if all(
            isinstance(period, dict)
            and all(isinstance(period.get(k), str) for k in ("start", "end"))
            for period in (reference, future)
        ):
            periods.append(
                f"{reference['start']}–{reference['end']} → {future['start']}–{future['end']}"
            )
    return " · ".join(dict.fromkeys(periods))


def projection_groups(project: Path, output: Path) -> list[dict]:
    """Link the verified portion of each WF2 ensemble."""
    groups = []
    for unit in projection_units(project):
        try:
            record = projection_inventory(unit)
        except (OSError, ValueError) as error:
            groups.append(
                {
                    "label": unit.name,
                    "products": [
                        {
                            "kind": "report",
                            "label": "Production record",
                            "subsection": "Reports and supporting files",
                            "reason": projection_reason(error, unit, project),
                        }
                    ],
                }
            )
            continue
        paths = _projection_paths(unit, record)
        if not paths:
            continue
        items = _products(paths, unit, output, _projection_topic)
        annual_windows: set[tuple[str, str]] = set()
        for path, item in zip(paths, items, strict=True):
            is_annual = path.parent == unit / "summary" and path.name.endswith(
                ANNUAL_PROJECTION_SUFFIX
            )
            if "href" not in item:
                if is_annual:
                    item["reason"] = (
                        f"{path.relative_to(project).as_posix()}: {item['reason']}"
                    )
                continue
            try:
                verify_projection(path, unit, record)
                if is_annual:
                    _, _, windows = annual_projection_table(path)
                    annual_windows.update(windows)
            except (OSError, ValueError, csv.Error) as error:
                del item["href"]
                item["reason"] = projection_reason(error, path, project)
        group = {"label": unit.name, "products": items}
        summary = _projection_periods(unit, record)
        if not summary:
            summary = " · ".join(
                f"Reference {reference} → Future {future}"
                for reference, future in sorted(annual_windows)
            )
        if record is None:
            summary = " · ".join(
                filter(None, (summary, "Production history unavailable."))
            )
        else:
            generations = record.get("generations")
            latest = (
                generations.get(record.get("latest_invocation_id"))
                if isinstance(generations, dict)
                else None
            )
            if (
                isinstance(latest, dict)
                and latest.get("status") == "failed"
                and any(
                    "href" in item
                    and isinstance(
                        entry := record["files"].get(path.relative_to(unit).as_posix()),
                        dict,
                    )
                    and isinstance(entry.get("producer"), str)
                    and entry["producer"] in generations
                    and entry.get("producer") != record.get("latest_invocation_id")
                    for path, item in zip(paths, items, strict=True)
                )
            ):
                group["latestUpdateFailure"] = (
                    "Earlier verified files are still available."
                )
        if summary:
            group["summary"] = summary
        groups.append(group)
    return groups


def _delta_periods(settings: dict) -> list[str]:
    """Read the retained projection labels independently of the simulation years."""
    windows = settings.get("windows")
    if windows is None:
        future = settings["future_period"]
        return [f"{future['start']}–{future['end']}"]
    return list(
        dict.fromkeys(
            f"{start}–{end}"
            for start, end in (window["future"]["labels"] for window in windows)
        )
    )


def scenarios(project: Path, output: Path) -> list[dict]:
    """Browse scenario collections through their verified ready markers."""
    groups = []
    try:
        confined(project / "scenarios", project)
        confined(project / "scenarios/_engine/collections", project)
    except ValueError:
        return groups
    for path in collection_marker_paths(project):
        label = (
            path.parent.parent.name
            if path.parent.name == "_engine"
            else path.parent.name
        )
        try:
            confined(path, project)
            if path.is_symlink():
                raise ValueError("The collection marker is a symbolic link.")
            document(
                path
            )  # Refuse non-object data before the retained reader dispatches.
            marker = read_collection_v2(path)
            anchors = {"project_root": project, "record_directory": path.parent}
            intent = document(resolve_file_reference(marker["intent"], anchors))
            method = collection_method(marker)
            spec = intent["scenario_spec"]
            window = spec["simulation_window"]
            summary = [method]
            refs = [("scenario_run_lookup", "Scenario run lookup")]
            if method == DELTA_CHANGE:
                periods = _delta_periods(intent["settings"])
                summary.extend(f"Projection period {period}" for period in periods)
                if "factor_lookup" in marker:
                    refs.append(("factor_lookup", "Delta factor lookup"))
            elif method == STOCHASTIC:
                count = spec["n_design_points"]
                summary.append(f"{count} design {'point' if count == 1 else 'points'}")
                refs.append(("perturbation_lookup", "Stochastic perturbation lookup"))
            summary.extend(
                (
                    f"Simulation years {window['start']}–{window['end']}",
                    f"{len(marker['series'])} runs",
                )
            )
            items = [
                product(
                    resolve_file_reference(marker[key], anchors),
                    project,
                    output,
                    "table",
                    title,
                )
                | {"subsection": "Scenario design"}
                for key, title in refs
            ]
        except (OSError, ValueError, KeyError, TypeError, YAMLError) as error:
            groups.append(
                {
                    "label": label,
                    "products": [
                        {
                            "kind": "table",
                            "label": "Scenario run lookup",
                            "subsection": "Scenario design",
                            "reason": local_reason(error, project),
                        }
                    ],
                }
            )
            continue
        for entry in marker.get("provider_products", []):
            path = Path(entry["file"]["path"])
            if _kind(path) == "table":
                path = resolve_file_reference(entry["file"], anchors)
                items.append(
                    product(path, project, output, "table", _label(path))
                    | {"subsection": "Generator dates"}
                )
        for ref in marker.get("diagnostics", []):
            try:
                path = resolve_file_reference(ref, anchors)
            except (OSError, ValueError) as error:
                items.append(
                    {
                        "kind": "report",
                        "label": "Scenario diagnostic",
                        "subsection": "Generator diagnostics",
                        "reason": local_reason(error, project),
                    }
                )
            else:
                items.extend(
                    _products(
                        [path], project / marker["data_root"], output, _scenario_topic
                    )
                )
        groups.append(
            {"label": label, "summary": " · ".join(summary), "products": items}
        )
    register = project / "scenarios/collections.csv"
    if register.is_file():
        groups.append(
            {
                "label": "Collection register",
                "products": [
                    product(register, project, output, "table", "Scenario collections")
                    | {"subsection": "Collection register"}
                ],
            }
        )
    return groups
