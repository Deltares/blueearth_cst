"""Reuse extracted climate data from other project folders.

A development convenience: a new trial of a project can take its historical
climate store and its CMIP6 raw slices from a sibling trial that already holds
matching data, instead of reading the catalog sources again. Sources are other
projects' ``project_dir`` folders, named by ``project.reuse_data_from`` and by
the ``CST_REUSE_DATA_FROM`` environment variable that ``run_workflows.py
--reuse-data-from`` sets. They are only ever read.

Matching is strict and fails closed. A historical store is reused only when its
extraction record (:data:`RECORD_RELPATH`, written beside every new extraction)
names the same ``historical-extraction`` method revision, source, forcing
recipe, region geometry and resolved catalog bindings of the sources read, and
its stored time axis covers the requested window. Stores without a current
record, including every ``climate-store-record/2`` store, are never reused. A CMIP6 raw
slice is reused only when its ``cst_raw_digest`` equals the expected one.

Reuse never enters a Snakemake rule's ``params`` or declared outputs, so
setting or clearing a source changes no rerun decision and no run identity.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

#: Environment variable the all-workflow runner sets for ``--reuse-data-from``;
#: ``os.pathsep``-separated project directories.
REUSE_ENV = "CST_REUSE_DATA_FROM"

#: Extraction record beside ``extract_historical.nc``, relative to the store.
RECORD_RELPATH = "_engine/extraction_record.json"

RECORD_SCHEMA = "climate-store-record/3"

#: Record fields that must be equal for a store to be reused. The window is
#: matched against the stored time axis instead. Records of earlier schemas
#: never match: no revision can be assigned to the code that wrote them.
MATCH_FIELDS = (
    "schema",
    "method",
    "clim_source",
    "forcing_required",
    "extraction_fingerprint",
    "bindings",
    "region_geometry_sha256",
)

HISTORICAL_STORE_DIR = Path("data") / "climate" / "historical"


def reuse_sources(config: Mapping[str, Any] | None) -> list[Path]:
    """Project directories to read reusable data from, config first, then env.

    ``project.reuse_data_from`` is a path or a list of paths, already resolved
    by :mod:`blueearth_cst.shared.config_paths`. Duplicates keep their first
    position.
    """
    declared: list[str] = []
    project_cfg = (config or {}).get("project") or {}
    value = project_cfg.get("reuse_data_from")
    if isinstance(value, str):
        declared.append(value)
    elif isinstance(value, Sequence):
        declared.extend(str(item) for item in value)
    env = os.environ.get(REUSE_ENV, "")
    declared.extend(item for item in env.split(os.pathsep) if item.strip())
    sources: list[Path] = []
    for item in declared:
        path = Path(item).expanduser().resolve()
        if path not in sources:
            sources.append(path)
    return sources


def region_geometry_sha256(region) -> str:
    """sha256 of a region's geometry as WKB, in feature order.

    Content, not file bytes: two region files written by different runs or
    catalogs that describe the same polygon match.
    """
    digest = hashlib.sha256()
    for wkb in region.geometry.to_wkb():
        digest.update(wkb)
    return digest.hexdigest()


def extraction_sources(recipe, hydrography: str, *, forcing_required: bool = True):
    """Catalog entries the extraction route for ``recipe`` reads.

    Mirrors the three routes of ``extract_historical_climate``: the recipe
    route (any E-OBS role, or a non-default forcing set), the default
    precipitation-only route (CHIRPS with ERA5 fields lapse-corrected against
    the hydrography DEM and ERA5 orography) and the native single-source route.
    Only these entries can change a stored value, so only they key the record.
    """
    from blueearth_cst.shared.forcing_recipe import normalize_forcing_recipe
    from blueearth_cst.shared.forcing_sources import PRECIP_ONLY_SOURCES

    default = normalize_forcing_recipe(recipe.precip_source)
    changed = forcing_required and (
        recipe.extraction_fingerprint != default.extraction_fingerprint
    )
    if recipe.uses_eobs or changed:
        names = {recipe.precip_source, recipe.temp_pet_source}
        if recipe.pet_mode == "direct":
            names.add(recipe.pet_source)
        if recipe.is_mixed:
            names.add(hydrography)
            if recipe.temp_correction:
                names.add(recipe.orography_source)
        return names
    if recipe.precip_source in PRECIP_ONLY_SOURCES and forcing_required:
        return {recipe.precip_source, "era5", "era5_orography", hydrography}
    return {recipe.precip_source}


def store_record(
    *,
    catalogs,
    clim_source: str,
    forcing_required: bool,
    recipe,
    hydrography: str,
    region,
    starttime: str,
    endtime: str,
    method: Mapping[str, Any],
) -> dict[str, Any] | None:
    """The extraction record of one historical store, or None if unrecordable.

    ``recipe`` is the normalized forcing recipe. ``bindings`` are the entries
    HydroMT selects for the sources the extraction reads, with their effective
    locators (``catalog_identity.bindings_from_catalog_files``), so a changed
    companion, orography or PET entry, or the same YAML under another root,
    prevents reuse. ``method`` is the ``historical-extraction`` method
    revision; code bytes are not recorded. Returns None when a catalog is not
    a readable YAML file, such as a predefined catalog name.
    """
    from blueearth_cst.experiment.catalog_identity import bindings_from_catalog_files

    names = extraction_sources(recipe, hydrography, forcing_required=forcing_required)
    bindings = bindings_from_catalog_files(catalogs, names)
    if bindings is None:
        return None
    return {
        "schema": RECORD_SCHEMA,
        "method": dict(method),
        "clim_source": clim_source,
        "forcing_required": bool(forcing_required),
        "extraction_fingerprint": recipe.extraction_fingerprint,
        "recipe": recipe.to_dict(),
        "hydrography": hydrography,
        "bindings": bindings,
        "region_geometry_sha256": region_geometry_sha256(region),
        "window": {"start": starttime, "end": endtime},
    }


def stored_box(climate_nc: str | os.PathLike) -> list[float]:
    """Cell bounds ``[west, south, east, north]`` of a store's native axes."""
    import hydromt  # noqa: F401 -- registers the raster accessor
    import xarray as xr

    with xr.open_dataset(climate_nc) as ds:
        return [float(value) for value in ds.raster.bounds]


#: A box edge closer than this fraction of a cell to a cell centre makes the
#: cell selection depend on floating-point detail (HydroMT rounds there, to
#: even); such a request is extracted rather than sliced.
_CENTRE_TOLERANCE = 1e-3


def output_cell_slices(dataset, bbox, buffer: int):
    """Row and column slices of ``dataset`` a fresh read of ``bbox`` would keep.

    Mirrors HydroMT's ``clip_bbox(bbox, buffer=buffer)``, which defines a
    store's output cells when it is read from its source: fractional cell
    indices of the box, widened by ``buffer`` cells and rounded. Returns
    ``(rows, columns, None)``, or ``(None, None, reason)`` when the store does
    not hold all those cells or an edge sits on a cell centre.
    """
    import numpy as np

    west, south, east, north = (float(value) for value in bbox)
    cols, rows = ~dataset.raster.transform * (
        np.array([west, east]),
        np.array([south, north]),
    )
    edges = (
        cols.min() - buffer,
        rows.min() - buffer,
        cols.max() + buffer,
        rows.max() + buffer,
    )
    if any(abs(edge - np.floor(edge) - 0.5) < _CENTRE_TOLERANCE for edge in edges):
        return None, None, "a box edge lies on a cell centre"
    c0, r0, c1, r1 = (int(np.round(edge)) for edge in edges)
    width, height = dataset.raster.width, dataset.raster.height
    if c0 < 0 or r0 < 0 or c1 > width or r1 > height:
        return None, None, "does not hold the output cells"
    return slice(r0, r1), slice(c0, c1), None


def write_store_record(store_dir: str | os.PathLike, record: Mapping[str, Any]) -> Path:
    """Write ``record`` atomically under ``store_dir``."""
    path = Path(store_dir) / RECORD_RELPATH
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(tmp, path)
    return path


def _read_record(store_dir: Path) -> dict[str, Any] | None:
    try:
        return json.loads((store_dir / RECORD_RELPATH).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _stored_time_bounds(climate_nc: Path):
    import xarray as xr

    with xr.open_dataset(climate_nc) as ds:
        if "time" not in ds.coords or ds.sizes.get("time", 0) == 0:
            return None
        return pd.Timestamp(ds["time"].values[0]), pd.Timestamp(ds["time"].values[-1])


#: Days between a store's requested start and its first label: 0 for a source
#: labelled at the interval start, 1 for era5's yearly files, which label a day
#: at its end and put 1 January in the previous year's file.
_START_OFFSETS = (pd.Timedelta(0), pd.Timedelta(days=1))


def find_covering_store(
    sources: Sequence[Path],
    record: Mapping[str, Any],
    *,
    starttime: str,
    endtime: str,
    exclude: str | os.PathLike | None = None,
) -> tuple[Path | None, pd.Timestamp | None, list[str]]:
    """First source store whose record matches and whose data covers the window.

    Returns the store directory, the first label to slice from, and one short
    reason per source store considered and rejected. The slice starts where a
    fresh extraction of the request would: the requested start plus the
    store's own offset from its requested start, which is how the source labels
    a window starting on 1 January. A store with any other offset was clipped
    by its source and is not used.
    """
    excluded = Path(exclude).resolve() if exclude is not None else None
    want_start = pd.Timestamp(starttime).normalize()
    want_end = pd.Timestamp(endtime).normalize()
    reasons: list[str] = []
    for source in sources:
        root = source / HISTORICAL_STORE_DIR
        if not root.is_dir():
            reasons.append(f"{source.name}: no historical stores")
            continue
        for store in sorted(path for path in root.iterdir() if path.is_dir()):
            if excluded is not None and store.resolve() == excluded:
                continue
            if not store.name.startswith(f"{record['clim_source']}_"):
                continue
            label = f"{source.parent.name}/{store.name}"
            candidate = _read_record(store)
            if candidate is None:
                reasons.append(f"{label}: no extraction record")
                continue
            differing = [f for f in MATCH_FIELDS if candidate.get(f) != record.get(f)]
            if differing:
                reasons.append(f"{label}: differs in {', '.join(differing)}")
                continue
            climate_nc = store / "extract_historical.nc"
            if not climate_nc.is_file():
                reasons.append(f"{label}: extract missing")
                continue
            bounds = _stored_time_bounds(climate_nc)
            if bounds is None:
                reasons.append(f"{label}: no time axis")
                continue
            have_start, have_end = (bound.normalize() for bound in bounds)
            offset = have_start - pd.Timestamp(candidate["window"]["start"]).normalize()
            if offset not in _START_OFFSETS:
                reasons.append(f"{label}: source starts {have_start.date()}")
                continue
            slice_start = want_start + offset
            if have_start > slice_start or have_end < want_end:
                reasons.append(f"{label}: holds {have_start.date()}..{have_end.date()}")
                continue
            return store, slice_start, reasons
    return None, None, reasons


def project_label(path: str | os.PathLike) -> str:
    """``<trial>/<project_dir>`` for a path under a project's ``data/climate``."""
    parts = Path(path).parts
    for index in range(len(parts) - 2, 0, -1):
        if parts[index] == "data" and parts[index + 1] == "climate":
            return "/".join(parts[max(index - 2, 0) : index])
    return Path(path).name


def raw_slice_candidates(
    sources: Sequence[Path],
    project_dir: str | os.PathLike,
    raw_nc_out: str | os.PathLike,
) -> list[Path]:
    """The same raw-slice path under each source project directory."""
    relative = Path(
        os.path.relpath(Path(raw_nc_out).resolve(), Path(project_dir).resolve())
    )
    if relative.parts and relative.parts[0] == "..":
        return []
    own = Path(raw_nc_out).resolve()
    return [
        candidate
        for candidate in (source / relative for source in sources)
        if candidate.resolve() != own and candidate.is_file()
    ]


def adopt_matching_file(
    candidates: Sequence[Path],
    destination: str | os.PathLike,
    matches: Callable[[Path], bool],
) -> Path | None:
    """Copy the first candidate ``matches`` accepts to ``destination`` atomically."""
    for candidate in candidates:
        if matches(candidate):
            destination = Path(destination)
            destination.parent.mkdir(parents=True, exist_ok=True)
            tmp = destination.with_name(destination.name + ".reuse.tmp")
            shutil.copyfile(candidate, tmp)
            os.replace(tmp, destination)
            return candidate
    return None
