"""Find stored climate data that can serve a request instead of a source read.

A historical store job first looks for a store that already holds what it
needs: its own existing store, the project's other stores of the source, and
the stores of sibling trials named by ``project.reuse_data_from`` and the
``CST_REUSE_DATA_FROM`` environment variable that ``run_workflows.py
--reuse-data-from`` sets. Sibling trials are only ever read. CMIP6 raw slices
are served the same way: the fetch job tries its own slice, the project's
slices of the same series in other ensembles, then the sources' slices.

Matching fails closed. A historical store serves a request only when its
extraction record (:data:`RECORD_RELPATH`, written beside every store) names
the same ``historical-extraction`` method revision, source, forcing recipe and
resolved catalog bindings of the sources read; its stored axes hold the
request's output cells (the region box plus the buffer cells, selected as
HydroMT's read would); and its time axis covers the window. The region polygon
is not a key: the job re-stamps region attributes and rewrites the basin mask
from the current polygon. Stores without a current record, including every
``climate-store-record/2`` store, are never reused. A CMIP6 raw slice serves
a request when its ``cst_raw_digest`` (the acquisition identity, without the
polygon) equals the expected one, it passes ``admit_projection_raw`` and its
recorded native cells contain the request's; it is then cut to those cells.

Stores are found by their record, never by folder name: folder names are
readable (``layout_paths.historical_store_key``) and one store occupies each.
A job keeps the store it may replace as hard links under ``_engine/previous/``
until its new record is written (``retain_previous_store``,
``write_store_record``).

Reuse never enters a Snakemake rule's ``params`` or declared outputs, so
setting or clearing a source changes no rerun decision and no run identity.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from blueearth_cst.shared.interval_end import window_stamps
from blueearth_cst.shared.layout_paths import (
    ANALYSIS_DIR,
    LEGACY_SOURCE_FORCING_DIR,
    SOURCE_FORCING_DIR,
)

#: Environment variable the all-workflow runner sets for ``--reuse-data-from``;
#: ``os.pathsep``-separated project directories.
REUSE_ENV = "CST_REUSE_DATA_FROM"

#: Extraction record beside ``extract_historical.nc``, relative to the store.
RECORD_RELPATH = "_engine/extraction_record.json"

RECORD_SCHEMA = "climate-store-record/3"

#: Record fields that must be equal for a store to be reused. The region is
#: not one: a store serves every request whose output cells it holds, and the
#: window is matched against the stored time axis. Records of earlier schemas
#: never match: no revision can be assigned to the code that wrote them.
MATCH_FIELDS = (
    "schema",
    "method",
    "clim_source",
    "forcing_required",
    "extraction_fingerprint",
    "bindings",
    "coordinates",
)

#: Below a project directory: forcing stores and source extracts are kept, and
#: reused, apart. A forcing store also searches its pre-t069 folder.
SOURCE_FORCING_STORE_DIR = Path(SOURCE_FORCING_DIR)
ANALYSIS_STORE_DIR = Path(ANALYSIS_DIR)
_SEARCHED_DIRS = {
    SOURCE_FORCING_STORE_DIR: (
        SOURCE_FORCING_STORE_DIR,
        Path(LEGACY_SOURCE_FORCING_DIR),
    ),
    ANALYSIS_STORE_DIR: (ANALYSIS_STORE_DIR,),
}

LEGACY_RECORD_SCHEMA = "climate-store-record/2"

#: Extraction-code digests (``code``) of ``climate-store-record/2`` stores whose
#: values equal a ``historical-extraction`` revision on the listed native
#: single-source routes. ``a545f352…`` is the import closure of the writer on
#: main ``d2bf5835``, revision 1's code. Revision 2 changed only companion,
#: supplied-PET and averaged-DEM reads, none of which a native route performs,
#: so its native stores hold revision-2 values. No other ``/2`` store is
#: admitted. An entry stops matching by itself once the current revision moves
#: past the one it names.
HISTORICAL_EQUIVALENT_CODES = {
    "a545f352ec82f66749b92c4e961e6646559b94d5a68b6fc83b31c13b95923b41": {
        "revision": 2,
        "native_sources": ("era5", "eobs"),
    },
}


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


def _canonical_sha256(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def legacy_dataset_identity(
    catalogs: str | os.PathLike | Sequence[str | os.PathLike],
    names: Iterable[str],
) -> dict[str, str | None] | None:
    """Root-free YAML identity of catalog entries, as schema-2 records hold it.

    Each entry is hashed as written in its YAML, after later catalogs override
    earlier ones, with the ``meta`` block (and so the root) left out; an alias
    also hashes its target. This is the only catalog identity a
    ``climate-store-record/2`` store carries, so it is what such a store's
    entries can be compared on. Returns None when a catalog is not a readable
    YAML file.
    """
    paths = [catalogs] if isinstance(catalogs, (str, os.PathLike)) else catalogs
    entries: dict[str, Any] = {}
    for item in paths:
        path = Path(item)
        if not path.is_file():
            return None
        document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for key, value in document.items():
            if key != "meta":
                entries[key] = value

    def resolved(name: str, seen: frozenset[str] = frozenset()) -> Any:
        entry = entries.get(name)
        if isinstance(entry, Mapping) and isinstance(entry.get("alias"), str):
            target = entry["alias"]
            if target not in seen:
                return {"entry": entry, "alias": resolved(target, seen | {name})}
        return entry

    identity: dict[str, str | None] = {}
    for name in sorted(set(names)):
        entry = resolved(name)
        identity[name] = None if entry is None else _canonical_sha256(entry)
    return identity


def migrate_legacy_record(
    candidate: Mapping[str, Any],
    record: Mapping[str, Any],
    legacy_identity: Mapping[str, str | None] | None,
) -> tuple[dict[str, Any] | None, str | None]:
    """A candidate's record in the current schema, or None with the reason.

    Current records pass unchanged. A ``climate-store-record/2`` record is
    admitted only through :data:`HISTORICAL_EQUIVALENT_CODES`: its code must be
    listed, the request's route must be a listed native single-source route,
    and the root-free identity it recorded for that source must equal the
    current catalogs' (``legacy_identity``), since a schema-2 record holds no
    resolved bindings. The migrated record then carries the equivalent
    revision and the request's bindings; the other match fields, coverage and
    admission are checked as for any candidate.
    """
    if candidate.get("schema") != LEGACY_RECORD_SCHEMA:
        return dict(candidate), None
    equivalent = HISTORICAL_EQUIVALENT_CODES.get(candidate.get("code"))
    if equivalent is None:
        return None, "schema-2 record of unlisted extraction code"
    sources = set(record["bindings"])
    if record["clim_source"] not in equivalent["native_sources"] or sources != {
        record["clim_source"]
    }:
        return None, "schema-2 record of a route whose values changed"
    recorded = candidate.get("datasets") or {}
    if legacy_identity is None or any(
        recorded.get(name) is None or recorded.get(name) != legacy_identity.get(name)
        for name in sources
    ):
        return None, "schema-2 record of other catalog entries"
    migrated = {
        key: candidate[key]
        for key in (
            "clim_source",
            "forcing_required",
            "extraction_fingerprint",
            "hydrography",
            "region_geometry_sha256",
            "window",
        )
        if key in candidate
    }
    migrated.update(
        schema=RECORD_SCHEMA,
        method={
            "producer": "historical-extraction",
            "revision": equivalent["revision"],
        },
        recipe=record["recipe"],
        bindings=record["bindings"],
    )
    return migrated, None


def extraction_sources(recipe, hydrography: str, *, forcing_required: bool = True):
    """Catalog entries the extraction route for ``recipe`` reads.

    Mirrors the three routes of ``extract_historical_climate``: the recipe
    route (any E-OBS role, or a non-default forcing set), the default
    precipitation-only route (CHIRPS with ERA5 fields lapse-corrected against
    the hydrography DEM and ERA5 orography) and the native single-source route.
    Only these entries can change a stored value, so only they key the record.
    """
    from blueearth_cst.shared.forcing_recipe import is_default_extraction
    from blueearth_cst.shared.forcing_sources import PRECIP_ONLY_SOURCES

    changed = forcing_required and not is_default_extraction(recipe)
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
    native_coordinates: bool = False,
) -> dict[str, Any] | None:
    """The extraction record of one historical store, or None if unrecordable.

    ``recipe`` is the normalized forcing recipe. ``bindings`` are the entries
    HydroMT selects for the sources the extraction reads, with their effective
    locators (``catalog_identity.bindings_from_catalog_files``), so a changed
    companion, orography or PET entry, or the same YAML under another root,
    prevents reuse. ``method`` is the ``historical-extraction`` method
    revision; code bytes are not recorded. A source extract that keeps the
    source's coordinate precision records ``coordinates: native`` (t069), so an
    earlier ``float32`` extract never serves it. Returns None when a catalog is
    not a readable YAML file, such as a predefined catalog name.
    """
    from blueearth_cst.experiment.catalog_identity import bindings_from_catalog_files
    from blueearth_cst.shared.forcing_sources import is_catalog_source

    names = extraction_sources(recipe, hydrography, forcing_required=forcing_required)
    bindings = bindings_from_catalog_files(catalogs, names)
    if bindings is None:
        return None
    external_names = sorted(
        name
        for name in {recipe.precip_source, recipe.temp_pet_source, recipe.pet_source}
        if name is not None and bindings.get(name) and is_catalog_source(name)
    )
    for name in external_names:
        # A file edited in place can invalidate reuse through any weather role.
        binding = bindings[name]
        binding["external_files"] = catalog_file_signature(binding["uri"])
    external = (
        {"external": {"catalog_sources": external_names}} if external_names else {}
    )
    return {
        **external,
        **({"coordinates": "native"} if native_coordinates else {}),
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


def catalog_file_signature(uri: str) -> list[dict[str, Any]]:
    """Size and modification time of each file a catalog ``uri`` names.

    HydroMT placeholders (``{year}``, ``{variable}``) and glob characters
    expand to every matching file. A signature, not a content hash: a project
    catalog entry may name a large archive, and a copy elsewhere is simply
    not reused.
    """
    import glob
    import re

    pattern = re.sub(r"\{[^}]*\}", "*", uri)
    files = sorted(Path(path) for path in glob.glob(pattern, recursive=True))
    return [
        {
            "path": path.as_posix(),
            "size_bytes": path.stat().st_size,
            "mtime_ns": path.stat().st_mtime_ns,
        }
        for path in files
        if path.is_file()
    ]


#: ``method`` of a store sliced from a prepared store of unknown lineage. It
#: never equals a ``historical-extraction`` revision, so no toolbox request,
#: in this project or a sibling, ever matches such a store.
EXTERNAL_METHOD = {"producer": "external", "lineage": "unknown"}


def external_store_record(
    *,
    prepared_store_dir: str | os.PathLike,
    clim_source: str,
    forcing_required: bool,
    recipe,
    hydrography: str,
    region,
    starttime: str,
    endtime: str,
) -> dict[str, Any]:
    """The record of a store admitted from ``climate.forcings.<name>.prepared_store_dir``.

    The prepared files' content digests are provenance and an integrity
    record; they never decide admission, which is by contract only.
    """
    from blueearth_cst.shared.provenance import file_sha256

    prepared = Path(prepared_store_dir)
    orography = prepared / "orography.nc"
    return {
        "schema": RECORD_SCHEMA,
        "method": dict(EXTERNAL_METHOD),
        "clim_source": clim_source,
        "forcing_required": bool(forcing_required),
        "extraction_fingerprint": recipe.extraction_fingerprint,
        "recipe": recipe.to_dict(),
        "hydrography": hydrography,
        "bindings": {},
        "external": {
            "prepared_store_dir": prepared.as_posix(),
            "climate_sha256": file_sha256(prepared / "extract_historical.nc"),
            "orography_sha256": (
                file_sha256(orography) if orography.is_file() else None
            ),
        },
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


#: Hard links of the store a job may replace, beside the stores but under
#: ``_engine/``, so no lookup, pruner or tree inventory finds them as a store.
PREVIOUS_DIR = Path("_engine") / "previous"

#: The files a store job writes: its declared outputs and its record.
_STORE_FILES = (
    "extract_historical.nc",
    "basin_cells.csv",
    "orography.nc",
    RECORD_RELPATH,
)

#: ``(store, record text)`` of the other store this job's slice was cut from;
#: ``write_store_record`` checks it is unchanged. One store job per process.
_SERVED: list[tuple[Path, str | None]] = []


def write_store_record(store_dir: str | os.PathLike, record: Mapping[str, Any]) -> Path:
    """Write ``record`` atomically under ``store_dir`` and settle the folder.

    The store job's last step, after its files are complete and admitted.
    Refuses (ValueError, before writing) when the other store the slice was
    cut from changed while it was read: its record is removed before its
    files are replaced and written after them, so a changed record means the
    slice may mix two stores. Then drops the previous store the job kept
    (``retain_previous_store``), logging one row when the new store replaced
    a different one, and removes this forcing set's legacy digest-named folder.
    """
    store = Path(store_dir)
    for served, text in _SERVED:
        if served.resolve() != store.resolve() and _record_text(served) != text:
            raise ValueError(
                f"{project_label(served)}/{served.name} changed while it was "
                "read; rerun to slice the replacement"
            )
    _SERVED.clear()
    path = store / RECORD_RELPATH
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(tmp, path)
    _settle_store_folder(store, record)
    return path


def _record_text(store_dir: Path) -> str | None:
    try:
        return (store_dir / RECORD_RELPATH).read_text(encoding="utf-8")
    except OSError:
        return None


def _read_record(store_dir: Path) -> dict[str, Any] | None:
    try:
        return json.loads((store_dir / RECORD_RELPATH).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _log(message: str, level: str = "INFO") -> None:
    from blueearth_cst.shared.snake_utils import log_row

    log_row(message, module="extract", level=level)


def _is_complete(store: Path) -> bool:
    """Whether ``store`` holds its data, its mask and a readable record."""
    return (
        (store / "extract_historical.nc").is_file()
        and (store / "basin_cells.csv").is_file()
        and _read_record(store) is not None
    )


def retain_previous_store(store_dir: str | os.PathLike) -> None:
    """Keep the store a job may replace recoverable if the job fails.

    Snakemake removes a failed job's existing outputs, so the store at a
    readable name would be lost with a failed replacement. At the job's start
    its files are hard-linked under ``_engine/previous/<name>/`` (no data is
    copied); ``write_store_record`` drops the links once the new store is
    complete. A kept store from a failed run is restored first when the
    readable store is missing or incomplete and the kept one is complete with
    a readable record, and dropped otherwise. When a link fails (another
    volume, FAT, permissions) the store is left unprotected and one row says
    so. Prepared stores are re-sliced from ``prepared_store_dir`` instead.
    """
    own = Path(store_dir)
    previous = own.parent / PREVIOUS_DIR / own.name
    if previous.is_dir():
        if not _is_complete(own) and _is_complete(previous):
            for relative in _STORE_FILES:
                kept = previous / relative
                if kept.is_file():
                    (own / relative).parent.mkdir(parents=True, exist_ok=True)
                    os.replace(kept, own / relative)
            _log(f"Restored the {own.name} store a failed run had replaced")
        shutil.rmtree(previous)
    if not _is_complete(own):
        return
    try:
        for relative in _STORE_FILES:
            if (own / relative).is_file():
                (previous / relative).parent.mkdir(parents=True, exist_ok=True)
                os.link(own / relative, previous / relative)
    except OSError as error:
        shutil.rmtree(previous, ignore_errors=True)
        _log(
            f"The {own.name} store is not protected against a failed "
            f"replacement: hard links are unavailable ({error.strerror or error})",
            level="WARNING",
        )


def _settle_store_folder(store: Path, record: Mapping[str, Any]) -> None:
    """Leave one store under this name and none under its legacy name."""
    previous = store.parent / PREVIOUS_DIR / store.name
    if previous.is_dir():
        old = _read_record(previous)
        differing = [
            field
            for field in (*MATCH_FIELDS, "window", "box", "external")
            if old is not None and old.get(field) != record.get(field)
        ]
        if differing:
            _log(
                f"Replaced the previous {store.name} store "
                f"(it differed in {', '.join(differing)})"
            )
        shutil.rmtree(previous)
    legacy = _legacy_store(store, record)
    if legacy is not None:
        shutil.rmtree(legacy)
        _log(f"Removed {legacy.name}: the same forcing set's store is {store.name}")


def _legacy_store(store: Path, record: Mapping[str, Any]) -> Path | None:
    """This store's folder under the digest-named key used before t055.

    The name ``<source>_<window>_<fingerprint[:12]>[_external]`` is rebuilt
    from the record, never parsed from a folder; it is returned only when its
    own record names the same source, contract, extraction and external
    supply, so it held the same forcing set's data.
    """
    source = record.get("clim_source")
    fingerprint = record.get("extraction_fingerprint")
    window = record.get("window") or {}
    if not (
        isinstance(source, str)
        and isinstance(fingerprint, str)
        and isinstance(window.get("start"), str)
        and isinstance(window.get("end"), str)
    ):
        return None
    external = bool((record.get("external") or {}).get("prepared_store_dir"))
    slug = "_".join(window[key][:10].replace("-", "") for key in ("start", "end"))
    name = f"{source}_{slug}_{fingerprint[:12]}" + ("_external" if external else "")
    legacy = store.parent / name
    if name == store.name or legacy.is_symlink() or not legacy.is_dir():
        return None
    old = _read_record(legacy)
    if old is None or any(
        old.get(field) != record.get(field)
        for field in ("clim_source", "forcing_required", "extraction_fingerprint")
    ):
        return None
    if bool((old.get("external") or {}).get("prepared_store_dir")) != external:
        return None
    return legacy


def candidate_stores(
    store_dir: str | os.PathLike, sources: Sequence[Path], clim_source: str
) -> list[Path]:
    """Stores that might serve a request, in the order they are tried.

    The job's own store first (Snakemake keeps it, as its outputs are flagged
    ``update()``), then this project's other stores of the source (other
    windows or forcing sets), then those of each reuse source. Only the job's
    own kind is searched (forcing store or source extract), here and in the
    reuse sources, so an analysis extract never slices a forcing store and the
    reverse. A forcing store also searches the pre-t069 folder
    ``data/climate/historical/``, so a retained project's store is sliced into
    the new folder rather than read from source again. Stores are recognized by their record's ``clim_source``, never by
    folder name;
    ``_engine/`` and other folders without a store record are skipped. Called
    at the job's start, it first keeps the own store recoverable
    (``retain_previous_store``).
    """
    own = Path(store_dir).resolve()
    _SERVED.clear()
    retain_previous_store(own)
    found = [own] if (own / "extract_historical.nc").is_file() else []
    kind = next(
        (
            rel
            for rel in _SEARCHED_DIRS
            if own.parent.as_posix().endswith(rel.as_posix())
        ),
        None,
    )
    if kind is None:
        searched = (own.parent,)
    else:
        project = own.parents[len(kind.parts)]
        searched = (
            own.parent,
            *(project / rel for rel in _SEARCHED_DIRS[kind][1:]),
            *(Path(s) / rel for s in sources for rel in _SEARCHED_DIRS[kind]),
        )
    for root in searched:
        if not root.is_dir():
            continue
        for path in sorted(root.iterdir()):
            resolved = path.resolve()
            if (
                path.is_dir()
                and not path.name.startswith(("_", "."))
                and resolved != own
                and resolved not in found
                and _record_source(path) == clim_source
            ):
                found.append(resolved)
    return found


def _record_source(store: Path) -> str | None:
    """The ``clim_source`` a store's record names."""
    record = _read_record(store)
    if record is None:
        return None
    source = record.get("clim_source")
    return source if isinstance(source, str) else None


def covering_stores(
    candidates: Sequence[Path],
    record: Mapping[str, Any],
    *,
    bbox,
    buffer: int,
    starttime: str,
    endtime: str,
    reasons: list[str],
    needs_sidecar: bool = False,
    legacy_identity: Mapping[str, str | None] | None = None,
):
    """Yield ``(store, slice_start, cells, slice_end)`` per serving candidate.

    A candidate serves when its record matches on :data:`MATCH_FIELDS`, its
    stored axes hold the request's output cells (``output_cell_slices``) and
    its time axis covers the window. Windows are calendar days and stores hold
    ``interval_end`` stamps, so the slice runs from the stamp of the request's
    first day to the stamp of its last (``interval_end.window_stamps``), as a
    fresh extraction reads it. A store whose first stamp is not that of its own
    window's first day was clipped by its source: it serves a request that
    starts by that stamp, from that stamp, as a fresh extraction would read
    it, and no other. One short
    reason per rejected candidate is appended to ``reasons``.

    A store stamped with the request's own region box holds exactly the
    request's output cells, so all of them are kept without recomputing the
    selection (box edges on cell centres are common: region bounds lie on the
    hydrography grid). A store recorded for the request's own window holds
    what a fresh extraction would deliver, including a source's shorter
    coverage, so its whole time axis is kept. Schema-2 records are migrated
    first (``migrate_legacy_record``, given the current catalogs'
    ``legacy_identity``).
    """
    import xarray as xr

    slice_start, slice_end = window_stamps(starttime, endtime)
    for store in candidates:
        label = f"{project_label(store)}/{store.name}"
        text = _record_text(store)
        try:
            candidate = json.loads(text) if text is not None else None
        except ValueError:
            candidate = None
        if candidate is None:
            reasons.append(f"{label}: no extraction record")
            continue
        candidate, reason = migrate_legacy_record(candidate, record, legacy_identity)
        if candidate is None:
            reasons.append(f"{label}: {reason}")
            continue
        differing = [f for f in MATCH_FIELDS if candidate.get(f) != record.get(f)]
        if differing:
            reasons.append(f"{label}: differs in {', '.join(differing)}")
            continue
        climate_nc = store / "extract_historical.nc"
        if not climate_nc.is_file():
            reasons.append(f"{label}: extract missing")
            continue
        if needs_sidecar and not (store / "orography.nc").is_file():
            reasons.append(f"{label}: lacks orography.nc")
            continue
        with xr.open_dataset(climate_nc) as stored:
            stamped = [float(value) for value in stored.attrs.get("region_bbox", [])]
            if stamped == [float(value) for value in bbox]:
                rows, columns, reason = (
                    slice(0, stored.raster.height),
                    slice(0, stored.raster.width),
                    None,
                )
            else:
                rows, columns, reason = output_cell_slices(stored, bbox, buffer)
            times = pd.DatetimeIndex(stored["time"].values)
        if reason is not None:
            reasons.append(f"{label}: {reason}")
            continue
        if times.empty:
            reasons.append(f"{label}: no time axis")
            continue
        have_start, have_end = times[0].normalize(), times[-1].normalize()
        if candidate["window"] == record["window"]:
            # `write_store_record` checks the served store's record is unchanged.
            _SERVED[:] = [(store, text)]
            yield store, have_start, (rows, columns), have_end
            continue
        own_start, _ = window_stamps(
            candidate["window"]["start"], candidate["window"]["end"]
        )
        start = slice_start
        if have_start != own_start:
            # The source began after the store's own window did. With the same
            # bindings, the same files hold no earlier day, so a request that
            # also starts by then is read from that first stamp (t069).
            if not own_start < have_start or slice_start > have_start:
                reasons.append(f"{label}: source starts {have_start.date()}")
                continue
            start = have_start
        if have_start > start or have_end < slice_end:
            reasons.append(f"{label}: holds {have_start.date()}..{have_end.date()}")
            continue
        _SERVED[:] = [(store, text)]
        yield store, start, (rows, columns), slice_end
    # Exhausted: no candidate served, so the job extracts.
    _SERVED.clear()


def project_label(path: str | os.PathLike) -> str:
    """``<trial>/<project_dir>`` for a path under a project's store folders.

    Stores lie under ``data/climate/`` or, for forcing stores since t069,
    ``models/hydrology/``.
    """
    parts = Path(path).parts
    for index in range(len(parts) - 2, 0, -1):
        if (parts[index], parts[index + 1]) in (
            ("data", "climate"),
            ("models", "hydrology"),
        ):
            return "/".join(parts[max(index - 2, 0) : index])
    return Path(path).name


#: Where WF2 keeps each ensemble's raw slices, below a project directory.
PROJECTION_DIR = Path("data") / "climate" / "projections"
#: The same folders in a staged-sources tree, such as a case's
#: ``shared/sources/``, where ``stage_cmip6.py`` slices are kept (t069).
STAGED_PROJECTION_DIR = Path("climate") / "projections"


def raw_slice_candidates(
    sources: Sequence[Path],
    project_dir: str | os.PathLike,
    raw_nc_out: str | os.PathLike,
) -> list[Path]:
    """Other raw slices that might serve ``raw_nc_out``, in the order tried.

    The project's own slices of the same name in other ensembles come first,
    then each source project's: its slice at the same relative path, then its
    other ensembles'. A source may also be a staged-sources root holding
    ``climate/projections/<ensemble>/raw/`` without the ``data/`` level, as
    ``stage_cmip6.py`` slices are kept. The slice's name is its series key, so only a slice of
    the same model, experiment and member is listed; identity, admission and
    containment decide (``fetch_gcm_raw.fetch_raw_slice``).
    """
    raw = Path(raw_nc_out).resolve()
    project = Path(project_dir).resolve()
    relative = Path(os.path.relpath(raw, project))
    if relative.parts and relative.parts[0] == "..":
        return []
    seen = {raw}
    found = []
    for root in (project, *sources):
        same = Path(root) / relative
        others = sorted((Path(root) / PROJECTION_DIR).glob(f"*/raw/{raw.name}"))
        staged = (
            sorted((Path(root) / STAGED_PROJECTION_DIR).glob(f"*/raw/{raw.name}"))
            if root is not project
            else []
        )
        for candidate in (same, *others, *staged):
            resolved = candidate.resolve()
            if resolved not in seen and candidate.is_file():
                seen.add(resolved)
                found.append(candidate)
    return found
