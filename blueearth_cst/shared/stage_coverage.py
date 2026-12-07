"""Coverage records of staged climate datasets (t069).

``dev/scripts/staging/stage_data.py`` clips upstream datasets onto local disk.
Each staged time-axis dataset (``zarr``, ``netcdf``, ``netcdf_glob``) carries
one source-level record beside its data: what staging was asked for, what the
staged files hold per variable, the staged grid's outer cell edges, the
upstream extent when staging read it, and the years a glob is missing. Readers
compare a request against it and name a source, variable, date or cell deficit
instead of failing later on what the data lacks.

The record is derived from the staged files, never from upstream, so it can be
written for data staged before records existed (``stage_data.py
--record-only``). Staging marks it ``in_progress`` before it changes a
dataset and writes the complete record last, through a temporary file renamed
into place: a reader never takes a dataset under change for a complete one.
A dataset without a record is read as before.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = "stage-coverage/1"
RECORD_NAME = "_coverage.json"
TIME_TYPES = ("zarr", "netcdf", "netcdf_glob")
_YEAR = re.compile(r"(?<!\d)((?:19|20)\d{2})(?!\d)")
_SPATIAL = (("lon", "longitude", "x"), ("lat", "latitude", "y"))


def record_path(dst: str | os.PathLike, kind: str | None = None) -> Path:
    """Where the record of the dataset staged at ``dst`` lives.

    Inside a directory dataset (a zarr store or a glob folder), beside a file.
    """
    dst = Path(dst)
    if kind in ("zarr", "netcdf_glob") or dst.suffix.lower() == ".zarr" or dst.is_dir():
        return dst / RECORD_NAME
    return dst.with_name(dst.name + ".coverage.json")


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    os.replace(temporary, path)


def mark_in_progress(entry: dict, dst: str | os.PathLike) -> None:
    """Mark ``dst`` as under change before staging touches it."""
    _write(
        record_path(dst, entry.get("type")),
        {
            "schema": SCHEMA,
            "state": "in_progress",
            "dataset": entry.get("name"),
            "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
    )


def _day(value) -> str:
    return str(value)[:10]


def _members(entry: dict, dst: Path) -> list[Path]:
    if entry["type"] == "netcdf_glob":
        return sorted(dst.glob(entry.get("pattern", "*.nc")))
    return [dst] if dst.exists() else []


def _open(entry: dict, path: Path):
    import xarray as xr

    if entry["type"] == "zarr":
        return xr.open_zarr(path, consolidated=None)
    return xr.open_dataset(path)


def _cell_edges(ds) -> list[float] | None:
    """``[west, south, east, north]`` outer cell edges of a regular grid."""
    edges = []
    for names in _SPATIAL:
        name = next((n for n in names if n in ds.coords), None)
        if name is None or ds[name].size == 0:
            return None
        values = ds[name].values.astype("float64")
        half = abs(values[1] - values[0]) / 2 if values.size > 1 else 0.0
        edges.append((float(values.min()) - half, float(values.max()) + half))
    (west, east), (south, north) = edges
    return [west, south, east, north]


def coverage_record(
    entry: dict, dst: str | os.PathLike, bbox, upstream: dict | None = None
) -> dict:
    """The complete coverage record of the dataset staged at ``dst``.

    Times are the staged files' own day labels; a reader shifts them by its
    catalog entry's ``unit_add.time``. ``upstream`` is the source's time
    extent as staging read it, ``None`` when unknown.
    """
    dst = Path(dst)
    variables: dict[str, list[str]] = {}
    bounds = None
    years = set()
    members = _members(entry, dst)
    for member in members:
        with _open(entry, member) as ds:
            time = next((d for d in ds.dims if d.lower() in ("time", "t")), None)
            if bounds is None:
                bounds = _cell_edges(ds)
            span = (
                [_day(ds[time].values.min()), _day(ds[time].values.max())]
                if time is not None and ds.sizes.get(time, 0)
                else None
            )
            for name, var in ds.data_vars.items():
                if time is None or time not in var.dims or span is None:
                    continue
                have = variables.get(name)
                variables[name] = (
                    span
                    if have is None
                    else [min(have[0], span[0]), max(have[1], span[1])]
                )
        found = {int(m.group(1)) for m in _YEAR.finditer(member.name)}
        if len(found) == 1:
            years |= found
    gaps = []
    if entry["type"] == "netcdf_glob" and years:
        missing = sorted(set(range(min(years), max(years) + 1)) - years)
        gaps = [
            {
                "start": f"{year}-01-01",
                "end": f"{year}-12-31",
                "reason": "no staged file",
            }
            for year in missing
        ]
    return {
        "schema": SCHEMA,
        "state": "complete",
        "dataset": entry.get("name"),
        "type": entry["type"],
        "written": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "requested": {
            "bbox": [float(v) for v in bbox],
            "time_range": [_day(v) for v in entry["time_range"]]
            if entry.get("time_range")
            else None,
            "variables": list(entry["variables"]) if entry.get("variables") else None,
        },
        "staged": {"cell_edges": bounds, "variables": variables, "files": len(members)},
        "upstream": upstream,
        "gaps": gaps,
    }


def write_record(
    entry: dict, dst: str | os.PathLike, bbox, upstream: dict | None = None
) -> dict:
    """Write the complete record last, replacing any in-progress marker."""
    record = coverage_record(entry, dst, bbox, upstream)
    _write(record_path(dst, entry.get("type")), record)
    return record


def read_record(dst: str | os.PathLike, kind: str | None = None) -> dict | None:
    """The record of the dataset at ``dst``, or ``None`` when there is none."""
    path = record_path(dst, kind)
    if not path.is_file():
        return None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return record if record.get("schema") == SCHEMA else None
