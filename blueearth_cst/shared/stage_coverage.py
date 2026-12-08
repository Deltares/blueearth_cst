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


def dataset_root(uri: str | os.PathLike) -> tuple[Path, str | None]:
    """The staged dataset a resolved catalog ``uri`` reads, and its kind.

    A templated uri (``CHIRPS_rainfall_{year}.nc``) reads a glob folder.
    """
    parts = Path(uri).parts
    templated = next((i for i, part in enumerate(parts) if "{" in part), None)
    if templated is not None:
        return Path(*parts[:templated]), "netcdf_glob"
    return Path(uri), None


def _shortfall(want: list[str], have: list[str] | None) -> list[list[str]]:
    """Day ranges of ``want`` that ``have`` lacks, as ``[start, end]`` pairs."""
    import pandas as pd

    if have is None:
        return [want]
    day = pd.Timedelta(days=1)
    start, end = pd.Timestamp(want[0]), pd.Timestamp(want[1])
    lo, hi = pd.Timestamp(have[0]), pd.Timestamp(have[1])
    gaps = []
    if start < lo:
        gaps.append([start, min(end, lo - day)])
    if end > hi:
        gaps.append([max(start, hi + day), end])
    return [[_day(a), _day(b)] for a, b in gaps if a <= b]


def _overlap(a: list[str], b: list[str]) -> list[str] | None:
    lo, hi = max(a[0], b[0]), min(a[1], b[1])
    return [lo, hi] if lo <= hi else None


def coverage_deficits(
    record: dict,
    *,
    window: list[str],
    variables: list[str] = (),
    bounds: list[float] | None = None,
) -> list[str]:
    """What a restage would add for this request, named; empty when nothing.

    ``window`` is in the staged files' own day labels and ``variables`` are
    native names. A source that holds less upstream than requested is not a
    deficit: the request is narrowed as before. Dates count only where the
    record knows the upstream extent; cells only outside both the staged grid
    and the bbox staging asked for.
    """
    deficits = []
    staged = record["staged"]
    for name in variables:
        if staged["variables"] and name not in staged["variables"]:
            deficits.append(f"variable {name!r} is not staged")
    upstream = (record.get("upstream") or {}).get("time")
    reachable = _overlap(window, upstream) if upstream else None
    if reachable is not None:
        for name, span in staged["variables"].items():
            if variables and name not in variables:
                continue
            for start, end in _shortfall(reachable, span):
                deficits.append(
                    f"{name} is staged {span[0]}..{span[1]}, upstream holds "
                    f"{start}..{end} of the window"
                )
        for gap in record.get("gaps", []):
            missing = _overlap(reachable, [gap["start"], gap["end"]])
            if missing:
                deficits.append(f"{missing[0]}..{missing[1]}: {gap['reason']}")
    edges, asked = staged.get("cell_edges"), record["requested"]["bbox"]
    if bounds is not None and edges is not None:
        tol = 1e-6
        outside = (
            bounds[0] < edges[0] - tol and bounds[0] < asked[0] - tol,
            bounds[1] < edges[1] - tol and bounds[1] < asked[1] - tol,
            bounds[2] > edges[2] + tol and bounds[2] > asked[2] + tol,
            bounds[3] > edges[3] + tol and bounds[3] > asked[3] + tol,
        )
        if any(outside):
            deficits.append(
                f"cells: the request needs {[round(v, 4) for v in bounds]}, "
                f"staged for {asked}"
            )
    return list(dict.fromkeys(deficits))
