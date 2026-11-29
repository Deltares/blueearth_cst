"""Native GCM cells: the selection a fetch makes, recorded and re-applied.

A raw CMIP6 slice is a box of whole native cells. Its acquisition identity
(``series_identity.raw_digest``) does not name the region it was cut for, so
whether a slice serves a request is decided here instead, on the slice's own
axes: compute the cells the request selects and require the stored cells to
contain them.

The selection is the one a fetch makes. ``fetch_gcm_raw.bbox_index_slice``
(the irregular-grid clip) and :func:`request_selection` share
:func:`ladder_positions` and :func:`index_bounds`: a coordinate's fractional
position in the midpoint-edge ladder, rounded to whole cells after adding the
buffer, exactly as hydromt's ``clip_bbox`` rounds its affine positions.

On stored axes the ladder is the full grid's only where the stored cells'
boundary edges are known. A sub-slice's own ``midpoint_edges`` extrapolates
them, which on a Gaussian axis differs from the full grid's midpoints, so
each fetch records them (:func:`slice_record`):

* irregular reads have the unclipped axis and record its true midpoints;
* regular reads (hydromt's affine clip) record the extrapolated edges, which
  equal the affine ladder only on a uniform axis, so a non-uniform regular
  axis is recorded as not cuttable;
* an axis without a recorded edge on one side can serve requests only from
  its interior cells on that side.

Requests whose buffered position lands within :data:`TIE_TOLERANCE` of a
rounding tie are refused: ``np.round`` rounds half to even, so the cell taken
there depends on the slice's unknown offset in the full grid.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence

import numpy as np

from blueearth_cst.projections.grid_weights import (
    GridGeometryError,
    check_axis,
    midpoint_edges,
)

#: Attribute holding the native-cell record on a raw slice.
CELLS_ATTR = "cst_native_cells"

#: Fraction of a cell around a rounding tie inside which a cut is refused.
TIE_TOLERANCE = 1e-3

#: Relative spacing variation below which a regular axis counts as uniform,
#: so its extrapolated boundary edges equal hydromt's affine ladder.
UNIFORM_TOLERANCE = 1e-6


def ladder_positions(edges, low: float, high: float) -> np.ndarray:
    """Fractional positions of ``low`` and ``high`` in an ordered edge ladder."""
    edges = np.asarray(edges, dtype="float64")
    ladder = np.arange(edges.size, dtype="float64")
    ascending = edges[-1] > edges[0]
    return np.interp(
        [low, high],
        edges if ascending else edges[::-1],
        ladder if ascending else ladder[::-1],
    )


def index_bounds(positions, buffer: int) -> tuple[float, float]:
    """Unrounded first and end positions of the cells ``positions`` select."""
    return float(np.min(positions) - buffer), float(np.max(positions) + buffer)


def axis_record(dim: str, centers, full_centers=None, *, regular: bool = True) -> dict:
    """The record of one stored axis: size, end centres and boundary edges.

    ``full_centers`` is the unclipped axis the cells were taken from, when the
    read had it; the boundary edges are then that axis's midpoints. Without it
    the edges are extrapolated, which is exact only for a uniform axis read
    through hydromt's affine clip (``regular``).
    """
    stored = np.asarray(centers, dtype="float64")
    record = {
        "dim": dim,
        "size": int(stored.size),
        "first": float(stored[0]),
        "last": float(stored[-1]),
        "edges": [None, None],
        "cuttable": False,
    }
    if full_centers is not None:
        full = np.asarray(full_centers, dtype="float64")
        matches = np.flatnonzero(full == stored[0])
        if full.size > 1 and matches.size == 1:
            start = int(matches[0])
            if np.array_equal(full[start : start + stored.size], stored):
                edges = midpoint_edges(full)
                record["edges"] = [
                    float(edges[start]),
                    float(edges[start + stored.size]),
                ]
                record["cuttable"] = True
        return record
    if regular and stored.size > 1:
        steps = np.diff(stored)
        if np.all(
            np.abs(steps - steps.mean()) <= UNIFORM_TOLERANCE * abs(steps.mean())
        ):
            edges = midpoint_edges(stored)
            record["edges"] = [float(edges[0]), float(edges[-1])]
            record["cuttable"] = True
    return record


def slice_record(
    dataset, y_dim: str, x_dim: str, full_axes=None, *, regular: bool = True
) -> dict:
    """Record of a slice's stored cells, keyed ``y`` and ``x``."""
    full_y, full_x = full_axes if full_axes is not None else (None, None)
    return {
        "y": axis_record(y_dim, dataset[y_dim].values, full_y, regular=regular),
        "x": axis_record(x_dim, dataset[x_dim].values, full_x, regular=regular),
    }


def read_record(attrs: Mapping) -> dict | None:
    """The native-cell record stamped on a slice, or None when absent or broken."""
    try:
        record = json.loads(attrs.get(CELLS_ATTR, ""))
    except (TypeError, ValueError):
        return None
    if not isinstance(record, dict) or set(record) != {"y", "x"}:
        return None
    return record


def dump_record(record: Mapping) -> str:
    """Canonical JSON text of a record, as stamped on a slice."""
    return json.dumps(record, sort_keys=True, separators=(",", ":"))


def _stored_axis(dataset, axis: Mapping):
    """The stored centres of ``axis``, or None when the record does not describe them."""
    dim = axis.get("dim")
    if dim not in getattr(dataset, "coords", {}):
        return None
    try:
        centers = check_axis(dataset[dim].values, str(dim))
    except GridGeometryError:
        return None
    if (
        centers.size != axis.get("size")
        or float(centers[0]) != axis.get("first")
        or float(centers[-1]) != axis.get("last")
    ):
        return None
    return centers


def _axis_selection(centers, axis: Mapping, low: float, high: float, buffer: int):
    """Stored-cell slice a request selects along one axis, or None when uncertain."""
    if not axis.get("cuttable"):
        return None
    lower, upper = axis.get("edges") or (None, None)
    edges = np.concatenate(
        (
            [np.nan if lower is None else lower],
            0.5 * (centers[:-1] + centers[1:]),
            [np.nan if upper is None else upper],
        )
    )
    known = np.flatnonzero(np.isfinite(edges))
    if known.size < 2:
        return None
    first_known, last_known = int(known[0]), int(known[-1])
    ladder = edges[first_known : last_known + 1]
    if low < min(ladder[0], ladder[-1]) or high > max(ladder[0], ladder[-1]):
        return None
    start, end = index_bounds(ladder_positions(ladder, low, high) + first_known, buffer)
    for position in (start, end):
        if abs(position - np.floor(position) - 0.5) < TIE_TOLERANCE:
            return None
    first, last = int(np.round(start)), int(np.round(end))
    if first < 0 or last > centers.size or last <= first:
        return None
    return slice(first, last)


def request_selection(
    dataset,
    bbox: Sequence[float],
    buffer: int,
    region_fingerprint: str | None = None,
) -> dict | None:
    """Stored-cell slices per dimension that serve a request, or None.

    A slice stamped for the same region polygon (``cst_region_fingerprint``) and
    buffer serves it whole: its cells are the ones a fresh read selects. Any
    other request is placed on the recorded ladder; it is served when its cells
    lie inside the stored ones and no edge sits at a rounding tie.
    """
    attrs = dataset.attrs
    record = read_record(attrs)
    if record is None:
        return None
    axes = {name: _stored_axis(dataset, record[name]) for name in ("y", "x")}
    if any(centers is None for centers in axes.values()):
        return None
    same_buffer = str(attrs.get("cst_buffer_cells", "")) == str(int(buffer))
    if (
        region_fingerprint
        and same_buffer
        and attrs.get("cst_region_fingerprint") == region_fingerprint
    ):
        return {record[name]["dim"]: slice(0, axes[name].size) for name in ("y", "x")}
    west, south, east, north = (float(value) for value in bbox)
    bounds = {"y": (south, north), "x": (west, east)}
    selection = {}
    for name in ("y", "x"):
        chosen = _axis_selection(axes[name], record[name], *bounds[name], buffer)
        if chosen is None:
            return None
        selection[record[name]["dim"]] = chosen
    return selection


def cut_record(record: Mapping, dataset, selection: Mapping) -> dict:
    """Record of the cells ``selection`` keeps from a slice described by ``record``."""
    cut = {}
    for name in ("y", "x"):
        axis = dict(record[name])
        centers = np.asarray(dataset[axis["dim"]].values, dtype="float64")
        chosen = selection[axis["dim"]]
        first, last = chosen.start, chosen.stop
        lower, upper = axis["edges"]
        kept = centers[first:last]
        axis.update(
            size=int(kept.size),
            first=float(kept[0]),
            last=float(kept[-1]),
            edges=[
                lower
                if first == 0
                else float(0.5 * (centers[first - 1] + centers[first])),
                upper
                if last == centers.size
                else float(0.5 * (centers[last - 1] + centers[last])),
            ],
        )
        cut[name] = axis
    return cut
