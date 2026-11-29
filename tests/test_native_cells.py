"""Native-cell records, containment and the CMIP6 raw-slice admission contract.

The oracle for containment is the fetch's own selection on the FULL axis
(``fetch_gcm_raw.bbox_index_slice``, pinned against hydromt's ``clip_bbox`` in
``test_fetch_gcm_raw.py``): a request served from a stored slice must take
exactly the cells a fresh fetch of the full grid takes, or be refused.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from blueearth_cst.projections import native_cells
from blueearth_cst.projections.fetch_gcm_raw import bbox_index_slice
from blueearth_cst.shared.data_admission import admit_projection_raw

#: Non-uniform latitudes (N->S) whose spacing grows 3 % per cell, as a
#: Gaussian axis's does towards the poles: far above hydromt's 5e-4 regularity
#: tolerance, and enough that a stored slice's extrapolated boundary edges
#: (~0.03 deg off) select other cells than the full grid's midpoints.
GAUSSIAN = 13.0 - np.concatenate(([0.0], np.cumsum(1.9 * 1.03 ** np.arange(13))))
LON = np.arange(0.0, 30.0, 1.875)


def _slice(lat_full, lon_full, bbox, buffer, *, irregular, fp="stored"):
    """A stored slice as the fetch writes it, plus the full-grid selection."""
    west, south, east, north = bbox
    ys = bbox_index_slice(lat_full, south, north, buffer, "latitude")
    xs = bbox_index_slice(lon_full, west, east, buffer, "longitude")
    lat, lon = lat_full[ys], lon_full[xs]
    times = pd.date_range("2015-01-16", periods=4, freq="MS")
    values = np.arange(times.size * lat.size * lon.size, dtype="float32")
    ds = xr.Dataset(
        {
            "precip": (
                ("time", "lat", "lon"),
                values.reshape(times.size, lat.size, lon.size),
            ),
            "temp": (
                ("time", "lat", "lon"),
                np.full((times.size, lat.size, lon.size), 20.0),
            ),
        },
        coords={"time": times, "lat": lat, "lon": lon},
        attrs={
            "cst_calendar": "noleap",
            "cst_acquisition_window": "2015-01-01 / 2100-12-31",
            "cst_region_fingerprint": fp,
            "cst_buffer_cells": buffer,
        },
    )
    ds["precip"].attrs["units"] = "mm/day"
    ds["temp"].attrs["units"] = "degC"
    full = (lat_full, lon_full) if irregular else None
    record = native_cells.slice_record(ds, "lat", "lon", full, regular=not irregular)
    ds.attrs[native_cells.CELLS_ATTR] = native_cells.dump_record(record)
    return ds, (ys, xs)


def _fresh(lat_full, lon_full, bbox, buffer):
    west, south, east, north = bbox
    return (
        lat_full[bbox_index_slice(lat_full, south, north, buffer, "latitude")],
        lon_full[bbox_index_slice(lon_full, west, east, buffer, "longitude")],
    )


STORED = (4.0, -5.0, 16.0, 9.0)


@pytest.mark.parametrize("buffer", [0, 1])
@pytest.mark.parametrize(
    "request_bbox",
    [
        (5.0, -4.0, 12.0, 8.0),  # shrunk, edges inside the stored boundary cells
        (9.3, 0.1, 9.9, 0.8),  # a small basin in the middle
        (6.2, -3.1, 13.7, 7.3),  # edges near the outermost stored cells
    ],
)
def test_a_gaussian_request_inside_the_stored_cells_takes_the_fresh_cells(
    request_bbox, buffer
):
    """The Gaussian fixture: true boundary midpoints make the cut exact.

    The stored slice's own `midpoint_edges` would extrapolate its boundary
    edges, which on this axis differ from the full grid's midpoints; the
    recorded edges are the full grid's, so a served request takes exactly the
    cells a fresh full-grid fetch takes.
    """
    stored, _ = _slice(GAUSSIAN, LON, STORED, 1, irregular=True)
    selection = native_cells.request_selection(stored, request_bbox, buffer, "other")
    lat, lon = _fresh(GAUSSIAN, LON, request_bbox, buffer)
    if not (lat.size and lon.size):
        # A fresh read selects nothing (and refuses); so does the stored slice.
        assert selection is None
        return
    assert selection is not None, request_bbox
    cut = stored.isel(selection)
    assert np.array_equal(cut["lat"].values, lat)
    assert np.array_equal(cut["lon"].values, lon)


@pytest.mark.parametrize("irregular", [True, False])
def test_every_served_request_takes_the_fresh_cells(irregular):
    """Property over random boxes: served implies equal to a fresh full-grid read.

    Refusal is always allowed (it re-fetches); a served request that differs
    from the fresh selection would be a silent wrong-cells bug.
    """
    lat_full = GAUSSIAN if irregular else np.arange(30.0, -30.1, -2.5)
    stored, _ = _slice(lat_full, LON, STORED, 1, irregular=irregular)
    rng = np.random.default_rng(44)
    served = 0
    for _ in range(400):
        west, east = np.sort(rng.uniform(3.0, 17.0, 2))
        south, north = np.sort(rng.uniform(-6.0, 10.0, 2))
        buffer = int(rng.integers(0, 2))
        selection = native_cells.request_selection(
            stored, (west, south, east, north), buffer, "other"
        )
        if selection is None:
            continue
        served += 1
        cut = stored.isel(selection)
        lat, lon = _fresh(lat_full, LON, (west, south, east, north), buffer)
        assert np.array_equal(cut["lat"].values, lat)
        assert np.array_equal(cut["lon"].values, lon)
    assert served > 100


def test_extrapolated_edges_would_take_other_cells_on_the_gaussian_axis():
    """Discrimination: the regular-only reading of the same slice is wrong.

    Recorded as a regular read (edges extrapolated from the stored cells), the
    slice is refused, because its spacing is not uniform; forcing the
    extrapolated ladder selects a cell set the full grid does not.
    """
    stored, _ = _slice(GAUSSIAN, LON, STORED, 0, irregular=False)
    record = native_cells.read_record(stored.attrs)
    assert record["y"]["cuttable"] is False
    assert native_cells.request_selection(stored, STORED, 0, "other") is None

    lat = stored["lat"].values
    extrapolated = native_cells.midpoint_edges(lat)
    true = native_cells.midpoint_edges(GAUSSIAN)
    start = int(np.flatnonzero(GAUSSIAN == lat[0])[0])
    assert extrapolated[0] != true[start]
    assert extrapolated[-1] != true[start + lat.size]


def test_a_uniform_regular_read_is_cuttable_with_extrapolated_edges():
    lat = np.arange(30.0, -30.1, -2.5)
    stored, _ = _slice(lat, LON, STORED, 1, irregular=False)
    record = native_cells.read_record(stored.attrs)
    assert record["y"]["cuttable"] and record["x"]["cuttable"]
    request = (6.0, -2.0, 11.0, 4.0)
    cut = stored.isel(native_cells.request_selection(stored, request, 1, "other"))
    fresh_lat, fresh_lon = _fresh(lat, LON, request, 1)
    assert np.array_equal(cut["lat"].values, fresh_lat)
    assert np.array_equal(cut["lon"].values, fresh_lon)


@pytest.mark.parametrize(
    "request_bbox",
    [
        (2.0, -5.0, 16.0, 9.0),  # west beyond the stored cells
        (4.0, -5.0, 16.0, 13.0),  # north beyond the stored cells
        (-1.0, -20.0, 40.0, 20.0),  # everything larger
    ],
)
def test_an_enlargement_beyond_the_stored_cells_is_refused(request_bbox):
    stored, _ = _slice(GAUSSIAN, LON, STORED, 1, irregular=True)
    assert native_cells.request_selection(stored, request_bbox, 1, "other") is None


def test_an_edge_at_a_rounding_tie_is_refused():
    """`np.round` rounds half to even; the stored offset decides the parity."""
    lat = np.arange(30.0, -30.1, -2.0)
    lon = np.arange(0.0, 30.0, 2.0)
    stored, _ = _slice(lat, lon, (4.0, -9.0, 20.0, 9.0), 0, irregular=False)
    # A west edge on a cell centre (lon 10.0) sits half-way along the ladder.
    assert (
        native_cells.request_selection(stored, (10.0, -3.0, 15.0, 3.0), 0, "x") is None
    )
    assert native_cells.request_selection(stored, (10.3, -3.0, 15.0, 3.0), 0, "x")


def test_the_same_polygon_is_served_whole_without_a_ladder():
    """A slice cut for this polygon is the fresh selection, even with no edges."""
    stored, _ = _slice(GAUSSIAN, LON, STORED, 1, irregular=False, fp="same")
    selection = native_cells.request_selection(stored, STORED, 1, "same")
    assert selection == {
        "lat": slice(0, stored.sizes["lat"]),
        "lon": slice(0, stored.sizes["lon"]),
    }
    assert native_cells.request_selection(stored, STORED, 2, "same") is None


def test_a_cut_record_carries_the_parent_ladder():
    """Cutting twice equals cutting once: the cut's edges are the parent's."""
    stored, _ = _slice(GAUSSIAN, LON, STORED, 1, irregular=True)
    first = (5.0, -4.0, 14.0, 8.0)
    selection = native_cells.request_selection(stored, first, 1, "other")
    cut = stored.isel(selection)
    # `isel` shares the attrs mapping; the cut gets its own.
    cut.attrs = {
        **stored.attrs,
        native_cells.CELLS_ATTR: native_cells.dump_record(
            native_cells.cut_record(
                native_cells.read_record(stored.attrs), stored, selection
            )
        ),
    }
    second = (7.0, -2.0, 11.0, 6.0)
    twice = cut.isel(native_cells.request_selection(cut, second, 1, "other"))
    once = stored.isel(native_cells.request_selection(stored, second, 1, "other"))
    assert np.array_equal(twice["lat"].values, once["lat"].values)
    assert np.array_equal(twice["lon"].values, once["lon"].values)


def test_a_record_that_does_not_describe_the_axes_is_refused():
    stored, _ = _slice(GAUSSIAN, LON, STORED, 1, irregular=True)
    assert (
        native_cells.request_selection(stored.isel(lat=slice(1, None)), STORED, 1, "x")
        is None
    )
    broken = stored.copy()
    broken.attrs[native_cells.CELLS_ATTR] = "not json"
    assert native_cells.request_selection(broken, STORED, 1, "x") is None


# --- admit_projection_raw ----------------------------------------------------


def _admit(ds, **overrides):
    kwargs = dict(
        variables=["precip", "temp"],
        units={"precip": "mm/day", "temp": "degC"},
        window=("2015-01-01", "2100-12-31"),
        bbox=(5.0, -4.0, 12.0, 8.0),
        buffer=1,
        region_fingerprint="other",
    )
    kwargs.update(overrides)
    return admit_projection_raw(ds, **kwargs)


def test_a_covering_gaussian_slice_is_admitted():
    stored, _ = _slice(GAUSSIAN, LON, STORED, 1, irregular=True)
    assert _admit(stored) == []


def _failure(name):
    stored, _ = _slice(GAUSSIAN, LON, STORED, 1, irregular=True)
    ds = stored.copy(deep=True)
    if name == "variables":
        ds = ds.drop_vars("temp")
    elif name == "units":
        ds["temp"].attrs["units"] = "K"
    elif name == "grid":
        del ds.attrs[native_cells.CELLS_ATTR]
    elif name == "time":
        ds.attrs["cst_calendar"] = ""
    elif name == "coverage":
        return _admit(ds, bbox=(-1.0, -20.0, 40.0, 20.0))
    elif name == "window":
        return _admit(ds, window=("1950-01-01", "2014-12-31"))
    elif name == "completeness":
        ds["precip"][1] = np.nan
    elif name == "plausibility":
        ds["temp"][:] = 293.15
    return _admit(ds)


@pytest.mark.parametrize(
    "name,expected",
    [
        ("variables", "variables:"),
        ("units", "units:"),
        ("grid", "grid:"),
        ("time", "time:"),
        ("coverage", "coverage:"),
        ("window", "coverage:"),
        ("completeness", "completeness:"),
        ("plausibility", "plausibility:"),
    ],
)
def test_each_contract_failure_is_named(name, expected):
    failures = _failure(name)
    assert failures and all(item.startswith(expected) for item in failures), failures


def test_a_missing_cell_outside_the_request_is_not_a_failure():
    stored, _ = _slice(GAUSSIAN, LON, STORED, 1, irregular=True)
    ds = stored.copy(deep=True)
    ds["precip"][:, 0, 0] = np.nan
    assert _admit(ds) == []


@pytest.mark.parametrize("buffer", [0, 1])
def test_true_boundary_edges_decide_requests_at_the_edge_of_the_stored_cells(buffer):
    """Discrimination at the one place the two ladders differ.

    Extrapolated and true boundary edges move the rounding threshold of the
    outermost stored cell by about a quarter of the local spacing change, a
    window of ~0.01 deg on this axis. Scanning the north edge across the first
    stored cell finds requests the extrapolated ladder serves with other cells
    than a fresh full-grid read; the recorded ladder serves them correctly or
    refuses them.
    """
    stored, _ = _slice(GAUSSIAN, LON, STORED, 1, irregular=True)
    record = native_cells.read_record(stored.attrs)
    lat = stored["lat"].values
    extrapolated = dict(record)
    edges = native_cells.midpoint_edges(lat)
    extrapolated["y"] = dict(record["y"], edges=[float(edges[0]), float(edges[-1])])
    wrong = stored.copy()
    wrong.attrs = {
        **stored.attrs,
        native_cells.CELLS_ATTR: native_cells.dump_record(extrapolated),
    }
    north_edge, south_edge = record["y"]["edges"]
    scans = [
        (6.0, -2.0, 12.0, float(north))
        for north in np.linspace(lat[1], north_edge, 4001)
    ] + [
        (6.0, float(south), 12.0, 2.0)
        for south in np.linspace(south_edge, lat[-2], 4001)
    ]
    disagreements = 0
    for bbox in scans:
        fresh_lat, _ = _fresh(GAUSSIAN, LON, bbox, buffer)
        served = native_cells.request_selection(stored, bbox, buffer, "other")
        if served is not None:
            assert np.array_equal(stored.isel(served)["lat"].values, fresh_lat)
        other = native_cells.request_selection(wrong, bbox, buffer, "other")
        if other is not None and not np.array_equal(
            wrong.isel(other)["lat"].values, fresh_lat
        ):
            disagreements += 1
    assert disagreements > 0
