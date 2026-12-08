# Current guidance: dev/reference/toolbox-spatial-foundation.md
"""Extract historical climate data for a given region and time period.

The SINGLE producer of the shared forcing stores,
``models/hydrology/source_forcing/<key>/``, and of the source extracts under
``data/climate/analysis/<key>/``.
Declared identically as ``extract_historical_climate`` in ``build_model.smk``
(1.04) and ``generate_scenarios.smk`` (3.08), and generated per candidate source
as ``extract_historical_climate_<source>`` by ``analyze_climate.smk`` (0.04) —
all from ``snake_utils.climate_store_rule`` (R07 B1). The extraction extent stays
**model-free**: it comes from ``data/spatial/geoms/region.geojson``, the one
project region artifact delineated from ``shared.basin`` + the catalog by rule
``delineate_region``, so nothing here reads a built model.

Until the shared-region refactor this script delineated that polygon itself and wrote a
per-store-key copy (``store_region.geojson``). The copy is gone; the store's
extent provenance now travels *in* ``extract_historical.nc`` as the
``region_bbox`` / ``region_geojson_sha256`` / ``region_source`` attributes,
which cannot be separated from the data they describe.
"""

import os
from collections.abc import Mapping
from functools import wraps
from os.path import join
from pathlib import Path
from typing import Optional, Union

import dask
import geopandas as gpd
import hydromt
import netCDF4
import pandas as pd
import xarray as xr
from hydromt.error import NoDataException
from hydromt.model.processes.meteo import temp

from blueearth_cst.shared import stage_coverage
from blueearth_cst.shared.climate_window import (
    intersect_bounds,
    report_coverage,
    resolve_coverage,
    time_axis_bounds,
)
from blueearth_cst.shared.forcing_data import (
    recipe_unit_profiles,
    source_unit_profile,
    validate_canonical_units,
    validate_daily_fields,
)
from blueearth_cst.shared.forcing_recipe import (
    is_default_extraction,
    normalize_forcing_recipe,
)
from blueearth_cst.shared.forcing_sources import is_catalog_source, is_precip_only
from blueearth_cst.shared.grid_cells import cells_touching
from blueearth_cst.shared.interval_end import described_days, window_stamps
from blueearth_cst.shared.progress import DaskProgress
from blueearth_cst.shared.provenance import file_sha256
from blueearth_cst.shared.snake_utils import (
    DEFAULT_HYDROGRAPHY,
    listed,
    log_row,
    plural,
)
from blueearth_cst.shared.wf3_science import job_catalogs
from blueearth_cst.spatial.delineate_region import delineate_region, read_region

#: Grid cells kept AROUND the basin bbox when reading a source.
#:
#: One cell on EACH side preserves cells touching the basin beyond HydroMT's
#: rounded bbox and provides a margin for the current nearest-index forcing
#: reprojection. HydroMT-Wflow requests two cells for precipitation, but that
#: read margin does not require the store to retain two rings. Changing the
#: reprojection method requires rechecking the necessary source coverage.
#:
#: The ring is NOT free downstream: weathergenr averages every cell in the store
#: (``compute_area_averages``, an unweighted mean over ``n_grids``), so including
#: the ring would dilute the series driving the stress test. That is why the
#: extraction also writes ``basin_cells.csv`` -- see ``write_basin_cell_mask``.
BUFFER_CELLS = 1

#: DEM cells read beyond the whole output cells before averaging the DEM onto
#: them. HydroMT's clip rounds to the nearest cell edge, so one extra cell
#: guarantees every output cell is averaged over its complete area. Reading
#: the DEM around the region box instead left edge cells partly covered, so
#: their elevation, and the lapse-corrected temperature, depended on the box.
_DEM_BUFFER_CELLS = 1

#: The grid coordinate spelling EVERY store carries, whatever its source calls
#: them. WG-1 pins the store's dims as ``(time, latitude, longitude)``, and
#: ``basin_cells.csv`` writes the same two names for its consumer to match on.
#:
#: era5 arrives spelled that way already; CHIRPS arrives as ``lat``/``lon``.
#: Normalising at the READ, rather than teaching each consumer both spellings,
#: is what keeps ONE store contract across sources -- the seam validator checks
#: the store, so a name-agnostic consumer would leave the artifact itself
#: non-conforming while looking fixed.
_Y_DIM_ALIASES = ("latitude", "lat", "y")
_X_DIM_ALIASES = ("longitude", "lon", "x")


def _normalize_grid_names(ds):
    """Rename a source's y/x grid coords onto the store's canonical spelling.

    First alias present wins, and a dataset already using the canonical names is
    returned untouched (``rename`` with an empty mapping is a no-op, but the
    explicit return keeps that obvious). Renaming here -- immediately after the
    source read, before the era5 variables are reprojected onto this grid and
    before the DEM is built with ``reproject_like(ds)`` -- means everything
    downstream inherits the canonical names instead of needing its own rename.
    """
    rename = {}
    for aliases, target in (
        (_Y_DIM_ALIASES, "latitude"),
        (_X_DIM_ALIASES, "longitude"),
    ):
        for name in aliases:
            if name in getattr(ds, "dims", ()) or name in getattr(ds, "coords", ()):
                if name != target:
                    rename[name] = target
                break
    return ds.rename(rename) if rename else ds


def write_basin_cell_mask(climate_nc, region_gdf, out_csv):
    """List the store cells the basin TOUCHES, for weathergenr to average over.

    weathergenr resamples on a spatial mean of every cell handed to it
    (``compute_area_averages``: ``daily_mat / n_grids``, no mask, no weights).
    The store is a bbox read plus ``BUFFER_CELLS``, so most of those cells can
    lie outside the basin, and the wider buffer the forcing path needs makes
    that worse. Measured on gabon_1008: the basin spans 0.80 x 0.53 ERA5 cells,
    the ``buffer=1`` store held 6, and the basin touches 2 -- so two thirds of
    the series driving that stress test was neighbouring climate.

    Selection is INTERSECTS, and the reason is the same basin: a
    centre-in-polygon test picks **zero** cells there, because the basin is
    smaller than one 0.25-degree cell and contains no cell centre. Centre tests
    are the obvious implementation and they fail exactly on the small basins CST
    exists for.

    Every selected cell counts EQUALLY (owner ruling 2026-08-10). No fractional
    area weighting: the cell either touches the basin or it does not, which
    avoids area arithmetic entirely and leaves weathergenr's own unweighted mean
    CORRECT for the subset it is given.

    Writes ``latitude,longitude`` for the kept cells. The consumer matches on
    those coordinates rather than on index order, so it cannot be silently
    broken by a change in how either side enumerates the grid.
    """
    import xarray as xr

    with xr.open_dataset(climate_nc) as ds:
        lats = [float(v) for v in ds["latitude"].values]
        lons = [float(v) for v in ds["longitude"].values]

    geom = (
        region_gdf.union_all()
        if hasattr(region_gdf, "union_all")
        else region_gdf.unary_union
    )
    # Selected on the float32 grid, written with the native centres, so a
    # source extract's mask equals its forcing store's (`cells_touching`).
    kept = cells_touching(geom, lats, lons)
    if not kept:
        # Unreachable for a region inside its own bbox read, but a store whose
        # grid degenerated to a single cell has zero half-width above and the
        # boxes collapse to points. Falling back to the nearest centre keeps the
        # contract non-empty; an empty list would hand weathergenr no data at
        # all, twenty rules from anything that could explain it.
        centre = geom.centroid
        kept = [
            min(
                ((la, lo) for la in lats for lo in lons),
                key=lambda c: abs(c[0] - centre.y) + abs(c[1] - centre.x),
            )
        ]

    frame = pd.DataFrame(kept, columns=["latitude", "longitude"])
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_csv, index=False)
    log_row(
        f"Basin intersects {len(frame)} of {len(lats) * len(lons)} extracted grid cells "
        f"→ {os.path.basename(str(out_csv))}",
        module="extract",
    )
    return frame


#: What the below-the-floor message tells an ENFORCING caller to do. The
#: reporting caller gets ``_FLOOR_ADVISORY`` instead: for a candidate that only
#: feeds a comparison figure there is nothing to fix, only a consequence to know.
_FLOOR_REMEDY = (
    "Stage a sufficiently long record and set climate.window within its coverage."
)

_FLOOR_ADVISORY = (
    "This source is a comparison candidate only, so the extraction proceeds -- "
    "but it cannot be selected as climate.selected over this window: "
    "the weather generator requires a longer record"
)


def _check_window_coverage(
    ds,
    starttime,
    endtime,
    clim_source,
    enforce_min_years=True,
    label="extracted period",
):
    """Report what the extraction ACTUALLY covers, and enforce the floor if asked.

    The parse-time guard (``snake_utils.validate_historical_window``) can only
    check what the config REQUESTS. What the staged source holds is knowable
    only here, and a silently-truncated record is the original defect: a config
    asking 1980..2010 against an era5 staging that starts in 2000 yielded 11
    years with no signal, and WF3 then died on weathergenr's wavelet minimum
    twenty rules away (dev/tasks/ R3, observed 2026-05-07).

    Since 2026-08-16 the requested window is a CEILING rather than a demand
    (``shared/climate_window.py``): a source that cannot fill it is extracted
    over the widest span it holds inside it, and the narrowing is logged. Only
    ``enforce_min_years`` still raises, and only for the source that feeds the
    pipeline -- ``shared.clim_historical``. wf0's extra
    ``candidate_sources`` pass ``False``: they end at a comparison figure, so
    weathergenr's minimum is not their constraint.

    That relaxation cannot leak into WF1/WF3 by way of a shared store. Those two
    declare the store ONLY for ``shared.clim_historical``, without the flag, so
    a candidate promoted to primary re-extracts (the params differ, which is
    Snakemake's rerun trigger) and meets the floor here. Rule 1.09 checks the
    store it consumes as well -- see ``model/add_climate_forcing.py`` -- so the
    guarantee does not rest on that trigger alone.

    The window is in calendar days and ``ds`` carries ``interval_end`` stamps,
    so the delivered stamps are compared as the days they describe.
    """
    bounds = time_axis_bounds(ds)
    if bounds is not None:
        bounds = tuple(described_days(list(bounds)))
    return report_coverage(
        resolve_coverage(bounds, starttime, endtime, clim_source),
        enforce_min_years=enforce_min_years,
        where=_FLOOR_REMEDY if enforce_min_years else _FLOOR_ADVISORY,
        label=label,
    )


def _source_read_range(starttime, endtime) -> tuple:
    """The source stamps to read for the window's days ``starttime..endtime``.

    Sources label a day at the midnight that ends it (``interval_end``), so the
    window's first day carries the stamp ``starttime + 1 day`` and its last day
    ``endtime + 1 day``. The read therefore reaches one source day past the
    window; without it the last requested day is missing.
    """
    return tuple(stamp.isoformat() for stamp in window_stamps(starttime, endtime))


def _resolve_source_window(data_catalog, source, starttime, endtime):
    """Return the widest catalog-advertised overlap, warning when it narrows.

    Keep the original request when metadata is absent; the delivered time axis
    still determines actual coverage and the selected forcing's length floor.
    No overlap and invalid catalog bounds remain errors.
    """
    source_spec = data_catalog.to_dict().get(source)
    if not isinstance(source_spec, Mapping):
        return starttime, endtime
    metadata = source_spec.get("metadata")
    extent = metadata.get("extent") if isinstance(metadata, Mapping) else None
    time_range = extent.get("time_range") if isinstance(extent, Mapping) else None
    if not isinstance(time_range, Mapping):
        return starttime, endtime
    available_start = time_range.get("start")
    available_end = time_range.get("end")
    if available_start is None or available_end is None:
        return starttime, endtime

    try:
        requested = (pd.Timestamp(starttime).date(), pd.Timestamp(endtime).date())
        available = (
            pd.Timestamp(available_start).date(),
            pd.Timestamp(available_end).date(),
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{source!r} has an invalid catalog metadata.extent.time_range: "
            f"{available_start!r}..{available_end!r}"
        ) from exc

    if any(pd.isna(bound) for bound in available) or available[0] > available[1]:
        raise ValueError(
            f"{source!r} has an invalid catalog metadata.extent.time_range: "
            f"{available_start!r}..{available_end!r}"
        )
    overlap = max(requested[0], available[0]), min(requested[1], available[1])
    if overlap[0] > overlap[1]:
        raise ValueError(
            f"{source!r} has no overlap with requested "
            f"{requested[0]}..{requested[1]}; the catalog advertises "
            f"{available[0]}..{available[1]}"
        )
    if overlap != requested:
        log_row(
            f"{source}: extracting {overlap[0]}–{overlap[1]}; "
            f"requested {requested[0]}–{requested[1]}, but catalog coverage is "
            f"{available[0]}–{available[1]}",
            module="extract",
            level="WARNING",
        )
        return overlap[0].isoformat(), overlap[1].isoformat()
    return starttime, endtime


def _read_source(data_catalog, source, *, requested, **kwargs):
    """Read the catalog overlap; name the requested window when no data exists.

    Missing year files and a shorter actual time axis can narrow coverage
    further. HydroMT returns their overlap; ``NoDataException`` means no usable
    data, whose native message names neither the source nor the requested dates.
    """
    _require_staged_coverage(
        data_catalog, source, requested, kwargs.get("bbox"), kwargs.get("variables")
    )
    kwargs["time_range"] = _resolve_source_window(
        data_catalog, source, *kwargs.get("time_range", requested)
    )
    try:
        data = data_catalog.get_rasterdataset(source, **kwargs)
        if _group_day_chunks(data_catalog, source, data):
            data = data_catalog.get_rasterdataset(source, **kwargs)
        return data
    except NoDataException as exc:
        raise ValueError(
            f"{source!r} has no data at all inside "
            f"{pd.Timestamp(requested[0]).date()}.."
            f"{pd.Timestamp(requested[1]).date()}. A source that merely falls "
            f"SHORT of shared.historical_window is extracted over what it does "
            f"hold; this one overlaps it nowhere, so there is nothing to "
            f"extract. Check that the source is staged for this basin, and that "
            f"shared.historical_window names years it covers. ({exc})"
        ) from exc


def _require_staged_coverage(data_catalog, source, requested, bbox, variables):
    """Refuse a read the staged copy of ``source`` cannot serve, naming why.

    Reads the coverage record ``stage_data.py`` writes beside a staged dataset
    (t069). A dataset under change is refused; so is a request a restage would
    serve better: a variable, dates or cells upstream holds but staging left
    out. A source without a record, such as a remote root or an extract, is
    read as before, and one that merely holds less than requested upstream is
    narrowed as before.
    """
    if not data_catalog.contains_source(source):
        return
    entry = data_catalog.get_source(source)
    uri = getattr(entry, "full_uri", None)
    if not uri:
        return
    root, kind = stage_coverage.dataset_root(uri)
    record = stage_coverage.read_record(root, kind)
    if record is None:
        return
    if record.get("state") != "complete":
        raise ValueError(
            f"{source!r}: the staged copy at {root} is being staged "
            f"(coverage record in_progress since {record.get('started')}). "
            "Rerun once staging completes."
        )
    adapter = entry.data_adapter
    native = {cst: name for name, cst in (adapter.rename or {}).items()}
    shift = pd.Timedelta(seconds=float((adapter.unit_add or {}).get("time", 0)))
    window = [str((pd.Timestamp(day) - shift).date()) for day in requested]
    deficits = stage_coverage.coverage_deficits(
        record,
        window=window,
        variables=[native.get(name, name) for name in variables or ()],
        bounds=list(bbox) if bbox is not None else None,
    )
    if deficits:
        raise ValueError(
            f"{source!r}: the staged copy at {root} lacks what this request "
            f"needs and upstream holds: {'; '.join(deficits)}. Restage it with "
            "dev/scripts/staging/stage_data.py."
        )


#: Days per dask time chunk for a source stored one day per chunk (t069).
_DAY_CHUNK_GROUP = 365


def _group_day_chunks(data_catalog, source, data) -> bool:
    """Regroup a day-chunked ``source`` to ``_DAY_CHUNK_GROUP`` days; True if done.

    ``_align_chunks_to_store`` makes the dask chunk the disk chunk. CHIRPS
    stores one day per chunk, so 41 years became about 15 000 dask chunks, each
    carried through HydroMT's adapter and clip on the synchronous scheduler.
    Measured 2026-12-07 on the staged Gabon-Ntoum files, 1981–2021, three
    alternating runs each: 315–331 s with day chunks, 3.6–3.9 s with 365-day
    chunks, identical decoded output, peak memory 620 -> 418 MB
    (``dev/tasks/t069``). Only the time axis is grouped: dimensions the chunk
    mapping leaves out keep their encoded size, so no extra disk chunk is read,
    local or remote. A source with longer time chunks, such as the ERA5 zarr,
    keeps its read.
    """
    sizes = (getattr(data, "chunksizes", None) or {}).get("time", ())
    if len(sizes) < 2 or max(sizes) != 1 or not data_catalog.contains_source(source):
        return False
    grouped = data_catalog.get_source(source).model_copy(deep=True)
    grouped.driver.options.chunks = {"time": _DAY_CHUNK_GROUP}
    data_catalog.add_source(source, grouped)
    return True


def _align_chunks_to_store(data_catalog, sources):
    """Make ``sources`` in ``data_catalog`` read at the store's ENCODED chunking.

    ``{}`` asks xarray for the encoded chunking, whatever the backend, rather
    than naming sizes this function cannot know. It reaches ``open_mfdataset``
    / ``open_zarr`` as an extra driver kwarg (hydromt's ``DriverOptions`` dumps
    with ``exclude_unset=True``, so an empty dict set explicitly survives).

    The era5 read used to ask for ``"auto"``, reasoning that "we can afford
    larger chunks as we only extract and save". That holds on local disk, where
    over-read is free, and INVERTS over a network store: a dask chunk spanning
    several on-disk chunks drags every one of them across the wire so a basin
    covering one of them can be sliced out.

    Measured 2026-09-18 against ``deltares_data_pdrive.yml`` (era5 as yearly
    global netCDFs on ``p:/``, HDF5 chunks 30x250x480). ``"auto"`` chunked
    60x500x960 -- 2 latitude bands x 2 longitude bands. One year of the seven
    variables over a Gabon bbox, through ``get_rasterdataset``::

        "auto"  2.14 GB  101.8 s        {}  0.55 GB  28.8 s

    3.85x the bytes for the same 5x5 grid. At 17 years that is the 37.5 GB and
    46 min a real extraction spent writing a 76 KB store.

    MEASURE THIS THROUGH ``get_rasterdataset``, NOT ``open_mfdataset`` +
    ``.sel`` -- a probe written the direct way shows the two specs within 4% of
    each other and reads as evidence that the chunking is irrelevant. It is
    not: slicing an opened dataset lets dask fuse the slice into the backend
    read, so only the touched disk chunks move whatever the dask chunk says.
    hydromt applies this source's ``rename`` and ``unit_mult`` between the read
    and the clip, and that elementwise layer is what blocks the fusion -- which
    is precisely why the dask chunk spec governs the transfer on the real path
    and not on a naive one.

    Naming the catalog's own sizes would not be a cure either. era5's
    ``longitude: 240`` SPLITS the stored 480-wide chunk, so two dask tasks each
    want half of one compressed chunk and whether the second one costs a second
    decompression is a question about the HDF5 chunk cache -- which
    ``_bounded_hdf5_chunk_cache`` below deliberately shrinks to 1 MiB, far
    under one 14.4 MB chunk. So under this function's own settings a split spec
    WOULD pay twice, for a basin that straddles the split. Ntoum does not:
    measured 2026-09-18, ``240`` and the encoded ``480`` read the same 0.48 GB.
    ``{}`` makes the question unaskable rather than answered -- the dask chunk
    is the disk chunk by construction -- and it needs no edit to a catalog that
    is vendored upstream-verbatim and hash-pinned.

    An entry the catalog does not carry is skipped rather than invented: the
    caller names every source the extraction MIGHT read, and a chirps-only
    catalog legitimately has no era5.

    Each named source is replaced by a deep copy in ``data_catalog`` itself,
    which keeps the root its own catalog resolved. The earlier
    ``to_dict()``/``from_dict()`` round trip re-rooted every relative ``uri``
    on the last catalog's root (t046). The caller's catalog is modified and
    returned.
    """
    for name in dict.fromkeys(sources):
        if name is None or not data_catalog.contains_source(name):
            continue
        aligned = data_catalog.get_source(name).model_copy(deep=True)
        aligned.driver.options.chunks = {}
        data_catalog.add_source(name, aligned)
    return data_catalog


def _read_from_extracts(data_catalog, extracts):
    """Point each named source at its source extract instead of the dataset.

    Forcing preparation reads the project's source extracts
    (``data/climate/analysis/<source>_<window>/``) rather than opening the
    dataset a second time (t069). An extract already holds the adapter's
    renames, unit conversions and time shift, so its entry keeps the source's
    ``metadata`` (stamped on the store and read for its time range) and drops
    every transform. The caller's catalog is modified and returned.
    """
    for name, path in extracts.items():
        source = data_catalog.get_source(name)
        replaced = source.model_copy(
            deep=True,
            update={
                "uri": Path(path).resolve().as_posix(),
                "data_adapter": type(source.data_adapter)(),
            },
        )
        replaced.driver.options.chunks = {}
        data_catalog.add_source(name, replaced)
    return data_catalog


def _require_extract_covers(extract, cell_bounds, source, target):
    """Refuse an extract that does not hold the cells ``target`` regrids from.

    The companion is read over the precipitation grid's cells; an extract cut
    around the region must contain them, or the regridded fields would miss
    edge cells that a dataset read would have supplied.
    """
    xmin, ymin, xmax, ymax = extract.raster.bounds
    left, bottom, right, top = cell_bounds
    tolerance = 1e-6
    if (
        xmin > left + tolerance
        or ymin > bottom + tolerance
        or xmax < right - tolerance
        or ymax < top - tolerance
    ):
        raise ValueError(
            f"{source} extract covers {xmin:.4f}..{xmax:.4f} E, "
            f"{ymin:.4f}..{ymax:.4f} N, short of the {target} cells "
            f"{left:.4f}..{right:.4f} E, {bottom:.4f}..{top:.4f} N it must "
            f"regrid onto; extract {source} over a wider region"
        )


#: Bytes of HDF5 chunk cache each netCDF variable this extraction opens may keep.
#:
#: netcdf-c gives EVERY VARIABLE of EVERY open file a 64 MiB chunk cache
#: (``netCDF4.get_chunk_cache()`` -> 67108864, libnetcdf 4.10.1). That cache
#: pays for itself when chunks are revisited. Here none are: ``chunks={}``
#: makes the dask chunk the disk chunk, so each chunk is read once, sliced to
#: the basin and dropped. The cache therefore retains bytes nothing will ask
#: for again, once per (file, variable) -- so against a source stored as yearly
#: files, resident memory grows with the LENGTH OF THE WINDOW rather than with
#: the size of the basin or of the store.
#:
#: Measured 2026-09-18 through this function, Ntoum, era5 on ``p:/``: 21
#: (file, variable) pairs over 2000..2002 held 1.26 GB and 42 pairs over
#: 2000..2005 held 2.50 GB -- 60 MB each, the four 30x250x480 chunks that fit
#: under 64 MiB. Over the real 17-year window that projects to ~7 GB resident
#: to write a 2.3 MB store, and the run measuring it was reaped under
#: system-wide memory pressure before it could finish.
#:
#: IT IS THE READ, NOT THE WRITE. The streaming ``to_netcdf(compute=False)``
#: below was the first suspect and is innocent: an eager read and a read with
#: no write at all grow identically (1596 / 1570 MB peak against the shipped
#: path's 1578 over 2000..2002), so the scheduler note further down is right
#: that synchronous streaming leaves peak memory unchanged -- the growth was
#: never in that graph.
#:
#: 1 MiB is below one chunk, so HDF5 bypasses the cache for these reads
#: outright. Same 3.34 GB over the wire, peak RSS 2811 -> 394 MB, and the read
#: came out marginally FASTER (2.90 min against 3.02) -- the cache was pure
#: cost. A source whose chunks fit under 1 MiB is still cached normally.
_HDF5_CHUNK_CACHE_BYTES = 1 << 20


def _bounded_hdf5_chunk_cache(func):
    """Run ``func`` with netCDF's default chunk cache bounded, then restore it.

    ``nc_set_chunk_cache`` is process-global and applies to files opened
    AFTERWARDS, so the bound has to be in force around the reads themselves --
    setting it once at import would miss a caller that opens a store before
    importing this module, and would also never be undone. Restoring keeps a
    process that calls this for one extraction from inheriting the bound for
    every other netCDF it touches, which is the property that makes bounding
    the cache safe to apply to the whole function rather than to one branch.

    ``min`` rather than a bare set, so an operator who has already chosen a
    SMALLER cache keeps it.
    """

    @wraps(func)
    def wrapper(*args, **kwargs):
        previous = netCDF4.get_chunk_cache()
        size, nelems, preemption = previous
        netCDF4.set_chunk_cache(min(size, _HDF5_CHUNK_CACHE_BYTES), nelems, preemption)
        try:
            return func(*args, **kwargs)
        finally:
            netCDF4.set_chunk_cache(*previous)

    return wrapper


#: Global attributes WG-1 pins, with the values it pins them to. Both are
#: constants of the contract rather than of a source: every climate store this
#: toolbox writes is EPSG:4326 meteorological data by construction.
_WG1_GLOBAL_ATTRS = {"crs": 4326, "category": "meteo"}

#: Store variables and coordinates WG-1 requires as ``float32``.
_WG1_FLOAT32_COORDS = ("latitude", "longitude")
_WG1_FLOAT32_VARS = (
    "precip",
    "pet",
    "temp",
    "temp_min",
    "temp_max",
    "kin",
    "kout",
    "press_msl",
)


def _stamp_catalog_metadata(ds, data_catalog, source):
    """Put the catalog entry's ``metadata:`` block back onto the store.

    hydromt attaches a source's metadata to the Dataset it returns, so the era5
    path gets it for free. A branch that fetches one variable and calls
    ``.to_dataset()`` does not: the DataArray never carried the Dataset-level
    attrs, so they are simply gone by the time the store is written.

    Existing attributes WIN. This runs after the read and before the run-level
    provenance below, so a source that already carried its metadata keeps
    exactly what it read -- the function fills gaps rather than overwriting an
    answer it did not compute.

    A catalog that cannot be interrogated for the entry is not an error here:
    the two WG-1 attrs are contract constants and are stamped regardless, and a
    missing citation block degrades the run record rather than the store's
    conformance.
    """
    for key, value in _WG1_GLOBAL_ATTRS.items():
        ds.attrs.setdefault(key, value)

    try:
        entry = data_catalog.get_source(source)
        metadata = getattr(entry, "metadata", None)
        items = dict(metadata) if metadata else {}
    except Exception:  # noqa: BLE001 -- see the docstring: this must not fail a run
        items = {}

    for key, value in items.items():
        if value is None or key in ds.attrs:
            continue
        # netCDF attributes are scalars or arrays of them; anything structured
        # is rendered rather than dropped, so a nested `metadata:` block still
        # reaches a reader instead of vanishing on `to_netcdf`.
        ds.attrs[key] = value if isinstance(value, (str, int, float)) else str(value)
    return ds


def _normalize_precip_units(ds, source):
    """Label verified CHIRPS daily depths without rescaling their values."""
    if (
        source in {"chirps", "chirps_global"}
        and "precip" in ds.data_vars
        and ds["precip"].attrs.get("units") == "mm"
    ):
        ds["precip"].attrs["units"] = "mm d**-1"
    return ds


def _coerce_store_dtypes(ds, coordinates=True):
    """Cast the WG-1 coordinates and variables to ``float32``.

    ``coordinates=False`` leaves latitude and longitude at the source's
    precision, for source extracts (t069).

    The contract pins ``float32`` for the lat/lon coordinates and all seven
    variables. era5 arrives that way from hydromt's read; a hand-assembled
    dataset does not, and a ``float64`` store fails ``validate_wg1`` on one row
    per coordinate and per variable.

    This is a narrowing cast, and it is the one the era5 path already performs
    implicitly -- so applying it to every store makes the two branches agree
    rather than introducing a precision choice. Variables absent from a store
    are skipped rather than created: a precipitation-only source has no
    ``temp``, and inventing one is the failure mode
    ``skip-outputs-for-missing-variables`` exists to prevent.
    """
    for coord in _WG1_FLOAT32_COORDS if coordinates else ():
        if coord in ds.coords and str(ds[coord].dtype) != "float32":
            ds = ds.assign_coords({coord: ds[coord].astype("float32")})
    for var in _WG1_FLOAT32_VARS:
        if var in ds.data_vars and str(ds[var].dtype) != "float32":
            ds[var] = ds[var].astype("float32")
    return ds


def _uncovered_sides(read_bounds, cell_bounds, resolution):
    """Name the sides of ``cell_bounds`` that a read over ``read_bounds`` misses.

    Both are ``(west, south, east, north)``; a side within 1 % of a read cell
    counts as covered, so axis rounding never trips the check.
    """
    tolerance = 0.01 * resolution
    west, south, east, north = read_bounds
    cell_west, cell_south, cell_east, cell_north = cell_bounds
    gaps = {
        "west": west > cell_west + tolerance,
        "south": south > cell_south + tolerance,
        "east": east < cell_east - tolerance,
        "north": north < cell_north - tolerance,
    }
    return [side for side, missed in gaps.items() if missed]


def _target_grid_dem(catalog, hydrography, ds, time_range=None):
    """Average the hydrography DEM onto every output cell of ``ds``.

    The DEM is read over the output cells' bounds plus ``_DEM_BUFFER_CELLS``.
    A read that misses part of an edge cell is refused: the cell would get no
    or a partial elevation, and HydroMT's lapse correction fills a missing
    elevation with zero, silently keeping sea-level temperature there (t060,
    stores written before revision 2).
    Cells the DEM itself has no data for, such as open sea, stay empty and
    are reported in one warning row.
    """
    dem = catalog.get_rasterdataset(
        hydrography,
        bbox=ds.raster.bounds,
        time_range=time_range,
        buffer=_DEM_BUFFER_CELLS,
        variables=["elevtn"],
    )
    # HydroMT clips in the DEM's CRS, so compare there, in DEM cell units.
    missed = _uncovered_sides(
        dem.raster.bounds,
        ds.raster.transform_bounds(dem.raster.crs),
        min(abs(r) for r in dem.raster.res),
    )
    if missed:
        raise ValueError(
            f"{hydrography} does not cover the {'/'.join(missed)} edge of the "
            f"store cells {ds.raster.bounds}; the DEM must extend over the "
            "region plus one forcing cell to give every cell its elevation"
        )
    dem = dem.raster.reproject_like(ds, method="average")
    empty = int(dem.raster.mask_nodata().isnull().sum())
    if empty:
        log_row(
            f"{hydrography} has no elevation for {plural(empty, 'store cell')}; "
            "a lapse correction treats them as sea level",
            module="extract",
            level="WARNING",
        )
    return dem


def _extract_recipe_fields(
    catalog, recipe, *, bbox, requested, hydrography, oro_out, domain
):
    """Read, align and transform a non-default recipe using upstream physics."""
    entries = catalog.to_dict()
    profiles = recipe_unit_profiles(entries, recipe)

    def read(source, variables, footprint=bbox):
        ds = _read_source(
            catalog,
            source,
            requested=requested,
            bbox=footprint,
            time_range=_source_read_range(*requested),
            buffer=BUFFER_CELLS,
            variables=list(variables),
        )
        if isinstance(ds, xr.DataArray):
            ds = ds.to_dataset()
        ds = _normalize_grid_names(ds)
        # Establish the axis before intersection. Values outside the eventual
        # common interval are not required by this forcing recipe.
        validate_daily_fields(ds, (), source=source)
        profile = source_unit_profile(entries[source], variables, source=source)
        if profile == "canonical-daily/1":
            validate_canonical_units(ds, variables, source=source)
        return ds

    # The precipitation read defines the output cells. Every other input is
    # read over the footprint those whole cells need, never over the region
    # box, so each stored value is independent of the box that was read and a
    # store sliced from a larger extraction equals a fresh smaller one.
    if recipe.precip_source == recipe.temp_pet_source:
        ds = read(recipe.precip_source, ("precip",) + recipe.companion_variables)
        companion = None
    else:
        ds = read(recipe.precip_source, ("precip",))
        companion = read(
            recipe.temp_pet_source, recipe.companion_variables, ds.raster.bounds
        )
    supplied_pet = (
        read(recipe.pet_source, ("pet",), ds.raster.bounds)
        if recipe.pet_mode == "direct"
        else None
    )
    fields = [part for part in (ds, companion, supplied_pet) if part is not None]
    start = max(pd.Timestamp(part.time.values[0]) for part in fields)
    end = min(pd.Timestamp(part.time.values[-1]) for part in fields)
    if start > end:
        raise ValueError("forcing recipe sources have no overlapping daily coverage")
    for part in fields:
        validate_daily_fields(
            part.sel(time=slice(start, end)),
            tuple(name for name in recipe.required_variables if name in part),
            source="forcing recipe input",
            domain=domain,
        )
    ds = ds.sel(time=slice(start, end))
    if companion is not None:
        companion = companion.sel(time=slice(start, end))
        dem = _target_grid_dem(catalog, hydrography, ds)
        source_dem = None
        if recipe.temp_correction:
            source_dem = catalog.get_rasterdataset(
                recipe.orography_source,
                geom=companion.raster.box,
                buffer=2,
                variables=["elevtn"],
            ).squeeze()
        for name in recipe.companion_variables:
            if name in {"temp", "temp_min", "temp_max"}:
                ds[name] = temp(
                    companion[name],
                    dem,
                    dem_forcing=source_dem,
                    lapse_correction=recipe.temp_correction,
                    freq=None,
                    reproj_method="nearest_index",
                    lapse_rate=-0.0065,
                )
            else:
                ds[name] = companion[name].raster.reproject_like(
                    ds, method="nearest_index"
                )
        # This sidecar is the target grid's DEM. When correction is disabled,
        # downstream preparation must also disable correction, not infer it here.
        Path(oro_out).parent.mkdir(parents=True, exist_ok=True)
        dem.to_netcdf(oro_out, mode="w")
    if supplied_pet is not None:
        ds["pet"] = supplied_pet.pet.sel(time=slice(start, end)).raster.reproject_like(
            ds, method="nearest_index"
        )
    validate_daily_fields(
        ds, recipe.required_variables, source="forcing recipe", domain=domain
    )
    ds.attrs["forcing_extraction"] = recipe.extraction_bytes().decode().strip()
    ds.attrs["forcing_extraction_sha256"] = recipe.extraction_fingerprint
    # Only extraction evidence is carried in seed-bearing netCDF attributes.
    import json

    ds.attrs["forcing_unit_profiles"] = json.dumps(profiles, sort_keys=True)
    return ds


@_bounded_hdf5_chunk_cache
def prep_historical_climate(
    region_fn: Optional[Union[str, Path]],
    fn_out: Union[str, Path],
    data_libs: Union[str, Path] = "deltares_data",
    clim_source: str = "era5",
    *,
    starttime: str,
    endtime: str,
    bbox=None,
    oro_out: Optional[Union[str, Path]] = None,
    hydrography: str = DEFAULT_HYDROGRAPHY,
    region_sha256: Optional[str] = None,
    region_source: Optional[Union[str, Path]] = None,
    enforce_min_years: bool = True,
    forcing_required: bool = True,
    forcing=None,
    required_domain=None,
    source_extracts=None,
    native_coordinates=False,
):
    """
    Extract historical climate data for a given region and time period.

    If ``clim_source`` is CHIRPS, its precipitation is combined with ERA5
    forcing variables only when ``forcing_required`` is true.

    Parameters
    ----------
    region_fn : str, Path, optional
        Path to the region geojson file. Exactly one of ``region_fn`` and
        ``bbox`` must be provided.
    fn_out : str, Path
        Path to the output netcdf file
    data_libs : str, Path
        Path to the data catalogs yaml file or pre-defined catalogs
    clim_source : str
        Name of the climate source to use
    starttime : str
        Start time of the forcing, format YYYY-MM-DDTHH:MM:SS
    endtime : str
        End time of the forcing, format YYYY-MM-DDTHH:MM:SS
    bbox : tuple of float, optional
        Extraction bounds (xmin, ymin, xmax, ymax) used instead of the region
        file's total bounds. The rule passes
        ``read_region(...).total_bounds``; ``region_fn`` remains for
        standalone/unit use.
    oro_out : str, Path, optional
        Destination for the chirps/chirps_global orography sidecar. The rule
        passes its declared ``oro_nc`` output (``<store>/orography.nc``) so the
        DAG edge, not a filename convention, carries the DEM/climate
        co-provenance contract. Defaults to the historical
        ``<dirname(fn_out)>/<clim_source>_orography.nc`` when omitted. Ignored
        outside the chirps branch.
    hydrography : str, optional
        Catalog ENTRY NAME of the elevation source the chirps branch reads
        ``elevtn`` from, to reproject onto the precipitation grid and to lapse-
        correct temperature against ``era5_orography``. Defaults to
        ``DEFAULT_HYDROGRAPHY``; the rule passes ``shared.basin.hydrography``,
        which is the same entry the delineation and the model build read.

        It was the hardcoded ``merit_hydro`` until 2026-08-16. That was a source
        NOTHING else in the toolbox names -- ``DEFAULT_HYDROGRAPHY`` is
        ``merit_hydro_ihu`` and the shipped ``setup_basemaps`` agrees -- so the
        chirps branch demanded a staged dataset a working project need not have,
        and failed inside hydromt with a catalog-resolution error that reads as
        a code defect. Reading the CONFIGURED entry also means the DEM behind
        the store is the DEM behind the basin, which is the property that was
        actually wanted. Ignored outside the chirps branch.
    region_sha256 : str, optional
        Content digest of the region artifact the ``bbox`` came from, stamped
        on the extraction as ``region_geojson_sha256``.
    region_source : str, Path, optional
        Path of that artifact, stamped as ``region_source`` relative to the
        directory of ``fn_out``.
    enforce_min_years : bool, optional
        Whether a delivered record below ``MIN_HISTORICAL_YEARS`` is an ERROR
        (default) or a logged warning. ``False`` only for wf0's extra
        ``candidate_sources``, which end at a comparison figure; see
        ``_check_window_coverage``.
    forcing_required : bool, optional
        Whether a precipitation-only source must be enriched with ERA5 and
        orography for WF1/WF3. ``False`` for wf0-only comparison candidates.
    source_extracts : mapping of str to path, optional
        Source extract (``extract_historical.nc``) to read for each named
        source instead of its dataset (t069). Supplied by a forcing store job
        on the default extraction route; static fields are still read from
        the catalog.
    native_coordinates : bool, optional
        Keep the source's coordinate precision instead of casting latitude and
        longitude to ``float32``. True for source extracts (t069), so forcing
        prepared from them sees the source's own grid.
    """
    if (region_fn is None) == (bbox is None):
        raise ValueError(
            "prep_historical_climate: exactly one of region_fn or bbox must be provided"
        )
    if bbox is None:
        # Read region
        region = gpd.read_file(region_fn)
        bbox = region.geometry.total_bounds
        if required_domain is None:
            required_domain = region
    # Read data catalog
    data_catalog = hydromt.DataCatalog(data_libs=data_libs)
    recipe = normalize_forcing_recipe(clim_source, forcing)
    changed_extraction = forcing_required and not is_default_extraction(recipe)
    if is_catalog_source(clim_source):
        log_row(
            f"External data: precipitation from project catalog entry {clim_source}",
            module="extract",
        )

    # ALIGN THE DASK CHUNKS TO THE STORE'S OWN CHUNKS, for EVERY source this
    # function may read -- see `_align_chunks_to_store` for the measurement that
    # motivates it.
    #
    # Hoisted above the branch on 2026-09-18. The override used to live inside
    # the `else` arm only, so the chirps branch read era5 for its other six
    # variables at whatever the catalog happened to declare. That is not a
    # hypothetical second-class path: `deltares_data_pdrive.yml` declares era5
    # at `longitude: 240`, which splits the stored 480-wide chunk, so the chirps
    # branch was the one arm still exposed to the straddle trap the docstring
    # describes. Ntoum sits inside one half and reads 0.48 GB either way, so
    # this buys that basin no bytes -- it removes a basin-dependent cliff, and
    # it stops the two arms from disagreeing about how to read the same source.
    precip_only = is_precip_only(clim_source)
    sources = [clim_source]
    if precip_only and forcing_required and not changed_extraction:
        sources.append("era5")
    if changed_extraction:
        sources.extend([recipe.temp_pet_source, recipe.pet_source])
    data_catalog = _align_chunks_to_store(data_catalog, sources)
    if source_extracts:
        if changed_extraction:
            raise ValueError(
                "source extracts serve the default extraction only; "
                f"{clim_source} uses a changed forcing recipe"
            )
        data_catalog = _read_from_extracts(data_catalog, source_extracts)
    # Extract climate data
    log_row(f"Extracting historical climate grid for {clim_source}", module="extract")
    if changed_extraction:
        ds = _extract_recipe_fields(
            data_catalog,
            recipe,
            bbox=bbox,
            requested=(starttime, endtime),
            hydrography=hydrography,
            oro_out=oro_out
            or os.path.join(os.path.dirname(fn_out), f"{clim_source}_orography.nc"),
            domain=required_domain,
        )
    elif precip_only:
        log_row(
            (
                f"{clim_source} provides precipitation only; "
                + (
                    "adding ERA5 climate fields"
                    if forcing_required
                    else "retaining native precipitation for source comparison"
                )
            ),
            module="extract",
        )
        # Get precip first
        ds = _read_source(
            data_catalog,
            clim_source,
            requested=(starttime, endtime),
            bbox=bbox,
            time_range=_source_read_range(starttime, endtime),
            buffer=BUFFER_CELLS,
            variables=["precip"],
        ).to_dataset()
        # CHIRPS spells its grid `lat`/`lon`; the store contract is
        # `latitude`/`longitude`. Done HERE so the era5 reprojection below and
        # the DEM's `reproject_like(ds)` both inherit the canonical names.
        ds = _normalize_grid_names(ds)
        if forcing_required:
            # Get clim
            # Over the output cells' footprint, as in `_extract_recipe_fields`.
            ds_clim = _read_source(
                data_catalog,
                "era5",
                requested=(starttime, endtime),
                bbox=ds.raster.bounds,
                time_range=_source_read_range(starttime, endtime),
                buffer=BUFFER_CELLS,
                variables=[
                    "temp",
                    "temp_min",
                    "temp_max",
                    "kin",
                    "kout",
                    "press_msl",
                ],
            )
            if source_extracts and "era5" in source_extracts:
                _require_extract_covers(ds_clim, ds.raster.bounds, "era5", clim_source)
            # THE STORE'S WINDOW IS WHAT BOTH SOURCES COVER, and clipping to it
            # here is load-bearing rather than tidy. The six era5-derived
            # variables are assigned into `ds` below, and `ds[var] = da`
            # REINDEXES `da` onto `ds`'s time axis -- so a chirps record longer
            # than the era5 one would leave real precipitation beside all-NaN
            # temperature and radiation over the non-overlap. That store passes
            # WG-1 and hands the NaNs to weathergenr's area average twenty rules
            # later. Intersecting first turns silent corruption into a shorter
            # window.
            _chirps_bounds = time_axis_bounds(ds)
            _era5_bounds = time_axis_bounds(ds_clim)
            _shared_bounds = intersect_bounds(_chirps_bounds, _era5_bounds)
            if _shared_bounds is None and None not in (_chirps_bounds, _era5_bounds):
                raise ValueError(
                    f"{clim_source} covers "
                    f"{_chirps_bounds[0].date()}..{_chirps_bounds[1].date()} and era5 "
                    f"covers {_era5_bounds[0].date()}..{_era5_bounds[1].date()} inside "
                    f"the requested window; the two do not overlap, so no store can "
                    f"be assembled -- {clim_source} supplies precipitation only and "
                    f"era5 supplies every other variable"
                )
            if _shared_bounds is not None:
                if _chirps_bounds != _shared_bounds or _era5_bounds != _shared_bounds:
                    log_row(
                        f"{clim_source} covers "
                        f"{_chirps_bounds[0].date()}..{_chirps_bounds[1].date()}, era5 "
                        f"covers {_era5_bounds[0].date()}..{_era5_bounds[1].date()}; "
                        f"the store takes their overlap "
                        f"{_shared_bounds[0].date()}..{_shared_bounds[1].date()}",
                        module="extract",
                        level="WARNING",
                    )
                ds = ds.sel(time=slice(*_shared_bounds))
                ds_clim = ds_clim.sel(time=slice(*_shared_bounds))
            # Prepare orography from the configured hydrography DEM for
            # downscaling -- the same entry delineation and model build read.
            log_row(
                f"Using {hydrography} orography to downscale ERA5 companion fields for {clim_source}",
                module="extract",
            )
            dem = _target_grid_dem(
                data_catalog, hydrography, ds, time_range=(starttime, endtime)
            )
            # Resample the remaining variables onto the precipitation grid.
            log_row(
                f"Downscaling ERA5 companion fields to the {clim_source} grid",
                module="extract",
            )
            for var in ["press_msl", "kin", "kout"]:
                ds[var] = ds_clim[var].raster.reproject_like(ds, method="nearest_index")

            # Read ERA5 orography for temperature downscaling.
            dem_era5 = data_catalog.get_rasterdataset(
                "era5_orography",
                geom=ds.raster.box,  # clip dem with forcing bbox for full coverage
                buffer=2,
                variables=["elevtn"],
            ).squeeze()
            for var in ["temp", "temp_min", "temp_max"]:
                ds[var] = temp(
                    ds_clim[var],
                    dem,
                    dem_forcing=dem_era5,
                    lapse_correction=True,
                    freq=None,
                    reproj_method="nearest_index",
                    lapse_rate=-0.0065,
                )
            # Save the DEM at the caller's declared output.
            fn_dem = (
                os.fspath(oro_out)
                if oro_out is not None
                else os.path.join(
                    os.path.dirname(fn_out), f"{clim_source}_orography.nc"
                )
            )
            dem.to_netcdf(fn_dem, mode="w")

    else:
        ds = _read_source(
            data_catalog,
            clim_source,
            requested=(starttime, endtime),
            bbox=bbox,
            time_range=_source_read_range(starttime, endtime),
            buffer=BUFFER_CELLS,
            variables=[
                "precip",
                "temp",
                "temp_min",
                "temp_max",
                "kin",
                "kout",
                "press_msl",
            ],
        )

    _check_window_coverage(
        ds, starttime, endtime, clim_source, enforce_min_years=enforce_min_years
    )

    # The store's extent provenance is in the extraction rather than beside it.
    # `store_region.geojson` used to sit in the store directory as
    # the record of where the bbox came from; the region is now one shared
    # project artifact, so a copy per store key would be a second source of
    # truth that can drift. Attributes cannot be separated from the data they
    # describe, and the sha256 says WHICH polygon, not merely which numbers.
    # WG-1 conformance, applied HERE rather than inside a branch.
    #
    # The chirps branch fetches ONE variable and calls `.to_dataset()` on the
    # resulting DataArray, and the catalog entry's `metadata:` block does not
    # survive that: measured 2026-08-16, a chirps store carried exactly one
    # attribute (`region_bbox`) against era5's eight, and `validate_wg1` failed
    # it on eight counts. `crs` and `category` were never two isolated
    # omissions -- they are the two rows the validator happens to check out of
    # eight that go missing for the same reason. Its dtypes drifted to float64
    # for the same underlying cause: era5 inherits both from hydromt's read,
    # the chirps branch assembles its dataset by hand.
    #
    # Stamping at the single write path rather than in the branch that failed is
    # deliberate. A per-branch fix is correct for chirps and silently absent for
    # the next source someone adds to `_SUPPORTED_SOURCES` -- which is exactly
    # how `chirps_global` came to carry the identical defect behind a second
    # name. These operations are idempotent, so the era5 path is unaffected.
    ds = _stamp_catalog_metadata(ds, data_catalog, clim_source)
    ds = _coerce_store_dtypes(ds, coordinates=not native_coordinates)
    ds = _normalize_precip_units(ds, clim_source)

    ds.attrs["region_bbox"] = [float(value) for value in bbox]
    if region_sha256 is not None:
        ds.attrs["region_geojson_sha256"] = region_sha256
    if region_source is not None:
        # Relative to the written file, so the same extraction in another
        # project folder is byte-identical: this file's hash feeds the WF3
        # automatic seed and collection id. region_geojson_sha256 pins content.
        ds.attrs["region_source"] = Path(
            os.path.relpath(region_source, Path(fn_out).parent)
        ).as_posix()

    dvars = ds.raster.vars
    encoding = {k: {"zlib": True} for k in dvars}

    log_row(
        f"{clim_source}: writing extracted climate grid to netCDF", module="extract"
    )
    delayed_obj = ds.to_netcdf(fn_out, encoding=encoding, mode="w", compute=False)
    # Labelled with the SOURCE, because a multi-source project runs this rule
    # once per source and the console would otherwise show identical bars.
    #
    # SYNCHRONOUS, and that is the whole fix for a hard deadlock -- measured
    # 2026-08-18, when wf0 parked forever on the chirps store at 94.2%.
    #
    # netCDF4/HDF5 takes a PROCESS-GLOBAL lock and xarray serializes every
    # netCDF touch through it. Under the threaded scheduler this graph asks for
    # that lock from both directions at once: the `to_netcdf` write tasks
    # (`netCDF4_.py::__setitem__`) and the source's own read tasks
    # (`netCDF4_.py::_getitem`) run in the SAME pool, so writers and readers
    # each hold one sub-lock of a `CombinedLock` while waiting for the other and
    # nobody is left making progress. A py-spy dump shows every worker parked at
    # `xarray/backends/locks.py:66` with the process burning 0.08 s of CPU per
    # 20 s of wall clock -- a deadlock, not a slow write.
    #
    # It is SOURCE-SHAPED, which is why it stayed hidden: under
    # `deltares_data.yml` era5 reads from `era5_daily.zarr`, zarr takes no such
    # lock, and that store writes in seconds. chirps reads 17 yearly
    # `CHIRPS_rainfall_{year}.nc` plus `era5_orography_2018.nc` for the lapse
    # correction -- netCDF on both sides of one graph, so under THAT catalog the
    # deadlock is reachable only there.
    #
    # BEING SOURCE-SHAPED IS NOT THE SAME AS BEING CHIRPS-SHAPED, and reading
    # this as "only chirps needs the synchronous scheduler" is the mistake the
    # paragraph above invites. `deltares_data_pdrive.yml` -- hydromt's own
    # catalog against the Deltares network store, which this repo vendors --
    # points era5 at yearly global netCDFs instead (`meteo/era5_daily/nc_merged/
    # era5_{year}_daily.nc`, confirmed 2026-09-18). That is netCDF on both sides
    # again, so under that catalog the era5 path would be deadlock-REACHABLE the
    # moment anyone reintroduced a threaded scheduler here.
    #
    # It has never deadlocked, and nothing below is fixing a live fault: the
    # deadlock needs read and write tasks contending over `CombinedLock` in one
    # pool, and `scheduler="synchronous"` leaves no pool to contend in. The
    # point is only that "era5 is safe because it reads zarr" is a catalog's
    # property, not this function's to assume -- so the scheduler stays
    # synchronous for EVERY source.
    #
    # The same failure is diagnosed in bf1f4a5 and worked around at three WF2
    # call sites by materializing the READ eagerly (`.load()`) before writing.
    # That fix would be wrong here: those sites load small per-member summaries,
    # whereas this is the climate store itself, whose size is set by the basin
    # and the historical window and is bounded by nothing in this function.
    # Eager would trade a deadlock for an OOM on a large basin. Going
    # synchronous removes the concurrency the lock contends over while still
    # streaming chunk by chunk, so peak memory is unchanged.
    #
    # THAT LAST CLAUSE WAS CHALLENGED AND HELD, 2026-09-18. A 2026-09-18
    # extraction showed resident memory tracking bytes read almost 1:1, which
    # read as evidence that this graph accumulates and that an eager read with
    # a size guard would be both faster and safer. It is not: over 2000..2002
    # the shipped path peaked at 1578 MB, an eager read at 1596 and a read with
    # no write at all at 1570. The growth was never in this graph -- it was the
    # per-variable HDF5 chunk cache on the READ side, now bounded by
    # `_bounded_hdf5_chunk_cache` above. Streaming stays, and the size argument
    # against eager stands untouched.
    #
    # Cost is one core on a zlib-bound write. `DaskProgress` is unaffected:
    # `dask.local.get_sync` drives the same callback machinery, so the bar
    # still renders (verified, not assumed).
    #
    # Set through `dask.config` rather than passed as `compute(scheduler=...)`
    # so the call signature stays what every caller and fake already expects,
    # and so any compute nested inside `to_netcdf` inherits it too.
    with DaskProgress(f"{clim_source} store"), dask.config.set(scheduler="synchronous"):
        delayed_obj.compute()
    # Release the store handles deterministically rather than leaving them to
    # the garbage collector. Good practice on its own terms.
    #
    # It does NOT silence the "Error in sys.excepthook: / Original exception
    # was:" cascade that follows this rule under Snakemake -- measured, 14 lines
    # before and after. Recorded so nobody retries it: the cascade reproduces
    # ONLY under Snakemake's `script:` execution (0 lines standalone, same data
    # and same tee), and a probe excepthook installed to capture the original
    # exception never fired -- which is itself the diagnosis. By the time these
    # fire, CPython finalization has already torn module globals down, so any
    # excepthook fails and the interpreter prints the bare marker pair. It is
    # post-success noise from interpreter shutdown, not from this workflow.
    ds.close()


def _sliced_time_encoding(stored_time, sliced_time) -> dict:
    """Time encoding a fresh extraction of the sliced window would write.

    Stores encode time either against a fixed source epoch (era5 zarr:
    ``days since 1950-01-02``) or against their own first day (chirps and the
    yearly era5 netCDFs: ``days since 1995-01-01 00:00:00``). The second kind
    moves to the slice's first day, in the same spelling, so the slice holds
    the raw values and attributes a fresh extraction would.
    """
    encoding = {
        key: stored_time.encoding[key]
        for key in ("units", "calendar", "dtype")
        if key in stored_time.encoding
    }
    step, sep, reference = encoding.get("units", "").partition(" since ")
    if sep and pd.Timestamp(reference) == pd.Timestamp(stored_time.values[0]):
        if ":" in reference:
            # xarray inferred these units when no source encoding existed, and
            # spells them with a time part; dropping them lets it infer the
            # slice's units the same way.
            del encoding["units"]
        else:
            # Units carried from a yearly source file; xarray writes an explicit
            # midnight reference as a bare date.
            first = pd.Timestamp(sliced_time.values[0])
            encoding["units"] = f"{step} since {first.strftime('%Y-%m-%d')}"
    return encoding


def write_reused_store(
    store_dir,
    fn_out,
    *,
    starttime,
    endtime,
    clim_source,
    bbox,
    region_sha256,
    region_source,
    slice_start=None,
    cells=None,
    oro_out=None,
    enforce_min_years=True,
):
    """Write the requested cells and window of a covering store as this store.

    ``slice_start`` is the first label a fresh extraction of the request would
    carry (``data_reuse.covering_stores``); it defaults to the stamp of the
    window's first day. The slice ends at the stamp of its last day.
    ``cells`` are the ``(rows, columns)`` slices of the request's output cells
    (``data_reuse.output_cell_slices``); None keeps every cell. The orography
    sidecar is sliced to the same cells. The slice keeps the stored values,
    variable attributes and catalog attributes, takes this project's region
    attributes, and is written with a fresh extraction's encoding, so its
    content digest equals a fresh extraction's whenever the two read the same
    source files.
    """
    store_dir = Path(store_dir)
    with xr.open_dataset(store_dir / "extract_historical.nc") as stored:
        first, last = window_stamps(starttime, endtime)
        if slice_start is not None:
            first = slice_start
        ds = _select_cells(stored, cells).sel(time=slice(first, last))
        # A reused store was not extracted by this job: say "period", and let
        # the `Reusing <store>` row that follows say where it came from.
        _check_window_coverage(
            ds,
            starttime,
            endtime,
            clim_source,
            enforce_min_years=enforce_min_years,
            label="period",
        )
        time_encoding = _sliced_time_encoding(stored["time"], ds["time"])
        # Set on the dataset's own variables: ``ds[name]`` is a new DataArray for
        # an index coordinate, so encoding set there would not reach the write.
        for name in ds.coords:
            variable = ds.variables[name]
            variable.encoding = (
                time_encoding
                if name == "time"
                else {
                    key: variable.encoding[key]
                    for key in ("dtype", "_FillValue")
                    if key in variable.encoding
                }
            )
        ds.attrs["region_bbox"] = [float(value) for value in bbox]
        ds.attrs["region_geojson_sha256"] = region_sha256
        ds.attrs["region_source"] = Path(
            os.path.relpath(region_source, Path(fn_out).parent)
        ).as_posix()
        encoding = {name: {"zlib": True} for name in ds.raster.vars}
        with dask.config.set(scheduler="synchronous"):
            ds.to_netcdf(fn_out, encoding=encoding, mode="w")
    if oro_out is not None:
        with xr.open_dataset(store_dir / "orography.nc") as orography:
            _select_cells(orography, cells).to_netcdf(oro_out, mode="w")


def _select_cells(ds, cells):
    """``ds`` restricted to ``(rows, columns)`` positions; all cells for None."""
    if cells is None:
        return ds
    rows, columns = cells
    return ds.isel({ds.raster.y_dim: rows, ds.raster.x_dim: columns})


def historical_store_record(sm, region):
    """The extraction record a store written by this job carries, or None.

    Shared by both store writers. Reuse sources are read from the config,
    never from params, so they change no rerun decision; see
    ``blueearth_cst/shared/data_reuse.py``.
    """
    from blueearth_cst.experiment.method_revisions import HISTORICAL, method_revision
    from blueearth_cst.shared import data_reuse

    return data_reuse.store_record(
        catalogs=job_catalogs(sm),
        clim_source=sm.params.clim_source,
        forcing_required=getattr(sm.params, "forcing_required", True),
        recipe=normalize_forcing_recipe(
            sm.params.clim_source, getattr(sm.params, "forcing", None)
        ),
        hydrography=sm.params.hydrography,
        region=region,
        starttime=sm.params.starttime,
        endtime=sm.params.endtime,
        method=method_revision(HISTORICAL),
        native_coordinates=getattr(sm.params, "native_coordinates", False),
    )


def admission_failures(sm, region, climate_nc, window=None, record=None):
    """Named historical-admission failures of a store written for this job.

    Shared by both store writers and applied to reused slices; see
    ``blueearth_cst/shared/data_admission.py``. Unit profiles come from the
    resolved bindings in ``record`` when there is one, which cover every
    source the route reads, so no second catalog parse is needed.
    """
    from blueearth_cst.shared.data_admission import admit_historical, catalog_entries

    recipe = normalize_forcing_recipe(
        sm.params.clim_source, getattr(sm.params, "forcing", None)
    )
    forcing_required = getattr(sm.params, "forcing_required", True)
    roles = (
        (recipe.precip_source, recipe.temp_pet_source, recipe.pet_source)
        if forcing_required or recipe.uses_eobs
        else (recipe.precip_source,)
    )
    bindings = (record or {}).get("bindings") or {}
    entries = (
        {name: bindings[name] for name in roles if name is not None}
        if all(bindings.get(name) for name in roles if name is not None)
        else catalog_entries(job_catalogs(sm), roles)
    )
    with xr.open_dataset(climate_nc) as ds:
        return admit_historical(
            ds,
            recipe=recipe,
            forcing_required=forcing_required,
            entries=entries,
            domain=region,
            window=window,
        )


def write_historical_store_record(sm, record) -> None:
    """Write ``record`` with the written store's native-axis box, if any."""
    if record is None:
        return
    from blueearth_cst.shared import data_reuse

    climate_nc = Path(sm.output.climate_nc)
    data_reuse.write_store_record(
        climate_nc.parent, {**record, "box": data_reuse.stored_box(climate_nc)}
    )


def _part(path) -> Path:
    """A sibling path a job writes before publishing it over ``path``."""
    path = Path(path)
    return path.with_name(f".{path.name}.part")


def _slice_covering_store(sm, region, record, parts) -> bool:
    """Write a covering store's slice to ``parts``; report the decision.

    Candidates are this job's own store, the project's other stores and those
    of the reuse sources (``data_reuse.candidate_stores``). The first whose
    record, output cells and window serve the request and whose slice passes
    admission over the current region is used. Opens no catalog source.
    """
    from blueearth_cst.shared import data_reuse

    clim_source = sm.params.clim_source
    if record is None:
        log_row(
            "Store reuse skipped: the catalog is not a YAML file, so the store "
            "cannot be matched",
            module="extract",
            level="WARNING",
        )
        return False
    store_dir = Path(sm.output.climate_nc).parent
    sources = data_reuse.reuse_sources(getattr(sm, "config", None))
    candidates = data_reuse.candidate_stores(store_dir, sources, clim_source)
    reasons: list[str] = []
    window = (sm.params.starttime, sm.params.endtime)
    bbox = tuple(region.total_bounds)
    for store, slice_start, cells, slice_end in data_reuse.covering_stores(
        candidates,
        record,
        bbox=bbox,
        buffer=BUFFER_CELLS,
        starttime=window[0],
        endtime=window[1],
        reasons=reasons,
        needs_sidecar="oro_nc" in parts,
        legacy_identity=data_reuse.legacy_dataset_identity(
            job_catalogs(sm), record["bindings"]
        ),
    ):
        label = reused_store_label(store, parts["climate_nc"])
        write_reused_store(
            store,
            parts["climate_nc"],
            starttime=window[0],
            endtime=window[1],
            clim_source=clim_source,
            bbox=bbox,
            region_sha256=file_sha256(sm.input.region_geojson),
            region_source=sm.input.region_geojson,
            slice_start=slice_start,
            cells=cells,
            oro_out=parts.get("oro_nc"),
            enforce_min_years=getattr(sm.params, "enforce_min_years", True),
        )
        failures = admission_failures(
            sm, region, parts["climate_nc"], (slice_start, slice_end), record
        )
        if failures:
            reasons.append(f"{label}: {'; '.join(failures)}")
            continue
        log_row(
            f"Reusing {label}",
            module="extract",
        )
        return True
    log_row(
        f"No covering {clim_source} store; extracting. Rejected: "
        f"{listed(reasons, limit=3) if reasons else 'none found'}",
        module="extract",
    )
    return False


def reused_store_label(store, climate_nc) -> str:
    """How a ``Reusing`` row names ``store`` for the store writing ``climate_nc``.

    A store beside this one, in the same project's historical root, is named
    by its full path, which ``log_row`` prints as ``<climate>/<store>``; a
    store in another project keeps its ``<trial>/<project>/<store>`` label.
    """
    from blueearth_cst.shared import data_reuse

    own_root = Path(climate_nc).resolve().parent.parent
    store = Path(store).resolve()
    if store.parent == own_root:
        return store.as_posix()
    return f"{data_reuse.project_label(store)}/{store.name}"


def _slice_prepared_store(sm, region, parts) -> dict:
    """Admit the forcing set's prepared store and write its slice to ``parts``.

    A prepared store (``climate.forcings.<name>.prepared_store_dir``) has no
    toolbox lineage, so no record or revision is consulted: it is admitted by
    the historical contract alone (``data_admission.admit_prepared_store``),
    over the current region's output cells and the window, then sliced and
    re-stamped like a reused store. Returns its external record. Raises
    ValueError naming every failed check; no catalog source is read.
    """
    from blueearth_cst.shared import data_reuse
    from blueearth_cst.shared.data_admission import (
        admit_prepared_store,
        historical_variables,
    )

    prepared = Path(sm.params.prepared_store_dir)
    climate_nc = prepared / "extract_historical.nc"
    if not climate_nc.is_file():
        raise FileNotFoundError(f"prepared store {prepared} holds no {climate_nc.name}")
    recipe = normalize_forcing_recipe(
        sm.params.clim_source, getattr(sm.params, "forcing", None)
    )
    forcing_required = getattr(sm.params, "forcing_required", True)
    window = (sm.params.starttime, sm.params.endtime)
    bbox = tuple(region.total_bounds)
    failures = []
    if "oro_nc" in parts and not (prepared / "orography.nc").is_file():
        failures.append("variables: orography.nc missing beside the store")
    variables = historical_variables(recipe, forcing_required)
    with xr.open_dataset(climate_nc) as stored:
        missing = sorted(set(variables) - set(stored.data_vars))
        rows, columns, reason = data_reuse.output_cell_slices(
            stored, bbox, BUFFER_CELLS
        )
        times = pd.DatetimeIndex(stored["time"].values)
    if missing:
        failures.append(f"variables: missing {missing}")
    if reason is not None:
        failures.append(f"coverage: {reason}")
    # A store labels each day at its end (`interval_end`), so the window's days
    # are the stamps one day later, through the day after the window.
    slice_start, slice_end = window_stamps(*window)
    if times.empty or times[0] > slice_start or times[-1] < slice_end:
        held = f"{times[0].date()}..{times[-1].date()}" if len(times) else "none"
        failures.append(
            f"coverage: holds stamps {held}, needs {slice_start.date()}.."
            f"{slice_end.date()} for days {window[0][:10]}..{window[1][:10]}"
        )
    if failures:
        raise ValueError(
            f"prepared store {prepared} fails historical admission: "
            + "; ".join(failures)
        )
    write_reused_store(
        prepared,
        parts["climate_nc"],
        starttime=window[0],
        endtime=window[1],
        clim_source=sm.params.clim_source,
        bbox=bbox,
        region_sha256=file_sha256(sm.input.region_geojson),
        region_source=sm.input.region_geojson,
        slice_start=str(slice_start),
        cells=(rows, columns),
        oro_out=parts.get("oro_nc"),
        enforce_min_years=getattr(sm.params, "enforce_min_years", True),
    )
    with xr.open_dataset(parts["climate_nc"]) as sliced:
        failures = admit_prepared_store(
            sliced,
            recipe=recipe,
            forcing_required=forcing_required,
            domain=region,
            window=(str(slice_start), str(slice_end)),
        )
    if failures:
        raise ValueError(
            f"prepared store {prepared} fails historical admission: "
            + "; ".join(failures)
        )
    record = data_reuse.external_store_record(
        prepared_store_dir=prepared,
        clim_source=sm.params.clim_source,
        forcing_required=forcing_required,
        recipe=recipe,
        hydrography=sm.params.hydrography,
        region=region,
        starttime=window[0],
        endtime=window[1],
    )
    log_row(
        f"External data: admitted prepared store {prepared} for "
        f"{window[0][:10]}..{window[1][:10]} (unknown lineage, no method revision)",
        module="extract",
    )
    return record


def run_store_job(sm, extract) -> None:
    """Publish this job's store from a covering store, else by extraction.

    The single job body of both store writers. ``extract(sm, region,
    climate_nc, oro_nc)`` reads the catalog sources into the given paths; it
    runs only when no candidate serves the request, so a rerun after a script
    edit or a region change inside the stored cells opens no source. Every
    store file is written beside its target and replaced into place, so the
    store Snakemake kept (``update()``) stays intact until its replacement is
    complete and admitted; every output, including the mask rewritten from the
    current region, gets a new mtime. The record is removed before the
    replacement and written last, so it never describes other contents.
    """
    from blueearth_cst.shared import data_reuse

    region = read_region(sm.input.region_geojson)
    prepared = getattr(sm.params, "prepared_store_dir", None)
    record = None if prepared else historical_store_record(sm, region)
    outputs = {"climate_nc": sm.output.climate_nc}
    if getattr(sm.output, "oro_nc", None):
        outputs["oro_nc"] = sm.output.oro_nc
    parts = {name: _part(path) for name, path in outputs.items()}
    try:
        if prepared:
            record = _slice_prepared_store(sm, region, parts)
        elif not _slice_covering_store(sm, region, record, parts):
            extract(sm, region, parts["climate_nc"], parts.get("oro_nc"))
            failures = admission_failures(
                sm, region, parts["climate_nc"], record=record
            )
            if failures:
                raise ValueError(
                    f"{sm.params.clim_source} store fails historical admission: "
                    + "; ".join(failures)
                )
        record_path = Path(sm.output.climate_nc).parent / data_reuse.RECORD_RELPATH
        record_path.unlink(missing_ok=True)
        for name, path in outputs.items():
            os.replace(parts[name], path)
    finally:
        for part in parts.values():
            part.unlink(missing_ok=True)
    # Which of the stored cells the CURRENT region touches. Written here rather
    # than derived by the consumer because this is the only place holding both
    # the grid and the region polygon, and because R has no geometry library in
    # this env (no sf/terra/sp).
    write_basin_cell_mask(sm.output.climate_nc, region, sm.output.basin_cells)
    write_historical_store_record(sm, record)


def _extract_from_sources(sm, region, climate_nc, oro_nc) -> None:
    """The default writer's extraction: ``prep_historical_climate``."""
    prep_historical_climate(
        region_fn=None,
        fn_out=climate_nc,
        data_libs=job_catalogs(sm),
        clim_source=sm.params.clim_source,
        starttime=sm.params.starttime,
        endtime=sm.params.endtime,
        bbox=tuple(region.total_bounds),
        # Absent outside the chirps/chirps_global branch, where the spec
        # declares no oro_nc output.
        oro_out=oro_nc,
        # Already in the store spec's params for the delineation edge; the
        # chirps branch reads its DEM from the same entry.
        hydrography=sm.params.hydrography,
        region_sha256=file_sha256(sm.input.region_geojson),
        region_source=sm.input.region_geojson,
        # Absent everywhere except wf0's extra `candidate_sources`.
        # `climate_store_rule` omits the param entirely when the floor is
        # enforced, so every pre-existing declaration keeps its params.
        enforce_min_years=getattr(sm.params, "enforce_min_years", True),
        forcing_required=getattr(sm.params, "forcing_required", True),
        forcing=getattr(sm.params, "forcing", None),
        required_domain=region,
        # A default-route forcing store reads the source extracts it declares
        # as inputs instead of the datasets (t069).
        source_extracts={
            name[len("extract_") :]: path
            for name, path in (
                sm.input.items()
                if hasattr(sm.input, "items")
                else vars(sm.input).items()
            )
            if name.startswith("extract_")
        },
        native_coordinates=getattr(sm.params, "native_coordinates", False),
    )


if __name__ == "__main__":
    if "snakemake" in globals():
        sm = globals()["snakemake"]
        from blueearth_cst.shared.snake_utils import tee_to_log

        with tee_to_log(sm.log[0]):
            run_store_job(sm, _extract_from_sources)
    else:
        # Standalone demo (no Snakemake). Point the paths and the region at your
        # own project before running; the shape mirrors the rule above.
        demo_dir = join(os.getcwd(), "_climate_store_demo")
        demo_gdf = delineate_region(
            "{'subbasin': [9.666, 0.4476], 'uparea': 100}",
            "deltares_data",
            region_out=join(demo_dir, "region.geojson"),
        )
        prep_historical_climate(
            region_fn=None,
            fn_out=join(demo_dir, "extract_historical.nc"),
            data_libs="deltares_data",
            clim_source="era5",
            starttime="2000-01-01T00:00:00",
            endtime="2020-12-31T00:00:00",
            bbox=tuple(demo_gdf.total_bounds),
        )
