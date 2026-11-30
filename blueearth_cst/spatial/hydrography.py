"""Prepare model-neutral hydrography and topography on the analysis grid."""

from __future__ import annotations

import math

import geopandas as gpd
import numpy as np
import pyflwdir
import xarray as xr
from hydromt.gis import flw
from pyflwdir import FlwdirRaster, core_d8, gis_utils

from blueearth_cst.shared.snake_utils import log_row

# Relative difference between the delineated polygon and the upscaled network
# basin above which the console reports the area change.
_AREA_CHANGE_REPORT_TOLERANCE = 0.01


def _validate_source(source_ds: xr.Dataset) -> None:
    """Validate the minimum hydrography source contract."""
    missing = sorted({"flwdir", "elevtn"}.difference(source_ds.data_vars))
    if missing:
        raise ValueError(f"hydrography source is missing variables: {missing}")
    if source_ds.raster.crs is None:
        raise ValueError("hydrography source has no CRS")
    if any(size < 2 for size in source_ds.raster.shape):
        raise ValueError("hydrography source must contain at least 2 cells per axis")


def _target_resolution(source_ds: xr.Dataset, requested: float) -> tuple[float, int]:
    """Resolve target resolution and integer upscale ratio."""
    source_resolution = abs(float(source_ds.raster.res[0]))
    ratio = requested / source_resolution
    if ratio < 0.75:
        raise ValueError(
            f"target resolution {requested} is finer than hydrography resolution "
            f"{source_resolution}"
        )
    if 0.75 <= ratio < 1.25:
        return source_resolution, 1
    integer_ratio = int(round(ratio))
    if not math.isclose(ratio, integer_ratio, rel_tol=0.0, abs_tol=0.05):
        raise ValueError(
            "target resolution must be an integer multiple of the hydrography "
            f"resolution; got ratio {ratio:.6g}"
        )
    return source_resolution * integer_ratio, integer_ratio


def _slope_from_elevation(elevation: xr.DataArray) -> xr.DataArray:
    """Derive non-negative land-surface slope while preserving raster metadata."""
    nodata = elevation.raster.nodata
    if nodata is None:
        nodata = -9999.0
    crs = elevation.raster.crs
    values = pyflwdir.dem.slope(
        elevtn=elevation.values,
        nodata=nodata,
        latlon=bool(crs.is_geographic),
        transform=elevation.raster.transform,
    )
    slope = xr.DataArray(
        values,
        coords=elevation.raster.coords,
        dims=elevation.raster.dims,
        name="slope",
    )
    slope.raster.set_crs(crs)
    slope.raster.set_nodata(nodata)
    return slope


def _topography(
    source_ds: xr.Dataset, grid: xr.DataArray, active_mask: xr.DataArray
) -> xr.Dataset:
    """Resample elevation and slope to the analysis grid."""
    elevation = source_ds["elevtn"]
    slope = (
        source_ds["lndslp"]
        if "lndslp" in source_ds
        else _slope_from_elevation(elevation)
    )
    topo = xr.merge(
        [
            elevation.raster.reproject_like(grid, method="average").rename("elevation"),
            slope.raster.reproject_like(grid, method="average").rename("slope"),
        ]
    )
    topo["elevation"] = topo["elevation"].where(active_mask, -9999.0)
    topo["slope"] = topo["slope"].clip(min=0).where(active_mask, -9999.0)
    topo["elevation"].attrs.update(
        long_name="mean land-surface elevation", units="m", _FillValue=-9999.0
    )
    topo["slope"].attrs.update(
        long_name="mean land-surface slope", units="m m-1", _FillValue=-9999.0
    )
    return topo


def _feature_labels(grid: xr.Dataset, region_geom: gpd.GeoDataFrame) -> np.ndarray:
    """Label grid cells by the 1-based position of the region feature holding them."""
    labels = np.zeros(grid.raster.shape, dtype="int32")
    for position, geometry in enumerate(region_geom.geometry, start=1):
        feature = gpd.GeoDataFrame(geometry=[geometry], crs=region_geom.crs)
        inside = grid.raster.geometry_mask(feature).values.astype(bool)
        if (inside & (labels > 0)).any():
            raise ValueError("resolved parent basins occupy the same grid cells")
        labels[inside] = position
    return labels


def _upscale_to_parent_outlets(
    clipped: xr.Dataset, fine_labels: np.ndarray, scale_ratio: int, method: str
) -> tuple[xr.DataArray, np.ndarray]:
    """Upscale flow directions and delineate each parent basin on the coarse network.

    Reproduces the HydroMT-Wflow plugin's ``workflows.hydrography`` (plugin
    1.0.2, ``workflows/basemaps.py`` lines 135-175) for a basin region: each parent's
    fine outlet becomes a pit carrying the highest upstream area, so IHU keeps
    it as the outlet pixel of its coarse cell; every coarse pit whose subgrid
    outlet pixel lies inside a parent's fine mask then defines that parent's
    basin as the coarse cells draining to it. The fine outlet is the parent's
    highest-upstream-area cell, which is the snapped outlet when the polygon
    was delineated from this hydrography.

    Returns the upscaled D8 grid and coarse parent labels (0 outside basins).
    """
    flwdir = flw.flwdir_from_da(clipped["flwdir"], mask=False)
    if "uparea" in clipped:
        uparea = np.array(clipped["uparea"].values, copy=True)
    else:
        uparea = flwdir.upstream_area("km2")
    ranked_uparea = np.where(np.isfinite(uparea), uparea, -np.inf).ravel()
    outlets = np.array(
        [
            cells[np.argmax(ranked_uparea[cells])]
            for cells in (
                np.flatnonzero(fine_labels.ravel() == label)
                for label in np.unique(fine_labels[fine_labels > 0])
            )
        ],
        dtype=np.int64,
    )
    flwdir.add_pits(idxs=outlets)
    uparea.flat[outlets] = ranked_uparea.max() + 1.0
    upscale_input = clipped[["flwdir"]].assign(uparea=(clipped.raster.dims, uparea))
    upscaled, coarse_flwdir = flw.upscale_flwdir(
        upscale_input,
        flwdir=flwdir,
        scale_ratio=scale_ratio,
        method=method,
        uparea_name="uparea",
        flwdir_name="flwdir",
    )
    pits = coarse_flwdir.idxs_pit
    outlet_pixels = upscaled["idx_out"].values.ravel()[pits]
    has_pixel = outlet_pixels >= 0
    pit_labels = np.zeros(pits.size, dtype="int32")
    pit_labels[has_pixel] = fine_labels.ravel()[outlet_pixels[has_pixel]]
    in_parent = pit_labels > 0
    if not in_parent.any():
        raise ValueError(
            "no parent basin outlet remains on the upscaled flow network; "
            "try a finer basin.resolution"
        )
    coarse_labels = coarse_flwdir.basins(
        idxs=pits[in_parent], ids=pit_labels[in_parent]
    ).astype("int32")
    return upscaled, coarse_labels


def prepare_hydrography(
    source_ds: xr.Dataset,
    region_geom: gpd.GeoDataFrame,
    resolution: float,
    river_uparea_km2: float,
    upscale_method: str = "ihu",
) -> tuple[xr.Dataset, FlwdirRaster]:
    """Create neutral D8, accumulation, river, elevation, and slope layers.

    Flow direction is emitted in ArcGIS D8 encoding. Wflow-specific LDD names
    and parameter maps are intentionally absent from this product.

    At the hydrography resolution the active basin is the region polygon. On a
    coarser grid it is the set of cells draining to each parent's outlet on the
    upscaled network (see ``_upscale_to_parent_outlets``), so it differs from
    the polygon at the edges. ``basin_id`` labels each cell by the 1-based
    position of its ``region_geom`` feature; ``products._parent_basins``
    replaces those labels with the persisted basin identities.
    """
    _validate_source(source_ds)
    if region_geom.empty:
        raise ValueError("region geometry is empty")
    if region_geom.crs is None:
        raise ValueError("region geometry has no CRS")
    if region_geom.crs != source_ds.raster.crs:
        region_geom = region_geom.to_crs(source_ds.raster.crs)
    if resolution <= 0 or river_uparea_km2 <= 0:
        raise ValueError("resolution and river_uparea_km2 must be > 0")

    resolved_resolution, scale_ratio = _target_resolution(source_ds, resolution)
    # The caller reads the source with an upstream-context buffer. The emitted
    # contract itself is clipped to the resolved basin extent: retaining that
    # read buffer here would enlarge the analysis grid by ten cells per side
    # and make it disagree with HydroMT-Wflow's basin grid.
    clipped = source_ds.raster.clip_geom(region_geom, align=resolved_resolution)
    source_mask = clipped.raster.geometry_mask(region_geom)
    if not bool(source_mask.any()):
        raise ValueError("region geometry selects no hydrography cells")
    fine_labels = _feature_labels(clipped, region_geom)

    polygon_area_km2 = None
    if scale_ratio == 1:
        parent_labels = fine_labels
        flwdir_out = flw.flwdir_from_da(clipped["flwdir"], mask=source_mask)
        flow_grid = xr.DataArray(
            flwdir_out.to_array(ftype="d8"),
            coords=clipped.raster.coords,
            dims=clipped.raster.dims,
            name="flow_direction",
        )
        flow_grid.raster.set_crs(clipped.raster.crs)
        active_mask = source_mask.astype(bool)
    else:
        upscaled, parent_labels = _upscale_to_parent_outlets(
            clipped, fine_labels, scale_ratio, upscale_method
        )
        upscaled.raster.set_crs(clipped.raster.crs)
        active_mask = xr.DataArray(
            parent_labels > 0, coords=upscaled.raster.coords, dims=upscaled.raster.dims
        )
        flwdir_out = flw.flwdir_from_da(upscaled, ftype="d8", mask=active_mask)
        fine_cell_area = gis_utils.area_grid(
            clipped.raster.transform,
            clipped.raster.shape,
            latlon=bool(clipped.raster.crs.is_geographic),
            unit="km2",
        )
        polygon_area_km2 = float(fine_cell_area[source_mask.values].sum())
        flow_grid = xr.DataArray(
            flwdir_out.to_array(ftype="d8"),
            coords=upscaled.raster.coords,
            dims=upscaled.raster.dims,
            name="flow_direction",
        )
        flow_grid.raster.set_crs(clipped.raster.crs)

    flow_values = np.where(active_mask.values, flow_grid.values, core_d8._mv).astype(
        "uint8"
    )
    flow_grid = xr.DataArray(
        flow_values,
        coords=flow_grid.raster.coords,
        dims=flow_grid.raster.dims,
        name="flow_direction",
        attrs={
            "long_name": "local drainage direction",
            "units": "1",
            "encoding": "ArcGIS D8 (1,2,4,8,16,32,64,128; pit=0)",
            "_FillValue": core_d8._mv,
        },
    )
    flow_grid.raster.set_crs(clipped.raster.crs)
    flow_grid.raster.set_nodata(core_d8._mv)

    upstream_area = flwdir_out.upstream_area("km2").astype("float32")
    accumulation = flwdir_out.upstream_area("cell").astype("int32")
    stream_order = flwdir_out.stream_order().astype("uint8")
    mask_values = active_mask.values.astype(bool)
    output_ds = flow_grid.to_dataset()
    output_ds["upstream_area"] = xr.DataArray(
        np.where(mask_values, upstream_area, -9999.0),
        coords=flow_grid.raster.coords,
        dims=flow_grid.raster.dims,
        attrs={
            "long_name": "upstream contributing area",
            "units": "km2",
            "_FillValue": -9999.0,
        },
    )
    output_ds["flow_accumulation"] = xr.DataArray(
        np.where(mask_values, accumulation, 0),
        coords=flow_grid.raster.coords,
        dims=flow_grid.raster.dims,
        attrs={
            "long_name": "upstream contributing cell count",
            "units": "cell",
            "_FillValue": 0,
        },
    )
    cell_area = gis_utils.area_grid(
        flow_grid.raster.transform,
        flow_grid.raster.shape,
        latlon=bool(flow_grid.raster.crs.is_geographic),
        unit="km2",
    )
    output_ds["cell_area"] = xr.DataArray(
        np.where(mask_values, cell_area, -9999.0).astype("float32"),
        coords=flow_grid.raster.coords,
        dims=flow_grid.raster.dims,
        attrs={"long_name": "grid-cell area", "units": "km2", "_FillValue": -9999.0},
    )
    if polygon_area_km2 is not None:
        network_area_km2 = float(cell_area[mask_values].sum())
        change = network_area_km2 / polygon_area_km2 - 1.0
        if abs(change) > _AREA_CHANGE_REPORT_TOLERANCE:
            log_row(
                f"Basin area on upscaled flow network: {network_area_km2:,.0f} km² "
                f"vs {polygon_area_km2:,.0f} km² delineated ({change:+.1%})",
                module="spatial",
            )
    output_ds["river_order"] = xr.DataArray(
        np.where(mask_values, stream_order, 0),
        coords=flow_grid.raster.coords,
        dims=flow_grid.raster.dims,
        attrs={"long_name": "Strahler stream order", "units": "1", "_FillValue": 0},
    )
    output_ds["river_mask"] = xr.DataArray(
        (mask_values & (upstream_area >= river_uparea_km2)).astype("uint8"),
        coords=flow_grid.raster.coords,
        dims=flow_grid.raster.dims,
        attrs={
            "long_name": "analysis river mask",
            "units": "1",
            "_FillValue": 0,
            "upstream_area_threshold_km2": float(river_uparea_km2),
        },
    )
    output_ds = xr.merge(
        [output_ds, _topography(clipped, flow_grid, active_mask)], compat="override"
    )
    # Last, so the persisted identities that replace these labels keep their
    # variable position in the written products.
    output_ds["basin_id"] = xr.DataArray(
        np.where(mask_values, parent_labels, 0).astype("int32"),
        coords=flow_grid.raster.coords,
        dims=flow_grid.raster.dims,
        attrs={
            "long_name": "parent basin label (1-based region feature position)",
            "units": "1",
            "_FillValue": 0,
        },
    )
    active_rows, active_cols = np.where(active_mask.values)
    output_ds = output_ds.isel(
        {
            active_mask.raster.y_dim: slice(
                int(active_rows.min()), int(active_rows.max()) + 1
            ),
            active_mask.raster.x_dim: slice(
                int(active_cols.min()), int(active_cols.max()) + 1
            ),
        }
    )
    output_ds.raster.set_crs(clipped.raster.crs)
    output_ds.attrs.update(
        spatial_contract="blueearth-cst-spatial-v1",
        flow_direction_encoding="ArcGIS D8",
        resolution=float(abs(output_ds.raster.res[0])),
    )
    final_mask = output_ds["flow_direction"] != core_d8._mv
    flwdir_out = flw.flwdir_from_da(
        output_ds["flow_direction"], ftype="d8", mask=final_mask
    )
    return output_ds, flwdir_out
