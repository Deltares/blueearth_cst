"""Build a historical climate store when E-OBS supplies either forcing role."""

import os
from pathlib import Path

import dask
import hydromt

from blueearth_cst.climate_analysis.extract_historical_climate import (
    _bounded_hdf5_chunk_cache,
    _check_window_coverage,
    _coerce_store_dtypes,
    _extract_recipe_fields,
    _normalize_precip_units,
    _stamp_catalog_metadata,
    admit_written_store,
    historical_store_record,
    read_region,
    write_basin_cell_mask,
    write_historical_store_record,
)
from blueearth_cst.shared.forcing_data import validate_canonical_units
from blueearth_cst.shared.forcing_recipe import normalize_forcing_recipe
from blueearth_cst.shared.forcing_sources import EOBS_EXTENT, EOBS_RADIATION_EXTENT
from blueearth_cst.shared.provenance import file_sha256
from blueearth_cst.shared.snake_utils import tee_to_log
from blueearth_cst.shared.wf3_science import job_catalogs


def _role_bounds(recipe, bbox):
    """Require the basin to fit the extent of every E-OBS role."""
    extent = (
        EOBS_RADIATION_EXTENT
        if recipe.temp_pet_source == "eobs" and "kin" in recipe.companion_variables
        else EOBS_EXTENT
    )
    west, south, east, north = extent
    if not (
        west <= bbox[0] <= bbox[2] <= east and south <= bbox[1] <= bbox[3] <= north
    ):
        raise ValueError(f"E-OBS coverage {extent} does not contain basin {bbox}")
    return extent


@_bounded_hdf5_chunk_cache
def extract_eobs_store(sm):
    """Extract, validate and write the named rule outputs."""
    params = sm.params
    recipe = normalize_forcing_recipe(
        params.clim_source, getattr(params, "forcing", None)
    )
    region_path = Path(sm.input.region_geojson)
    region = read_region(region_path)
    bbox = tuple(float(bound) for bound in region.total_bounds)
    extent = _role_bounds(recipe, bbox)
    sources = hydromt.DataCatalog(data_libs=job_catalogs(sm))
    catalog = hydromt.DataCatalog()
    for source in dict.fromkeys(
        (
            recipe.precip_source,
            recipe.temp_pet_source,
            recipe.pet_source,
            recipe.orography_source
            if recipe.is_mixed and recipe.temp_correction
            else None,
            params.hydrography if recipe.is_mixed else None,
        )
    ):
        if source is not None:
            catalog.add_source(source, sources.get_source(source))
    start, end = params.starttime, params.endtime
    output = Path(sm.output.climate_nc)
    with dask.config.set(scheduler="synchronous"):
        try:
            dataset = _extract_recipe_fields(
                catalog,
                recipe,
                bbox=bbox,
                requested=(start, end),
                hydrography=params.hydrography,
                oro_out=getattr(sm.output, "oro_nc", None),
                domain=region,
            )
        except (KeyError, OSError, ValueError) as error:
            raise ValueError(
                f"E-OBS recipe {recipe.precip_source}/{recipe.temp_pet_source}, "
                f"E-OBS coverage {extent}: {error}"
            ) from error
        try:
            variables = []
            if recipe.precip_source == "eobs":
                variables.append("precip")
                if dataset.precip.attrs.get("units") == "mm":
                    dataset.precip.attrs["units"] = "mm d**-1"
            if recipe.temp_pet_source == "eobs":
                variables.extend(recipe.companion_variables)
                for name in ("temp", "temp_min", "temp_max"):
                    if (
                        name in dataset
                        and dataset[name].attrs.get("units") == "Celsius"
                    ):
                        dataset[name].attrs["units"] = "degC"
            validate_canonical_units(dataset, variables, source="eobs")
            _check_window_coverage(
                dataset,
                start,
                end,
                params.clim_source,
                enforce_min_years=getattr(params, "enforce_min_years", True),
            )
            dataset = _coerce_store_dtypes(
                _stamp_catalog_metadata(dataset, catalog, params.clim_source)
            )
            dataset = _normalize_precip_units(dataset, params.clim_source)
            dataset.attrs.update(
                region_bbox=list(bbox),
                region_geojson_sha256=file_sha256(region_path),
                region_source=Path(
                    os.path.relpath(region_path, output.parent)
                ).as_posix(),
            )
            dataset.to_netcdf(
                output, encoding={name: {"zlib": True} for name in dataset.raster.vars}
            )
        finally:
            dataset.close()
    admit_written_store(sm, region)
    write_basin_cell_mask(output, region, sm.output.basin_cells)


if __name__ == "__main__":
    sm = snakemake  # noqa: F821
    with tee_to_log(sm.log[0]):
        record = historical_store_record(sm, read_region(sm.input.region_geojson))
        extract_eobs_store(sm)
        write_historical_store_record(sm, record)
