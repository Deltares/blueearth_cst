"""Trace a catalog hydrography source on its native grid for display."""

from pathlib import Path


def prepare_display_rivers(
    data_catalogs, region_path, output_path, *, source, river_uparea_km2
):
    """Use the source's upstream area in km² to select reaches inside the region."""
    from hydromt import DataCatalog
    from hydromt.error import NoDataException
    from hydromt.gis import flw

    from blueearth_cst.spatial.products import (
        RIVER_ORDER_COLUMN,
        _region_geometry,
        derive_river_network,
    )

    catalog = DataCatalog(data_libs=list(data_catalogs))
    region = _region_geometry(region_path)
    try:
        hydrography = catalog.get_rasterdataset(
            source,
            geom=region,
            buffer=1,
            variables=["flwdir", "uparea"],
            single_var_as_array=False,
        )
        if hydrography is None:
            raise ValueError("the catalog returned no data in the project region")
        with hydrography:
            region = region.to_crs(hydrography.raster.crs)
            inside = hydrography.raster.geometry_mask(region)
            flow = flw.flwdir_from_da(hydrography["flwdir"], mask=False)
            upstream_area = hydrography["uparea"].raster.mask_nodata()
            river_mask = inside & (upstream_area >= river_uparea_km2)
            river_mask.attrs["upstream_area_threshold_km2"] = river_uparea_km2
            stream_grid = hydrography.assign(
                river_mask=river_mask, upstream_area=upstream_area
            )
            rivers = derive_river_network(stream_grid, flow)
        rivers = rivers.clip(region.to_crs(rivers.crs), keep_geom_type=True)
        if rivers.empty:
            raise ValueError("no river lines intersect the project region")
    except (KeyError, NoDataException, ValueError) as error:
        raise ValueError(f"plotting.river_hydrography {source!r}: {error}") from error

    rivers["source"] = source
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rivers[[RIVER_ORDER_COLUMN, "source", "geometry"]].to_file(output_path, index=False)


if __name__ == "__main__" and "snakemake" in globals():
    from blueearth_cst.shared.snake_utils import tee_to_log

    sm = globals()["snakemake"]
    with tee_to_log(sm.log[0]):
        prepare_display_rivers(
            sm.input.data_catalogs,
            sm.input.region,
            sm.output[0],
            source=sm.params.source,
            river_uparea_km2=sm.params.river_uparea_km2,
        )
