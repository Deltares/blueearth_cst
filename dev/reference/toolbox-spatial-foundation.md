# Shared spatial foundation

Last updated: 2026-11-30

Use this reference when changing the shared region, spatial products or location identities. The
[architecture reference](toolbox-architecture.md) explains workflow responsibilities; the
[workflow map](toolbox-workflow-map.md) locates rules and consumers.

## Shared region and product ownership

The project region comes from `basin` settings and the project data catalog. Model-free climate
extraction, projection analysis and spatial products use that region; they must not obtain their
extent from a built Wflow model. [`delineate_region.py`](../../blueearth_cst/spatial/delineate_region.py) owns region creation. The rule tracks the resolved hydrography and basin-index readers independently of catalog archive paths and unrelated entries.

The vector stage produces basins, subbasins, rivers and a location registry. WF1 adds the thematic
land and soil rasters needed to parameterize Wflow. Keep the shared region and vector producers
independent of thematic inputs they do not consume. The implementations are
[`delineate_spatial_units.py`](../../blueearth_cst/spatial/delineate_spatial_units.py) and
[`products.py`](../../blueearth_cst/spatial/products.py); the [WF1 reference](wf1-model-construction.md)
owns model construction.

`hydrography.nc` carries the grid stack between vector and thematic stages. Preserve its identifier
types and nodata semantics when reading it. It is deliberately absent from the model-input
`spatial_catalog.yml`: the thematic writer alone publishes the complete catalog, so the vector and
thematic stages never write competing versions. The writer is
[`prepare_spatial_maps.py`](../../blueearth_cst/spatial/prepare_spatial_maps.py), using `products.py`.

## Spatial identities and controls

[`identity.py`](../../blueearth_cst/spatial/identity.py) assigns stable basin, subbasin and location
identifiers and checks their capacity. Basin IDs follow area and outlet-grid ordering; subbasin and
location IDs remain deterministic under input row reordering. Do not duplicate the encoding in another
registry or substitute positional model labels for these persisted IDs. Changing capacity requires an
identity-format migration: the current format allows at most 99 local subbasins per parent basin and
nine additional, non-primary locations per subbasin.

The foundation resolves each parent basin independently and requires it to drain to one outlet on the analysis grid. At the hydrography resolution the parent mask is the delineated polygon. On a coarser grid, [`hydrography.py`](../../blueearth_cst/spatial/hydrography.py) derives it from the upscaled network with the HydroMT-Wflow rule (`workflows.hydrography` in the plugin's `basemaps.py`): each parent's fine outlet, its highest-upstream-area cell, is burned in as a pit before IHU upscaling, and the parent is every coarse cell draining to the coarse pit whose subgrid outlet lies in its polygon. The mask therefore departs from the polygon at the edges; the build logs both areas when they differ by more than 1%. `test_upscaled_parent_basins_follow_the_flow_network` compares the mask with the plugin's own workflow. If a parent still has multiple outlets, the spatial build reports the parent, grid resolution and outlet count before snapping controls or building Wflow. Check the parent geometry or try a finer `basin.resolution` supported by the hydrography source.

The foundation snaps configured controls to the analysis river network. Automatic partitioning supplies a fallback where controls do not prescribe a split.
`basin.delineation.max_subbasins` limits each automatic parent partition separately; it is not a
project-wide total. [`spatial/config.py`](../../blueearth_cst/spatial/config.py) validates that ceiling,
snap tolerance and river threshold. The project config and
[`advanced_settings.yml`](../../config/advanced_settings.yml) own admitted values and defaults.
The [WF1 output mapping](wf1-model-construction.md#outputs-and-consumers) explains how model gauge
positions connect back to these identifiers.

## Basin maps

The shared overview reads rainfall station coordinates from `observations.met_stations.stations_path` and discharge station IDs from the header of `observations.river_discharge.path`. Discharge IDs identify existing reporting locations on the routing grid. The overview retains the overlay inputs in `_engine/plots/observation_points.json` for thematic maps and offline figure rendering. Projects with neither observation source show the usual outlet and points of interest.

WF0 and WF1 share the basin overview rule. It renders `elevation_basin.png` and `subbasins.png` from the elevation and subbasin identifier grids in `hydrography.nc` and the shared vector overlays. WF1 also plots land cover, leaf area and soils from `spatial_maps.nc`. Both map rules write their own caption records. `write_spatial_figure_index` alone publishes the combined titles and captions in the workflow DAG, keeping existing thematic entries during a WF0-only run.

Draw the basin-area map from the shared spatial foundation, not from `staticmaps.nc` or a
model-dependent geometry copy. [`products.py`](../../blueearth_cst/spatial/products.py) clips physical
waterbody layers from catalog sources and handles empty or missing layers. Wflow retains its own
waterbody filtering and setup. [`plot_spatial_maps.py`](../../blueearth_cst/shared/plot_spatial_maps.py)
reads the spatial products; [CST style](../../blueearth_cst/plotting/docs/cst-style.md) owns layout and
export conventions.

## Verification entry points

Use [`test_spatial_identity.py`](../../tests/test_spatial_identity.py) for stable identifiers and
capacity, [`test_spatial_config.py`](../../tests/test_spatial_config.py) for configuration bounds,
[`test_spatial_products.py`](../../tests/test_spatial_products.py) for products, and
[`test_spatial_units_rule.py`](../../tests/test_spatial_units_rule.py) for shared rule inputs.
[`test_cross_workflow_inputs.py`](../../tests/test_cross_workflow_inputs.py) checks dependency direction.
Choose affected checks through the [validation ladder](dev-validation.md); these tests do not by
themselves establish performance or adequacy for a new basin.
