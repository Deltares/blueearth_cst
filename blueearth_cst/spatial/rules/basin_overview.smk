"""Shared project basin figures and their published figure inventories."""

from blueearth_cst.shared.plot_spatial_maps import (
    BASIN_OVERVIEW_RECORD_FILE,
    DISPLAY_RIVERS_FILE,
    OBSERVATION_POINTS_FILE,
)

BASIN_SPATIAL_DIR = SPATIAL_UNITS.spatial_dir
BASIN_PLOTS_DIR = f"{BASIN_SPATIAL_DIR}/plots"
BASIN_OVERVIEW_RECORD = f"{BASIN_SPATIAL_DIR}/{BASIN_OVERVIEW_RECORD_FILE}"
THEMATIC_FIGURE_RECORD = f"{BASIN_SPATIAL_DIR}/_engine/plots/thematic_maps.json"
# The script path is relative to this include under spatial/rules/.
SPATIAL_PLOT_SCRIPT = "../../shared/plot_spatial_maps.py"
SPATIAL_PLOT_CODE_DIGEST = {
    path: text_sha256(Path(workflow.basedir) / path)
    for path in ("blueearth_cst/plotting/prepared_maps.py", "blueearth_cst/shared/map_frames.py")
}
SPATIAL_OVERLAYS = {
    name: SPATIAL_UNITS.outputs[name]
    for name in ("basins", "subbasins", "rivers", "locations")
}
DISPLAY_RIVERS_PATH = f"{BASIN_SPATIAL_DIR}/{DISPLAY_RIVERS_FILE}"
DISPLAY_RIVERS = [DISPLAY_RIVERS_PATH] if display_river_hydrography is not None else []
_observations = get_config(config, "observations", {}) or {}
_rain_stations = (_observations.get("met_stations") or {}).get("stations_path")
_discharge_series = (_observations.get("river_discharge") or {}).get("path")
BASIN_OBSERVATION_POINTS = f"{BASIN_SPATIAL_DIR}/{OBSERVATION_POINTS_FILE}"


if DISPLAY_RIVERS:
    rule prepare_display_rivers:
        message: PREPARE_DISPLAY_RIVERS.banner()
        input:
            region = SPATIAL_UNITS.inputs["region_geojson"],
            data_catalogs = SPATIAL_UNITS.inputs["data_catalogs"],
        output:
            DISPLAY_RIVERS_PATH,
        params:
            source = display_river_hydrography,
            river_uparea_km2 = SPATIAL_UNITS.params["river_uparea_km2"],
            river_vectorizer_digest = text_sha256(Path(workflow.basedir) / "blueearth_cst/spatial/products.py"),
        log: PREPARE_DISPLAY_RIVERS.log()
        benchmark: PREPARE_DISPLAY_RIVERS.benchmark()
        script: "../prepare_display_rivers.py"

rule plot_basin_map:
    message: PLOT_BASIN_MAP.banner()
    input:
        hydrography = SPATIAL_UNITS.hydrography_nc,
        rain_stations = [_rain_stations] if _rain_stations else [],
        discharge_series = [_discharge_series] if _discharge_series else [],
        display_rivers = DISPLAY_RIVERS,
        **SPATIAL_OVERLAYS,
    output:
        figures = [f"{BASIN_PLOTS_DIR}/{name}" for name in BASIN_OVERVIEW_FILES],
        records = BASIN_OVERVIEW_RECORD,
        observation_points = BASIN_OBSERVATION_POINTS,
    params:
        spatial_dir = BASIN_SPATIAL_DIR,
        annotation = plot_annotation,
        plot_setup_digest = plot_setup_digest,
        plot_code_digest = SPATIAL_PLOT_CODE_DIGEST,
    log: PLOT_BASIN_MAP.log()
    benchmark: PLOT_BASIN_MAP.benchmark()
    script: SPATIAL_PLOT_SCRIPT


def _thematic_figure_records(
    _wildcards, produce=PRODUCE_THEMATIC_FIGURES, path=THEMATIC_FIGURE_RECORD
):
    if produce or os.path.isfile(path):
        return [path]
    return []


rule write_spatial_figure_index:
    message: WRITE_SPATIAL_FIGURE_INDEX.banner()
    input:
        overview = BASIN_OVERVIEW_RECORD,
        thematic = _thematic_figure_records,
    output:
        # Preserve the retained inventory during the first overview run for
        # projects with thematic figures from before the split.
        [update(path) for path in spatial_figure_index_paths(BASIN_SPATIAL_DIR)],
    params:
        spatial_dir = BASIN_SPATIAL_DIR,
    log: WRITE_SPATIAL_FIGURE_INDEX.log()
    benchmark: WRITE_SPATIAL_FIGURE_INDEX.benchmark()
    script: SPATIAL_PLOT_SCRIPT
