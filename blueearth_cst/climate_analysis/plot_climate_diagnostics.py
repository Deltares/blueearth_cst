"""Rule 0.04b: canonical source figures and recoverable captions."""

import json
from pathlib import Path

from blueearth_cst.climate_analysis.diagnostic_outputs import diagnostic_source_outputs
from blueearth_cst.climate_analysis.diagnostic_render import (
    render,
    source_sheet_context,
    temperature_labels,
)


def run(sm):
    settings = dict(sm.params.settings)
    paths = diagnostic_source_outputs(
        sm.params.store_dir,
        sm.params.source,
        settings,
        getattr(sm.params, "comparison_sources", ()),
    )
    sheet = None
    if "observation_points" in sm.input.keys():
        observations = json.loads(
            Path(sm.input.observation_points).read_text(encoding="utf-8")
        )
        sheet = source_sheet_context(Path(sm.input.basins).parent, observations)

    render(
        paths,
        settings,
        int(sm.params.m0),
        [sm.params.source],
        list(sm.params.pooled_roots),
        {key: sm.input[key] for key in ("basins", "subbasins", "rivers", "locations")},
        map_reference=sm.input.map_reference,
        map_reference_params=dict(sm.params.map_reference_params),
        annotation=getattr(sm.params, "annotation", "none"),
        sheet=sheet,
    )
    if settings["subbasin_figures"]:
        from blueearth_cst.climate_analysis.diagnostic_subbasins import render_subbasins

        metadata = json.loads(
            Path(paths["compute"]["metadata"]).read_text(encoding="utf-8")
        )
        render_subbasins(
            sm,
            settings,
            [sm.params.source],
            temperature_labels(metadata, [sm.params.source]),
        )
    if settings.get("climate_indices", {}).get("enabled", False):
        from blueearth_cst.climate_analysis.climate_index_figures import render_indices
        from blueearth_cst.climate_analysis.diagnostic_render import load_map_overlays

        render_indices(
            paths["compute"]["climate_indices"],
            paths["render"],
            map_reference=sm.input.map_reference,
            map_reference_params=dict(sm.params.map_reference_params),
            overlays=load_map_overlays(
                {
                    key: sm.input[key]
                    for key in ("basins", "subbasins", "rivers", "locations")
                }
            ),
            annotation=getattr(sm.params, "annotation", "none"),
        )


if "snakemake" in globals():
    from blueearth_cst.shared.snake_utils import tee_to_log

    sm = globals()["snakemake"]
    with tee_to_log(sm.log[0]):
        run(sm)
