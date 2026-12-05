"""Canonical WF0-style figures for Wflow model-grid forcing (rule 1.12).

Load the actual model forcing and basin mask independently of WF0 execution.
The reviewed WF0 artists and summary methods are shared; filenames retain the
``forcing_<variable>_<kind>.png`` contract. Maps use offline spatial overlays
and captions live separately beside the supported figures.
"""

import json
import os
from pathlib import Path
from typing import Optional, Union

import pandas as pd
import xarray as xr

from blueearth_cst.model.forcing_figures import render_forcing_figures
from blueearth_cst.shared.forcing_recipe import ForcingRecipe
from blueearth_cst.shared.map_reference import load_reference, reference_arguments
from blueearth_cst.shared.provenance import file_sha256
from blueearth_cst.shared.snake_utils import DEFAULT_WATER_YEAR_ANCHOR


def plot_forcing(
    wflow_root: Union[str, Path],
    plot_dir: Optional[Union[str, Path]] = None,
    gauges_fn: Optional[Union[str, Path]] = None,
    geoms_dir: Optional[Union[str, Path]] = None,
    anchor: str = DEFAULT_WATER_YEAR_ANCHOR,
    map_reference: Optional[Union[str, Path]] = None,
    map_reference_params: Optional[dict] = None,
    annotation: str = "none",
    reference_record: Optional[dict] = None,
    toml_name: str = "wflow_sbm.toml",
    observation_points=None,
    recipe: ForcingRecipe | None = None,
    expected_forcing_sha256: str | None = None,
):
    """Write the canonical climate figure set for the wflow forcing.

    Parameters
    ----------
    wflow_root : str | Path
        The wflow model root (``models/hydrology/wflow/``).
    plot_dir : str | Path, optional
        Destination. Defaults to ``<wflow_root>/plots``; rule 1.12 passes
        ``models/hydrology/wflow/forcing/plots`` so the figures sit beside the
        forcing they describe (R07 B10).
    gauges_fn : str | Path, optional
        Retained for the rule's signature; the map overlays no longer come from
        the model's own gauge layer (see ``geoms_dir``).
    geoms_dir : str | Path, optional
        ``data/spatial/geoms/`` — the ENGINE-NEUTRAL vector foundation from rule
        1.02. The spatial sheet uses its basin outline, rivers and reporting
        locations. Precipitation also shows the configured rain gauges.
    observation_points : dict, optional
        Rain-station coordinates and discharge location IDs from the configured
        observation files. Retained renders can read the spatial inventory.
    anchor : str, optional
        Year-end reporting anchor. The figures use WF0's start-year labels,
        full-year coverage and default tolerated gaps (3 days/month, 15/year).
    map_reference : str | Path
        Declared historical reference JSON, required before figure publication.
    map_reference_params : dict
        Executable params from the shared historical reference rule factory.
    reference_record : dict, optional
        Replaces the two arguments above for a re-render of retained products
        (``forcing_rerender``); the caller has checked its integrity.
    recipe : ForcingRecipe, optional
        The recipe for the model forcing being plotted.
    expected_forcing_sha256 : str, optional
        Digest from the retained recipe record. Refuse mismatched forcing bytes.
    """
    if reference_record is None and (
        map_reference is None or map_reference_params is None
    ):
        raise ValueError(
            "Forcing figures require the declared historical map reference"
        )
    arguments = (
        reference_arguments(map_reference_params) if reference_record is None else None
    )
    reference = None

    def validate_current():
        if reference_record is not None:
            return reference_record
        current = load_reference(map_reference, **arguments)
        if (
            reference is not None
            and current["reference_id"] != reference["reference_id"]
        ):
            raise ValueError(
                "Historical map reference changed during forcing figure preparation"
            )
        return current

    reference = validate_current()
    from hydromt_wflow import WflowSbmModel

    mod = WflowSbmModel(str(wflow_root), mode="r", config_filename=toml_name)
    if plot_dir is None:
        plot_dir = os.path.join(str(wflow_root), "plots")

    staticmaps = mod.staticmaps.data

    # Mask to the modelled basin. Cells outside it carry forcing values (the
    # forcing grid is rectangular) that are not part of the model's climate, and
    # including them shifts every domain mean.
    inside = staticmaps["subcatchment"] >= 0
    overlays = (
        {
            name: Path(geoms_dir) / f"{name}.geojson"
            for name in ("basins", "subbasins", "rivers", "locations")
        }
        if geoms_dir is not None
        else {}
    )
    # HydroMT's forcing component loads the entire cube eagerly. Opening the
    # configured file with dask keeps this figure-only reduction bounded.
    forcing_path = Path(
        mod.config.get_value("dir_input", fallback=""),
        mod.config.get_value("input.path_forcing") or "inmaps.nc",
    )
    if not forcing_path.is_absolute():
        forcing_path = Path(wflow_root) / forcing_path
    forcing_sha256 = file_sha256(forcing_path) if recipe is not None else None
    if (
        expected_forcing_sha256 is not None
        and forcing_sha256 != expected_forcing_sha256
    ):
        raise ValueError(
            f"Forcing differs from its retained recipe record: {forcing_path}"
        )
    offset = pd.tseries.frequencies.to_offset(anchor)
    if not isinstance(offset, pd.offsets.YearEnd):
        raise ValueError(f"Expected a year-end reporting anchor, got {anchor!r}")
    m0 = offset.month % 12 + 1
    sheet = None
    if geoms_dir and (Path(geoms_dir) / "basins.geojson").is_file():
        from blueearth_cst.plotting.preset import use_preset
        from blueearth_cst.shared.plot_preset import CST_PRESET
        from blueearth_cst.shared.plot_spatial_maps import forcing_sheet_context

        with use_preset(CST_PRESET):
            sheet = forcing_sheet_context(Path(geoms_dir), observation_points)
    with xr.open_mfdataset(str(forcing_path), chunks={"time": 365}) as forcing:
        return render_forcing_figures(
            forcing,
            inside,
            plot_dir,
            overlays,
            m0,
            reference=reference,
            validate_current=validate_current,
            recipe=recipe,
            forcing_sha256=forcing_sha256,
            annotation=annotation,
            sheet=sheet,
        )


if __name__ == "__main__":
    if "snakemake" in globals():
        sm = globals()["snakemake"]
        from blueearth_cst.shared.forcing_recipe import (
            normalize_forcing_recipe,
            read_forcing_recipe,
        )
        from blueearth_cst.shared.plot_spatial_maps import _observation_points
        from blueearth_cst.shared.snake_utils import (
            tee_to_log,
            water_year_end_anchor,
        )

        with tee_to_log(sm.log[0]):
            forcing_sha256 = None
            if sm.input.forcing_record:
                record = json.loads(
                    Path(sm.input.forcing_record[0]).read_text(encoding="utf-8")
                )
                recipe = read_forcing_recipe(record["recipe"])
                forcing_sha256 = record["forcing_sha256"]
            else:
                recipe = normalize_forcing_recipe(
                    sm.params.clim_source, sm.params.forcing
                )
            # R07 B10: forcing / model-input QA figures live beside the forcing
            # they describe, inside the engine subtree.
            # Rule-owned model root (R9 P2 commit 1): the script no longer
            # rebuilds `{project_dir}/hydrology_model` for itself.
            model_dir = sm.params.model_dir
            plot_forcing(
                wflow_root=model_dir,
                plot_dir=sm.output.plots,
                toml_name=getattr(sm.params, "toml_name", "wflow_sbm.toml"),
                gauges_fn=getattr(sm.input, "output_locations", None),
                geoms_dir=sm.params.geoms_dir,
                observation_points=_observation_points(
                    next(iter(sm.input.rain_stations), None),
                    next(iter(sm.input.discharge_series), None),
                ),
                anchor=water_year_end_anchor(sm.params.water_year_start),
                map_reference=sm.input.map_reference,
                map_reference_params=dict(sm.params.map_reference_params),
                recipe=recipe,
                expected_forcing_sha256=forcing_sha256,
                annotation=getattr(sm.params, "annotation", "none"),
            )
