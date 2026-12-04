"""Re-render WF1 forcing figures (rule 1.12) from a finished run.

Calls ``plot_map_forcing.plot_forcing`` on the run's built Wflow model with the
retained historical reference, writing to a separate directory. The forcing is
re-reduced from the model's own ``inmaps`` file, so this takes as long as the
rule's figure step (minutes), not seconds. Front end: ``scripts/render_figures.py``.
"""

from __future__ import annotations

import calendar
import json
from pathlib import Path

from blueearth_cst.climate_analysis.diagnostic_rerender import overlay_paths
from blueearth_cst.model.plot_map_forcing import plot_forcing
from blueearth_cst.plotting.figure_titles import figure_engine_dir
from blueearth_cst.shared.forcing_recipe import read_forcing_recipe
from blueearth_cst.shared.model_registry import DEFAULT_MODEL_NAME, model_root
from blueearth_cst.shared.named_forcings import FORCING_ID, HistoricalLayout
from blueearth_cst.shared.retained_reference import load_retained_reference
from blueearth_cst.shared.snake_utils import water_year_end_anchor


def rerender_forcing(
    project_dir: str | Path,
    out_dir: str | Path,
    annotation: str = "none",
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    forcing_id: str | None = None,
) -> dict[str, Path]:
    """Render the indicated historical forcing into ``out_dir/forcing/plots``."""
    project_dir = Path(project_dir)
    model_dir = model_root(project_dir, model_name)
    if forcing_id is not None and not FORCING_ID.fullmatch(forcing_id):
        raise ValueError(f"Invalid historical forcing ID: {forcing_id!r}")
    if forcing_id is None:
        named = sorted(model_dir.glob("wflow_sbm_*.toml"))
        if len(named) > 1:
            choices = ", ".join(
                HistoricalLayout.from_toml(path.name).key for path in named
            )
            raise ValueError(
                f"Select one retained forcing with --forcing-id ({choices})"
            )
        if named:
            forcing_id = HistoricalLayout.from_toml(named[0].name).forcing_id
    layout = HistoricalLayout(forcing_id)
    if not (model_dir / layout.toml).is_file():
        raise FileNotFoundError(
            f"{model_dir / layout.toml}: no retained forcing configuration"
        )
    record_path = model_dir / layout.config_dir / "historical_forcing.json"
    if forcing_id is not None or record_path.is_file():
        record = json.loads(record_path.read_text(encoding="utf-8"))
        recipe = read_forcing_recipe(record["recipe"])
        forcing_sha256 = record["forcing_sha256"]
    else:
        # Older single-recipe runs have no forcing record. A QA inventory can
        # supply its own recipe if it is bound to the retained forcing bytes.
        inventory = (
            figure_engine_dir(model_dir / layout.forcing_plots_dir)
            / "figure_captions.json"
        )
        record = (
            json.loads(inventory.read_text(encoding="utf-8"))
            if inventory.is_file()
            else {}
        )
        forcing_sha256 = record.get("forcing_sha256")
        recipe = (
            read_forcing_recipe(record["forcing_recipe"])
            if forcing_sha256 and record.get("forcing_recipe") is not None
            else None
        )
    reference = load_retained_reference(project_dir)
    # The reference records the reporting month the rules derived from
    # water_year_start, so the forcing years align with WF0's.
    month = calendar.month_abbr[int(reference["identity"]["reporting_month"])]
    plot_dir = Path(out_dir) / "forcing" / "plots"
    plot_forcing(
        wflow_root=model_dir,
        toml_name=layout.toml,
        plot_dir=plot_dir,
        geoms_dir=Path(overlay_paths(project_dir)["basins"]).parent,
        anchor=water_year_end_anchor(month),
        annotation=annotation,
        reference_record=reference,
        recipe=recipe,
        expected_forcing_sha256=forcing_sha256,
    )
    return {"forcing": plot_dir}
