"""Re-render WF2 projection figures (rule 2.06) from a finished run.

Calls ``plot_proj_timeseries.render_suite`` on the run's retained analysis
tables and record, writing to a separate directory: a few minutes at 600 dpi,
not a WF2 rerun.
Scenario order falls back to the IPCC colour order rather than the run config.
``scenarios`` drops the other SSPs' rows from every table first, previewing a
run whose config has since narrowed its scenario list.
Front end: ``scripts/render_figures.py``.
"""

from __future__ import annotations

import json
from pathlib import Path, PureWindowsPath

import pandas as pd
import xarray as xr

from blueearth_cst.projections import atlas_diagnostics as diagnostics
from blueearth_cst.projections.projection_trajectories import member_anomalies


def _restore_diagnostics(tables, record, ensemble_dir, project_dir, scenarios):
    annual = tables["member_anomalies"]
    need_calendar = (
        "warming_levels" not in tables
        and record.get("water_year_start", "Jan") != "Jan"
    )
    need_cycle = "historical_cycle" not in tables or bool(scenarios)
    paths = diagnostics.observation_paths(project_dir) if need_cycle else []
    historical, calendar = {}, []
    if paths or need_calendar:
        inventory = {
            row["series_key"]: ensemble_dir
            / "scalar"
            / PureWindowsPath(row["path"]).name
            for row in record.get("series", [])
        }
        coverage = tables["coverage"]
        for row in coverage.loc[coverage.available].itertuples():
            path = inventory.get(row.reference_series_key)
            if path is None or not path.is_file():
                continue
            with xr.open_dataset(path) as hist:
                key = (row.model, row.member)
                if paths and key not in historical:
                    historical[key] = diagnostics.historical_months(hist, *key)
                future = inventory.get(row.series_key)
                if need_calendar and future and future.is_file():
                    with xr.open_dataset(future) as fut:
                        calendar.append(
                            member_anomalies(
                                hist,
                                fut,
                                identity=row._asdict(),
                                reference_window=record["reference"],
                                min_reference={
                                    "precip": record["variable_spec"].get(
                                        "precip", [None] * 6
                                    )[5]
                                    or 0.1
                                },
                            )
                        )
    if "warming_levels" not in tables:
        if need_calendar:
            annual = (
                pd.concat(calendar, ignore_index=True) if calendar else annual.iloc[:0]
            )
        tables["warming_levels"] = diagnostics.warming_levels(annual)
    if need_cycle:
        tables["historical_cycle"] = diagnostics.historical_cycle(
            historical.values(), paths
        )


#: Where WF2 writes each ensemble's products, relative to ``project_dir``.
PROJECTIONS_DIR = Path("data") / "climate" / "projections"


def rerender_projections(
    project_dir: str | Path,
    out_dir: str | Path,
    annotation: str = "none",
    scenarios: list[str] | None = None,
) -> dict[str, Path]:
    """Write each ensemble's suite into ``out_dir/projections/<ensemble>/plots``."""
    from blueearth_cst.plotting.figure_titles import figure_engine_dir
    from blueearth_cst.projections.horizon_summaries import prepare
    from blueearth_cst.projections.plot_proj_timeseries import render_suite
    from blueearth_cst.projections.projection_analysis import (
        ensemble_summary,
        model_variability,
        product_availability,
        seasonal_values,
        sign_agreement,
        with_variability_band,
    )
    from blueearth_cst.projections.projection_figures import FIGURE_KEYS

    records = sorted(
        (Path(project_dir) / PROJECTIONS_DIR).glob("*/_engine/analysis_record.json")
    )
    if not records:
        raise FileNotFoundError(f"{project_dir}: no retained WF2 analysis record")
    written = {}
    for record_path in records:
        ensemble_dir = record_path.parents[1]
        tables = {
            path.stem: pd.read_csv(path)
            for path in (ensemble_dir / "analysis").glob("*.csv")
        }
        if scenarios:
            keep = {*scenarios, "historical"}
            tables = {
                name: table.loc[table.scenario.isna() | table.scenario.isin(keep)]
                if "scenario" in table
                else table
                for name, table in tables.items()
            }
        # A run made before the product list changed has a stale availability
        # table; rebuild it from the retained tables with the analysis step's
        # own function.
        record = json.loads(record_path.read_text(encoding="utf-8"))
        availability = tables["availability"]
        missing_diagnostics = (
            not {"warming_levels", "historical_cycle"} <= tables.keys()
        )
        _restore_diagnostics(tables, record, ensemble_dir, project_dir, scenarios)
        if (
            scenarios
            or set(availability.filename) != set(FIGURE_KEYS)
            or "spread_partition" not in tables
            or missing_diagnostics
        ):
            tables["spread_partition"] = prepare(tables)
            availability = product_availability(
                {
                    "coverage": tables["coverage"],
                    "trajectories": tables["member_anomalies"],
                    "models": tables["model_changes"],
                    "spread_partition": tables["spread_partition"],
                    "warming_levels": tables["warming_levels"],
                    "historical_cycle": tables["historical_cycle"],
                    "climatology": tables["climatology"],
                    "member_ratios": tables["variability_member_ratios"],
                    "model_ratios": tables["variability_model_ratios"],
                },
                sorted(availability.window_id.dropna().unique()),
            )
        availability["window_id"] = availability.window_id.fillna("")
        tables["availability"] = availability
        # Runs from before the variability band get it from their own
        # per-member changes, by the analysis step's function.
        for name in ("change_summary", "monthly_change_summary"):
            if "noise_halfwidth" not in tables[name]:
                tables[name] = with_variability_band(tables[name], tables["changes"])
        if "robustness" not in tables["sign_agreement"]:
            tables["sign_agreement"] = sign_agreement(
                tables["model_changes"], model_variability(tables["changes"])
            )
        if "seasonal_values" not in tables:
            tables["seasonal_values"] = seasonal_values(
                tables["climatology"], tables["changes"]
            )
            tables["seasonal_values_summary"] = ensemble_summary(
                tables["seasonal_values"]
            )
        plot_dir = Path(out_dir) / "projections" / ensemble_dir.name / "plots"
        from blueearth_cst.projections.spatial_diagnostics import (
            inventory_path,
            prepare_retained_spatial_changes,
        )

        grids = ensemble_dir / "analysis" / "gridded_changes"
        if not inventory_path(grids).is_file():
            # Older runs did not retain spatial changes. Reconstruct those in
            # the review destination; current runs can render after raw pruning.
            grids = plot_dir.parent / "analysis" / "gridded_changes"
            prepare_retained_spatial_changes(ensemble_dir, tables, record, grids)
        geometries = list((Path(project_dir) / "data/spatial/geoms").glob("*.geojson"))
        render_suite(
            tables,
            record,
            plot_dir,
            annotation=annotation,
            scenarios=scenarios,
            captions_json=figure_engine_dir(plot_dir) / "figure_captions.json",
            gridded_changes=grids,
            map_geoms=geometries,
        )
        written[ensemble_dir.name] = plot_dir
    return written
