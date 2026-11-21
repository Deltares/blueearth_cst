import csv
import json

import pandas as pd
import pytest

from blueearth_cst.experiment.indicator_sets import parse_selection
from blueearth_cst.experiment.simulation_runner import simulation_selection
from blueearth_cst.model.historical_indicators import publish_historical_indicators
from blueearth_cst.shared.config_composition import (
    load_composed_config,
    shared_indicator_settings,
)
from blueearth_cst.shared.provenance import file_sha256
from tests.test_config_composition import write_split


def test_shared_selection_is_read_by_both_workflows(tmp_path):
    source = tmp_path / "custom.yml"
    source.write_text(
        "schema_version: 1\nid: custom\nselection: {registry: default}\n",
        encoding="utf-8",
    )
    path = write_split(
        tmp_path,
        sections={
            "climate": {
                "forcings": {"era5": {"precip_source": "era5"}},
                "default_forcing": "era5",
            },
            "indicators": {"sets": ["custom"], "custom_sets": {"custom": source.name}},
        },
        bodies={
            "build_model": {},
            "simulate_system": {"steps": {"simulations": False}},
        },
    )
    historical = load_composed_config(path, entry="build_model")
    baseline_settings = shared_indicator_settings(
        historical, {"operations": ["indicators"]}
    )
    baseline = parse_selection(baseline_settings, path)
    _, _, simulation = simulation_selection(path)
    assert baseline == simulation
    assert simulation.sets[0].path == source


def test_historical_indicator_tables_use_complete_water_years(tmp_path):
    dates = pd.date_range("2019-09-29", "2020-10-02")
    values = [4 if date.month in (10, 11, 12) else 2 for date in dates]
    values[:2] = [1000, 1000]
    values[-2:] = [1000, 1000]
    table = tmp_path / "output_q.csv"
    pd.DataFrame({"1010": values}, index=dates).to_csv(table, index_label="time")
    record = tmp_path / "_engine" / "response_tables.json"
    record.parent.mkdir()
    record.write_text(
        json.dumps(
            {
                "schema_version": "response-tables/1",
                "decimal_places": 5,
                "variables": {
                    "q": {
                        "path": table.name,
                        "locations": ["1010"],
                        "units": "m3 s-1",
                        "sha256": file_sha256(table),
                    }
                },
                "temporal": {
                    "start": str(dates[0]),
                    "end": str(dates[-1]),
                    "calendar": "proleptic_gregorian",
                    "time_label": "interval_end",
                    "timestep_seconds": 86400,
                },
            }
        ),
        encoding="utf-8",
    )
    project = {
        "project": {"project_dir": str(tmp_path)},
        "indicators": {
            "subset": {
                "default": [
                    "q_annual_mean",
                    "q_driest_month_mean",
                    "q_return_level_10yr_max",
                    "q_wettest_month_mean",
                ]
            },
        },
    }
    settings = shared_indicator_settings(project, {"operations": ["indicators"]})
    selection = parse_selection(settings, tmp_path / "project.yml")
    output = tmp_path / "sets"
    gaps = publish_historical_indicators(
        record,
        output,
        project=project,
        settings=settings,
        selection=selection,
        forcing_id="era5",
        water_year_start="Oct",
    )
    with (output / "default" / "q_run_indicators.csv").open(newline="") as stream:
        rows = {row["indicator"]: row for row in csv.DictReader(stream)}
    row = rows["q_annual_mean"]
    assert row["run_id"] == "run_era5"
    assert row["indicator"] == "q_annual_mean"
    assert row["status"] == "available"
    assert float(rows["q_driest_month_mean"]["value"]) == 2
    assert float(rows["q_wettest_month_mean"]["value"]) == 4
    assert float(row["value"]) == pytest.approx((92 * 4 + 274 * 2) / 366, abs=0.0005)
    with (output / "default" / "q_group_indicators.csv").open(newline="") as stream:
        (refused,) = csv.DictReader(stream)
    assert refused["status"] == "unavailable"
    assert gaps == {"default": ["q_return_level_10yr_max"]}
