"""The local-first overlay catalog stays generated from its two sources."""

from pathlib import Path

import hydromt
import numpy as np
import xarray as xr
import yaml

from blueearth_cst.experiment.forcing_descriptor import UnitInterpretation
from blueearth_cst.experiment.wf4_ancillary_descriptor import resolve_wf4_preparation
from blueearth_cst.shared.workflow_config_snapshot import resolve_file_reference
from dev.scripts.staging import write_staged_catalog as staged

REPO = Path(__file__).resolve().parents[1]


def test_the_committed_overlay_is_current():
    # Line endings follow the checkout (`*.yml text`); content must match.
    committed = staged.OUTPUT.read_text(encoding="utf-8").replace("\r\n", "\n")
    assert committed == staged.staged_catalog(), (
        "run python dev/scripts/staging/write_staged_catalog.py"
    )


def test_overlay_entries_are_verbatim_and_local_first():
    overlay = yaml.safe_load(staged.OUTPUT.read_text(encoding="utf-8"))
    vendored = yaml.safe_load(staged.VENDORED.read_text(encoding="utf-8"))
    assert overlay["meta"]["roots"] == [
        staged.LOCAL_ROOT,
        *vendored["meta"]["roots"],
    ]
    entries = {name: entry for name, entry in overlay.items() if name != "meta"}
    assert entries
    assert all(entry == vendored[name] for name, entry in entries.items())


def test_local_orography_overlay_provides_the_same_reader_to_wf4(tmp_path):
    source = tmp_path / "era5-orography.nc"
    xr.Dataset(
        {"z": (("latitude", "longitude"), np.full((2, 2), 98.0665))},
        coords={"latitude": [2.0, 1.0], "longitude": [3.0, 4.0]},
    ).to_netcdf(source)
    overlay = tmp_path / "local-orography.yml"
    overlay.write_text(staged.orography_catalog(source), encoding="utf-8")
    vendored = yaml.safe_load(staged.VENDORED.read_text(encoding="utf-8"))
    base = tmp_path / "base.yml"
    base.write_text(
        yaml.safe_dump({key: vendored[key] for key in ("era5", "era5_orography")}),
        encoding="utf-8",
    )
    catalogs = [base, overlay]
    catalog = hydromt.DataCatalog(data_libs=catalogs)
    assert Path(catalog.get_source("era5_orography").full_uri) == source
    orography = catalog.get_rasterdataset("era5_orography", variables=["elevtn"])
    np.testing.assert_allclose(orography, 10.0)

    project = tmp_path / "project"
    preparation = resolve_wf4_preparation(
        project,
        project / "experiments/example",
        climate_source="era5",
        catalogs=catalogs,
        unit_interpretation=UnitInterpretation(
            "fixture/1", "evidence", (("temp", "degC"),)
        ),
    )
    retained = resolve_file_reference(
        preparation["ancillary"][0]["file"], {"project_root": project}
    )
    assert retained.read_bytes() == source.read_bytes()


def test_only_files_the_staging_tool_copies_are_overlaid():
    datasets = [
        {"path": "topography/merit_hydro_ihu/30sec", "type": "raster_glob"},
        {"path": "meteo/era5/meta/era5_orography_2018.nc", "type": "netcdf"},
    ]
    assert staged._staged("topography/merit_hydro_ihu/30sec/*.tif", datasets)
    assert not staged._staged("topography/merit_hydro_ihu/30sec/basins.gpkg", datasets)
    assert not staged._staged(
        "meteo/era5/{variable}/era5_{variable}_{year}_hourly.nc", datasets
    )


def test_the_rapid_project_lists_the_overlay_after_the_base_catalog():
    rapid = yaml.safe_load(
        (REPO / "test_case/project_config_rapid.yml").read_text(encoding="utf-8")
    )
    catalogs = rapid["project"]["catalog"]
    assert catalogs.index("toolbox:config/catalogs/deltares_data_staged.yml") == (
        catalogs.index("toolbox:config/catalogs/deltares_data_pdrive.yml") + 1
    )
