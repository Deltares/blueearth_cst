"""Parse-time catalog identity must not depend on the data mirror being mounted."""

from __future__ import annotations

import yaml

from blueearth_cst.experiment.catalog_identity import bindings_from_catalog_files


def _catalog(path, roots):
    path.write_text(
        yaml.safe_dump(
            {
                "meta": {"roots": [str(root) for root in roots]},
                "elevation": {
                    "data_type": "RasterDataset",
                    "uri": "topography/elevation.tif",
                    "driver": {"name": "rasterio"},
                },
            }
        ),
        encoding="utf-8",
    )
    return path


def test_absent_roots_key_on_the_first_declared_root(tmp_path):
    """CI has no data mirror: HydroMT alone raises 'None of the specified roots'."""
    first, second = tmp_path / "absent-a", tmp_path / "absent-b"
    catalog = _catalog(tmp_path / "catalog.yml", [first, second])

    bindings = bindings_from_catalog_files(catalog, ["elevation"])

    assert bindings["elevation"]["uri"] == (
        f"{first.as_posix()}/topography/elevation.tif"
    )


def test_an_existing_root_still_wins(tmp_path):
    absent, present = tmp_path / "absent", tmp_path / "present"
    present.mkdir()
    catalog = _catalog(tmp_path / "catalog.yml", [absent, present])

    bindings = bindings_from_catalog_files(catalog, ["elevation"])

    assert bindings["elevation"]["uri"] == (
        f"{present.as_posix()}/topography/elevation.tif"
    )
