"""Cache hits, unavailable services, and basin masks for spatial backgrounds."""

import numpy as np
import pytest

from blueearth_cst.plotting import positron
from blueearth_cst.plotting.prepared_maps import RasterMap


def test_cache_hit_and_offline_miss(tmp_path, monkeypatch):
    pixels = np.full((2, 4, 3), 123, dtype=np.uint8)
    extent = (0, 4, 0, 2)
    monkeypatch.setattr(positron, "_render", lambda *_: pixels)
    np.testing.assert_array_equal(positron.background(tmp_path, extent), pixels)

    def offline(*_):
        raise OSError("offline")

    monkeypatch.setattr(positron, "_render", offline)
    np.testing.assert_array_equal(positron.background(tmp_path, extent), pixels)
    with pytest.warns(UserWarning, match="using offline map background"):
        assert positron.background(tmp_path, extent, locator=True) is None
    assert len(list(tmp_path.glob("*.png"))) == 1


def test_basemap_preserves_missing_cells_inside_basin():
    pixels = np.full((2, 4, 3), 200, dtype=np.uint8)
    raster = RasterMap(
        np.full((2, 2), np.nan),
        np.array([1, 2, 3]),
        np.array([2, 1, 0]),
        inside=np.array([[True, False], [False, True]]),
    )
    rgba = positron.outside_raster(pixels, (0, 4, 0, 2), raster)
    np.testing.assert_array_equal(
        rgba[:, :, 3], [[255, 0, 255, 255], [255, 255, 0, 255]]
    )
