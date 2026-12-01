"""Slope labels on annual charts sit in free space, clear of the series."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from blueearth_cst.plotting import prepared_charts as pc  # noqa: E402
from blueearth_cst.plotting.preset import use_preset  # noqa: E402
from blueearth_cst.shared.plot_preset import CST_PRESET  # noqa: E402


@pytest.mark.parametrize("shape", ["rising", "falling", "peak_right"])
def test_stacked_slope_labels_neither_cross_nor_cover_the_series(shape):
    years = np.arange(2000, 2021, dtype=float)
    step = years - 2000
    values = {
        "rising": step,
        "falling": 20 - step,
        # The germany-ruhr failure: a late high point under the old label spot.
        "peak_right": np.where(years == 2019, 30.0, 10 + 0.2 * step),
    }[shape]
    with use_preset(CST_PRESET):
        fig, ax = plt.subplots()
        ax.plot(years, values, marker="o")
        ax.plot(years, values - 3, marker="s")
        trends = [
            pc.TrendSegment("C0", (2000.0, 2020.0), (values[0], values[-1]), "+1 mm"),
            pc.TrendSegment(
                "C1", (2000.0, 2020.0), (values[0] - 3, values[-1] - 3), "+2 mm"
            ),
        ]
        _, labels = pc.draw_annual_trends(ax, trends)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for label in labels:
            box = label.get_window_extent(renderer)
            for series in ax.lines[:2]:
                path = series.get_transform().transform_path(series.get_path())
                assert not path.intersects_bbox(box, filled=False)
                assert not box.count_contains(path.vertices)
        plt.close(fig)


def test_inside_legend_refuses_every_corner_that_would_hide_a_marker():
    """N6: with a point in every corner, no inside spot is clear of markers."""
    from matplotlib.lines import Line2D

    from blueearth_cst.plotting.fundamentals import inside_legend

    with use_preset(CST_PRESET):
        fig, ax = plt.subplots()
        ax.scatter([0.02, 0.98, 0.02, 0.98, 0.5], [0.02, 0.02, 0.98, 0.98, 0.5], s=60)
        ax.set(xlim=(0, 1), ylim=(0, 1))
        handles = [Line2D([], [], marker="o", label="Precip.: E-OBS")]
        corners = ("upper right", "upper left", "lower right", "lower left")
        assert inside_legend(fig, ax, handles, corners=corners) in corners
        assert (
            inside_legend(fig, ax, handles, corners=corners, clear_of_markers=True)
            is None
        )
        assert ax.get_legend() is None
        plt.close(fig)
