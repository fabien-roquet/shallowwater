"""Surface colours interpolate smoothly and nearer geometry hides arrow pixels."""
from pathlib import Path
import sys

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1]/'scripts'
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
from _surface_raster import paint_surface, paint_lines


def test_surface_colours_are_interpolated_and_arrows_obey_depth():
    rgb = np.zeros((12, 12, 3), dtype=np.uint8)
    depth = np.full((12, 12), np.inf)
    points = np.array([[[2., 2., 1.], [8., 2., 1.]],
                       [[2., 8., 1.], [8., 8., 1.]]])
    colors = np.array([[[0., 0., 0.], [240., 0., 0.]],
                       [[0., 0., 0.], [240., 0., 0.]]])
    paint_surface(rgb, depth, points, colors)
    assert 0 < rgb[5, 5, 0] < 240
    assert rgb[5, 4, 0] < rgb[5, 5, 0] < rgb[5, 6, 0]
    original = rgb.copy()
    line = np.array([[[2., 5., 2.], [8., 5., 2.]]])
    white = np.array([255, 255, 255], dtype=np.uint8)
    paint_lines(rgb, depth, line, white, radius=.6)
    np.testing.assert_array_equal(rgb[4:6, 2:8], original[4:6, 2:8])
    line[:, :, 2] = 0.
    paint_lines(rgb, depth, line, white, radius=.6)
    np.testing.assert_array_equal(rgb[5, 5], white)
