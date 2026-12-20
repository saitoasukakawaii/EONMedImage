"""Contract and dispatch checks for fused native thick-slab projections."""
from unittest.mock import patch

import numpy as np
import pytest

from eonmedimage import ImageVolume, Spatial, mpr, slab


@pytest.fixture
def cpp():
    return pytest.importorskip("_eonmed_native")


@pytest.mark.parametrize("mode, sign", [("mip", 1), ("minip", -1)])
def test_ties_are_relative_to_final_extremum(cpp, mode, sign):
    # Consecutive samples tie, but the center and final sample differ by
    # more than 32 ulps. A running "first winner" comparison picks +1.
    eps = np.finfo(float).eps
    data = sign * np.array([[[1 + 24*eps, 1., 1 + 48*eps]]])
    # A larger global bound cannot turn a locally positive ray into a tie.
    for scale in (0., 2., 1e16):
        values, counts, center, peaks = cpp.project_slab(
            data, [[0, 0, 1]], [[0, 0, 1]], [0, -1, 1], np.zeros(3), np.eye(3), 0., mode, scale)
        assert values.dtype == peaks.dtype == np.float64
        np.testing.assert_array_equal(peaks, [-1.])
        np.testing.assert_array_equal(values, [data[0, 0, 0]])
        np.testing.assert_array_equal(counts, [3])
        np.testing.assert_array_equal(center, [True])


def test_max_depth_normalized_mean_and_partial_support(cpp):
    data = np.full((1, 1, 513), 1e307)
    data[..., 1::2] = -5e306
    depths = slab.depth_grid("mean", 512, 1, 4)
    ordered = depths[np.argsort(np.abs(depths), kind="stable")]
    points = np.array([[0., 0., z] for z in (256, 0, -256, -257)])
    values, counts, center, peaks = cpp.project_slab(
        data, points, np.tile([0., 0., 1.], (4, 1)), ordered, np.zeros(3), np.eye(3), 0., "mean", 0.)
    assert peaks is None and counts.dtype == np.uint16 and center.dtype == np.bool_
    np.testing.assert_array_equal(counts, [513, 257, 1, 0])
    np.testing.assert_array_equal(center, [True, True, False, False])
    np.testing.assert_allclose(values, np.array([129/513, 65/257, 1., np.nan])*1e307,
                               rtol=1e-14, atol=0, equal_nan=True)


@pytest.mark.parametrize("mode", ["mip", "minip", "mean"])
def test_imported_zyx_fused_projection_keeps_xyz_overlay(cpp, mode):
    grid = Spatial([12, 18, 29], [.75, 1.25, 2.], np.diag([-1., 1., 1.]))
    source = np.random.default_rng(83).integers(-700, 1700, (7, 9, 11), dtype=np.int16).T
    image = ImageVolume(source, grid)
    ids = np.arange(source.size, dtype=np.uint64).reshape(image.shape) + np.uint64(2**63)
    overlay = image.with_data(ids, "label")

    def project():
        return mpr.reformat(image, grid.world([0, 3, 4]), basis_lps=mpr.rotation_basis([6, 35, -13]),
                            half_width_mm=5, pixel_step_mm=.5, mode="plane", overlay=overlay,
                            projection=mode, slab_thickness_mm=6, slab_step_mm=.5)

    with patch.object(slab, "native", None):
        ref = project()
    with (patch.object(slab, "native", cpp),
          patch.object(cpp, "project_slab", wraps=cpp.project_slab) as kernel):
        actual = project()
    assert kernel.called and np.shares_memory(kernel.call_args.args[0], image.data)
    assert (ref["valid"] & ~ref["center_valid"]).any() and (~ref["valid"]).any()
    np.testing.assert_allclose(actual["intensity"], ref["intensity"], atol=1e-11, rtol=0, equal_nan=True)
    for field in ("valid", "valid_count", "center_valid", "overlay"):
        np.testing.assert_array_equal(actual[field], ref[field])
    if mode != "mean":
        np.testing.assert_array_equal(actual["peak_offset_mm"], ref["peak_offset_mm"])


def test_invalid_fused_projection_requests(cpp):
    def project(depths=(0., -1., 1.), mode="mip", scale=0.):
        cpp.project_slab(np.ones((3, 3, 3)), [[1, 1, 1]], [[0, 0, 1]], depths,
                         np.zeros(3), np.eye(3), 0., mode, scale)

    oversized = [0] + [d for i in range(1, 258) for d in (-i, i)]
    for depths in ([0], [0, -1, 1, -2], [1, -1, 0], [0, 1, -1], [0, -1, 2],
                   [0, -2, 2, -1, 1], [0, -1, 1, -1, 1], [0, -np.inf, np.inf], oversized):
        with pytest.raises(ValueError):
            project(depths)
    with pytest.raises(ValueError):
        project(mode="single")
    for scale in (-1., np.nan, np.inf):
        with pytest.raises(ValueError):
            project(scale=scale)
