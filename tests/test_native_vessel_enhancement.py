"""Independent block checks and end-to-end parity for native 3D vessel enhancement."""
from unittest.mock import patch

import numpy as np
import pytest

from eonmedimage import ImageVolume, Spatial, vessel_enhancement as ve


@pytest.fixture
def cpp():
    return pytest.importorskip("_eonmed_native")


@pytest.mark.parametrize("polarity", ["bright", "dark"])
@pytest.mark.parametrize("masked", [False, True])
def test_native_tiles_match_whole_volume(cpp, polarity, masked):
    # Reflected, oblique grid with the zyx memory layout of an imported scan.
    direction = np.eye(3) - 2*np.outer([1., 2., 3.], [1., 2., 3.])/14
    grid = Spatial([17, -25, 12], [.55, .85, 1.6], direction)
    source = np.random.default_rng(972).normal(50, 21, (13, 19, 23)).T
    image = ImageVolume(source, grid)
    roi = None
    if masked:
        # Disconnected regions meet image faces and cross internal block seams.
        keep = np.zeros(source.T.shape, np.uint8).T
        keep[:9, 1:13, :8] = 1
        keep[-6:, 6:, 7:] = 1
        roi = image.with_data(keep, "mask")
        assert not roi.data.flags.c_contiguous
    options = dict(sigmas_mm=[1.7, .8, 1.15], polarity=polarity, gamma=4., roi=roi)
    with patch.object(ve, "native", None):
        ref = ve.enhance(image, **options)
    with (patch.object(ve, "native", cpp),
          patch.object(cpp, "frangi_block", wraps=cpp.frangi_block) as kernel):
        actual = ve.enhance(image, **options, block_shape=(8, 7, 6))
    assert kernel.call_count > len(options["sigmas_mm"])
    assert actual.response.spatial.same(grid) and actual.scale_mm.spatial.same(grid)
    assert actual.source_sha256 == ref.source_sha256 and actual.roi_sha256 == ref.roi_sha256
    np.testing.assert_array_equal(image.data, source)
    np.testing.assert_allclose(actual.response.data, ref.response.data, rtol=0, atol=1e-6)
    np.testing.assert_array_equal(actual.scale_mm.data, ref.scale_mm.data)
    assert np.unique(ref.scale_mm.data).size == 4  # Three winning scales plus background.
    peak = np.unravel_index(ref.response.data.argmax(), image.shape)
    for seeds in (None, [grid.world(peak)]):
        thresholds = dict(low=.035, high=.2, seeds_lps_mm=seeds)
        with patch.object(ve, "native", None):
            expected = ve.candidate_mask(ref, **thresholds)
        with patch.object(ve, "native", cpp):
            candidate = ve.candidate_mask(actual, **thresholds)
        assert expected.data[peak] and not expected.data.all()
        np.testing.assert_array_equal(candidate.data, expected.data)


def test_native_cropped_quadratic_with_roi(cpp):
    # Four-sigma halos. The tube is constant in z. Transverse curvatures
    # after scale normalization are -(1.5/9)^2 and -(1/8)^2 everywhere inside.
    x, y, z = np.ogrid[-8:9, -7:8, -5:6]
    data = -.5*((x/9)**2 + (y/8)**2) + 0*z
    shape = (5, 7, 5)
    roi = (np.indices(shape).sum(axis=0) % 2).astype(np.uint8)
    data.setflags(write=False)
    roi.setflags(write=False)
    scores = cpp.frangi_block(data, (6, 4, 3), shape, (1.5, 1., .75), True, .025, roi)
    b, c = (1/8)**2, (1.5/9)**2
    expected = np.expm1(-2*(b/c)**2) * np.expm1(-.5*(b*b+c*c)/.025**2)
    assert scores.dtype == np.float32 and scores.shape == shape
    np.testing.assert_allclose(scores, expected*roi, atol=1e-6, rtol=0)
    np.testing.assert_array_equal(scores[roi == 0], 0)


def test_constant_volume_has_no_winning_scale(cpp):
    data = np.full((3, 4, 5), .75)
    scores = cpp.frangi_block(data, (0, 0, 0), data.shape, (4., .5, 2.), False, .1)
    np.testing.assert_array_equal(scores, 0)
    with patch.object(ve, "native", cpp):
        result = ve.enhance(ImageVolume(data), sigmas_mm=[1.], polarity="dark", gamma=.1)
    assert not result.response.data.any() and not result.scale_mm.data.any()


def test_reflection_beyond_both_ends_of_short_axes(cpp):
    data = np.random.default_rng(305).uniform(-1., 1., (3, 4, 5))
    data[0, 0, 0] = -1.  # Identity intensity normalization.
    image = ImageVolume(data, Spatial(spacing=[.25, 2., .5]))
    with patch.object(ve, "native", None):
        ref = ve.enhance(image, sigmas_mm=[1.], polarity="dark", gamma=.1)
    scores = cpp.frangi_block(data, (0, 0, 0), data.shape, (4., .5, 2.), False, .1)
    assert ref.response.data.max() > .1
    np.testing.assert_allclose(scores, ref.response.data, rtol=0, atol=1e-6)


def test_native_block_guards(cpp):
    data = np.zeros((5, 6, 7))
    unaligned = np.ndarray(data.shape, dtype=float, buffer=bytearray(data.nbytes+1), offset=1)
    assert not unaligned.flags.aligned
    invalid = data.copy()
    invalid[-1, -1, -1] = np.nan
    for source in (data[0], np.asfortranarray(data), data.astype(np.float32), unaligned,
                   invalid, np.full(data.shape, 1.01), np.full(data.shape, -1.01)):
        with pytest.raises((TypeError, ValueError)):
            cpp.frangi_block(source, (0, 0, 0), data.shape, (1., 1., 1.), True, .1)
    # Every axis is within 128, but the output exceeds the total voxel budget.
    large = np.zeros((128, 128, 33))
    with pytest.raises(ValueError):
        cpp.frangi_block(large, (0, 0, 0), large.shape, (1., 1., 1.), True, .1)
    for start, shape in [((1, 0, 0), data.shape), ((0, 0, 0), (1, 0, 1))]:
        with pytest.raises(ValueError):
            cpp.frangi_block(data, start, shape, (1., 1., 1.), True, .1)
    for sigma, gamma in [(.49, 1.), (17., 1.), (np.nan, 1.), (1., 0.), (1., np.inf)]:
        with pytest.raises(ValueError):
            cpp.frangi_block(data, (0, 0, 0), data.shape, (1., sigma, 1.), True, gamma)
    for roi in (np.ones(data.shape, bool), np.ones((5, 6, 1), np.uint8),
                np.full(data.shape, 2, np.uint8), np.ones(data.shape, np.uint8, order="F")):
        with pytest.raises((TypeError, ValueError)):
            cpp.frangi_block(data, (0, 0, 0), data.shape, (1., 1., 1.), True, .1, roi)
