"""Block equivalence, region support and seeded 3D hysteresis."""
from dataclasses import replace

import numpy as np
import pytest

from eonmedimage import ImageVolume, Spatial, mpr
from eonmedimage.vessel_enhancement import enhance, candidate_mask


OPTIONS = dict(sigmas_mm=[.8, 1.2, 2.], polarity="bright", gamma=8.)


@pytest.mark.parametrize("polarity", ["bright", "dark"])
def test_block_and_roi_boundaries_match_whole_volume(polarity):
    grid = Spatial([2, -5, 9], [.45, .8, 1.5], mpr.rotation_basis([17, 31, 9]))
    image = ImageVolume(np.random.default_rng(6).normal(40, 30, (24, 27, 19)).T, grid)
    original = image.data.copy()
    options = dict(OPTIONS, polarity=polarity)
    reference = enhance(image, **options)
    blocks = enhance(image, **dict(options, sigmas_mm=[2., 1.2, .8]), block_shape=(7, 8, 6))
    roi = np.zeros(image.shape, bool)
    roi[:8, 3:25, 4:11] = True
    roi[14:, -3:, 14:] = True
    masked = enhance(image, **options, roi=image.with_data(roi, "mask"), block_shape=(7, 8, 6))
    assert masked.roi_supplied and not reference.roi_supplied
    assert reference.source_sha256 == masked.source_sha256
    assert reference.sigmas_mm == blocks.sigmas_mm == (.8, 1.2, 2.)
    for key in ("response", "scale_mm"):
        expected = getattr(reference, key).data
        assert expected[roi].any()
        np.testing.assert_array_equal(getattr(blocks, key).data, expected)
        np.testing.assert_array_equal(getattr(masked, key).data, np.where(roi, expected, 0))
    np.testing.assert_array_equal(image.data, original)
    assert not image.data.flags.writeable


def test_gamma_tracks_intensity_units_and_flat_image_has_no_winner():
    data = np.random.default_rng(99).normal(size=(13, 17, 19))
    options = dict(OPTIONS, gamma=.12)
    ref = enhance(ImageVolume(data), **options)
    shifted = enhance(ImageVolume(data*7 + 100), **dict(options, gamma=.84))
    np.testing.assert_allclose(ref.response.data, shifted.response.data, atol=1e-7)
    np.testing.assert_array_equal(ref.scale_mm.data, shifted.scale_mm.data)
    flat = enhance(ImageVolume(np.full((9, 9, 9), -300, np.int16)), **OPTIONS)
    assert not flat.response.data.any() and not flat.scale_mm.data.any()
    assert not candidate_mask(flat, low=.01, high=.1).data.any()


def test_unrelated_outlier_does_not_erase_local_curvature():
    image = np.zeros((25, 25, 25))
    image[12, 12] = 100.
    options = dict(OPTIONS, sigmas_mm=[1.])
    ref = enhance(ImageVolume(image), **options)
    image[0, 0, 0] = 1e16
    actual = enhance(ImageVolume(image), **options)
    assert actual.response.data[12, 12, 12] > .5
    np.testing.assert_allclose(actual.response.data[12, 12], ref.response.data[12, 12])


def _components():
    grid = Spatial([12, -5, 30], [.8, 1.3, 2.1], mpr.rotation_basis([23, -17, 9]))
    image = ImageVolume(np.zeros((11, 10, 8), np.float32), grid)
    result = enhance(image, **dict(OPTIONS, sigmas_mm=[1.1]))
    response = np.zeros(image.shape, np.float32)
    response[5, 5, :] = .2
    response[5, 5, 0] = .7
    response[1, 1, :] = .8
    response[6, 6, :] = .5  # Only diagonal contact with a strong component.
    return replace(result, response=image.with_data(response))


def test_hysteresis_disconnected_components_and_physical_seeds():
    result = _components()
    point = result.response.spatial.world
    def mask(seeds=None):
        return candidate_mask(result, low=.2, high=.7, seeds_lps_mm=seeds).data
    assert mask().sum() == 16
    assert not mask()[6, 6].any()
    assert mask([point([5, 5, 7]), point([1, 1, 2])]).sum() == 16
    for z in [1, 3, 4]:
        selected = mask([point([4.5, 5, z])])
        assert selected.sum() == 8 and selected[5, 5].all()
    for seeds in ([], [[0, 1]], [[True, 1, 1]], [[np.nan, 0, 0]], [point([1, 1, 7.5])],
                  [point([4.49, 5, 1])], [point([6, 6, 5]), point([5, 5, 1])]):
        with pytest.raises(ValueError):
            mask(seeds)


@pytest.mark.parametrize("low, high", [(0, .5), (.4, .3), (.3, 2), (.1, True), (.1, np.nan)])
def test_bad_thresholds(low, high):
    with pytest.raises(ValueError):
        candidate_mask(_components(), low=low, high=high)


@pytest.mark.parametrize("invalid", [
    dict(sigmas_mm=[]), dict(sigmas_mm=[1]*9), dict(sigmas_mm=[False, 2]),
    dict(sigmas_mm=[1, 1+1e-9]), dict(sigmas_mm=[.4]), dict(sigmas_mm=[17]),
    dict(sigmas_mm=[np.inf]), dict(gamma=True), dict(gamma=0), dict(polarity="auto"),
    dict(block_shape=(0, 2, 2)), dict(block_shape=(128,)*3),
    dict(roi=ImageVolume(np.ones((5, 5, 5)), kind="mask")),
    dict(roi=ImageVolume(np.zeros((7, 7, 7)), kind="mask")),
    dict(roi=ImageVolume(np.ones((7, 7, 7)), Spatial([0, 1, 0]), "mask")),
])
def test_invalid_parameters(invalid):
    with pytest.raises(ValueError):
        enhance(ImageVolume(np.ones((7, 7, 7))), **dict(OPTIONS, **invalid))


def test_float32_header_rounding_does_not_reject_or_change_filter_radius():
    data = np.random.default_rng(8).normal(size=(21, 25, 11))
    spacing = np.array([.7, .7, 1.6])
    options = dict(OPTIONS, sigmas_mm=[.8, 1.4], gamma=.1)
    ref = enhance(ImageVolume(data, Spatial(spacing=spacing)), **options)
    restored = enhance(ImageVolume(data, Spatial(spacing=spacing.astype(np.float32))), **options)
    np.testing.assert_allclose(restored.response.data, ref.response.data, atol=5e-7)
