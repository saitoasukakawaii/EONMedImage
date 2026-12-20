"""Six-connected hysteresis with global connectivity on an XYZ response."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from eonmedimage import ImageVolume, Spatial, vessel_enhancement as ve


@pytest.fixture
def cpp():
    return pytest.importorskip("_eonmed_native")


@pytest.mark.parametrize("shape", [(1, 1, 1), (3, 1, 23), (1, 7, 9), (12, 17, 19)])
def test_random_components_match_scipy(cpp, shape):
    rng = np.random.default_rng(59)
    low, high = np.float32(.2), np.float32(.7)
    levels = [0, np.nextafter(low, np.float32(0)), low, np.nextafter(high, low), high, 1]
    for _ in range(8):
        data = rng.choice(np.asarray(levels, np.float32), size=shape)
        original = data.copy()
        for lower, upper in [(.2, .7), (.2, .2), (.7, 1.)]:
            with patch.object(ve, "native", None):
                ref = ve._candidate_mask(data, lower, upper, None)
            actual = cpp.candidate_mask(data, lower, upper)
            assert actual.shape == shape and actual.dtype == np.bool_
            np.testing.assert_array_equal(actual, ref)
            if ref.any():
                components = np.argwhere(ref)
                seeds = components[rng.integers(len(components), size=5)]
                with patch.object(ve, "native", None):
                    selected = ve._candidate_mask(data, lower, upper, seeds)
                result = cpp.candidate_mask(data, lower, upper, seeds.tolist())
                np.testing.assert_array_equal(result, selected)
        np.testing.assert_array_equal(data, original)


@pytest.mark.parametrize("order", ["C", "F"])
def test_seed_path_crosses_blocks_on_reflected_grid(cpp, order):
    direction = np.eye(3) - 2*np.outer([1, 2, 3], [1, 2, 3])/14
    grid = Spatial([21, 35, -10], [.7, .9, 2.], direction)
    response = np.zeros((131, 11, 37), np.float32, order=order)
    response[:, 3, 13] = .3
    response[130, 3, 13:] = .3
    response[130, 3:, 36] = .3
    response[130, 10, 36] = .9
    response[:130, 4, 14] = .9  # Stop before the bend for diagonal contact only.
    response[:, 8, 4] = .3   # No strong voxel in this component.
    image = ImageVolume(response, grid)
    result = SimpleNamespace(response=image)
    seeds = grid.world([[-.5, 3, 13], [63.5, 2.5, 13], [0, 3, 13]])
    options = dict(low=.3, high=.9, seeds_lps_mm=seeds)
    with patch.object(ve, "native", None):
        expected = ve.candidate_mask(result, **options)
    assert expected.data.sum() == 131 + 23 + 7
    with (patch.object(ve, "native", cpp),
          patch.object(cpp, "candidate_mask", wraps=cpp.candidate_mask) as kernel):
        actual = ve.candidate_mask(result, **options)
        kernel.assert_called_once()
        assert np.shares_memory(kernel.call_args.args[0], image.data)
    assert actual.kind == "mask" and actual.spatial.same(grid)
    assert not actual.data.flags.writeable and actual.data.dtype == np.bool_
    np.testing.assert_array_equal(actual.data, expected.data)
    with patch.object(ve, "native", cpp):
        for point, reason in [([131, 3, 13], "source grid"), ([0, 2, 13], "support"),
                              ([2, 8, 4], "high-threshold")]:
            with pytest.raises(ValueError, match=reason):
                ve.candidate_mask(result, low=.3, high=.9, seeds_lps_mm=[seeds[0], grid.world(point)])


def test_native_input_contract(cpp):
    data = np.ones((3, 4, 5), np.float32)
    unaligned = np.ndarray(data.shape, dtype=np.float32, buffer=bytearray(data.nbytes+1), offset=1)
    for invalid in (data[0], data.T, data.astype(np.float64), unaligned, np.zeros((3, 4, 0), np.float32)):
        with pytest.raises(ValueError):
            cpp.candidate_mask(invalid, .2, .7)
    for value in [np.nan, np.inf, -.01, 1.01]:
        invalid = data.copy()
        invalid[-1, -1, -1] = value
        with pytest.raises(ValueError):
            cpp.candidate_mask(invalid, .2, .7, [[0, 0, 0]])
    for low, high in [(np.nan, 1), (0, .3), (.4, .3), (.2, np.inf), (.2, 1.01)]:
        with pytest.raises(ValueError):
            cpp.candidate_mask(data, low, high)
    for seeds in ([], [[0, 1]], [[3, 0, 0]], [[-1, 0, 0]], [[0, 0, 0]]*1025):
        with pytest.raises(ValueError):
            cpp.candidate_mask(data, .2, .7, seeds)
