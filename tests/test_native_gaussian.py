"""Physical Gaussian smoothing with reflected boundaries on both backends."""
from unittest.mock import patch

import numpy as np
import pytest
from scipy import ndimage as ndi

from eonmedimage import ImageVolume, Spatial, backend
from eonmedimage.preprocessing import gaussian


@pytest.fixture
def cpp():
    return pytest.importorskip("_eonmed_native")


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("dtype", [np.int16, np.float32, np.float64, np.float16, ">u2", np.bool_])
def test_physical_sigma_and_memory_layout(cpp, order, dtype):
    grid = Spatial([115, -12, 4], [.4, .8, 2.], [[0, -1, 0], [1, 0, 0], [0, 0, -1]])
    rng = np.random.default_rng(41)
    raw = rng.integers(0, 300, (19, 17, 7))
    if dtype is np.bool_:
        raw = raw > 180
    image = ImageVolume(raw.astype(dtype, order=order), grid)
    ref = ndi.gaussian_filter(image.data.astype(float), 1.2/grid.spacing, mode="reflect")
    with patch.object(backend, "native", None):
        python = gaussian(image, 1.2)
    with (patch.object(backend, "native", cpp),
          patch.object(cpp, "gaussian", wraps=cpp.gaussian) as kernel):
        result = gaussian(image, 1.2)
        kernel.assert_called_once()
        if dtype in (np.int16, np.float32, np.float64):
            assert np.shares_memory(kernel.call_args.args[0], image.data)
    for actual in (python, result):
        assert actual.kind == "intensity" and actual.spatial.same(grid)
        assert actual.data.dtype == np.float64 and not actual.data.flags.writeable
        np.testing.assert_allclose(actual.data, ref, rtol=1e-13, atol=1e-12)
    np.testing.assert_array_equal(image.data, raw)


@pytest.mark.parametrize("shape, sigmas", [
    ((1, 2, 3), [0., 3.75, 5.]),
    ((9, 9, 9), [.125, .124, .625]),
    ((1, 1, 8193), [0., 0., 1.]),
    ((259, 7, 35), [1.5, .8, .5]),
    ((1, 1031, 33), [0., 17., 0.]),
    ((1, 515, 5), [0., 64.25, 0.]),  # 2*radius + 1, shortest possible split
])
def test_short_axes_radius_rounding_and_scratch_blocks(cpp, shape, sigmas):
    data = np.random.default_rng(38).normal(size=shape)
    expected = ndi.gaussian_filter(data, sigmas)
    np.testing.assert_allclose(cpp.gaussian(data, sigmas), expected, atol=1e-13, rtol=1e-13)


def test_zero_sigma_and_invalid_inputs(cpp):
    data = np.arange(60, dtype=np.int16).reshape(3, 4, 5)
    image = ImageVolume(data)
    for impl in (None, cpp):
        with patch.object(backend, "native", impl):
            result = gaussian(image, 0.)
            np.testing.assert_array_equal(result.data, data)
            assert result.data.dtype == np.float64
            with pytest.raises(ValueError):
                gaussian(image.with_data(data > 3, "mask"), .5)
            for invalid in (True, -.1, np.nan, np.inf, [1.], 1e30):
                with pytest.raises(ValueError):
                    gaussian(image, invalid)
    bad = np.ndarray(data.shape, dtype=data.dtype, buffer=bytearray(data.nbytes+1), offset=1)
    for invalid in (data.T, data[0], data[:0], bad, np.full(data.shape, np.nan)):
        with pytest.raises(ValueError):
            cpp.gaussian(invalid, [1, 2, 3])
    for invalid in (-1., np.nan, np.inf, 1e30):
        with pytest.raises(ValueError):
            cpp.gaussian(data, [0., invalid, .5])
