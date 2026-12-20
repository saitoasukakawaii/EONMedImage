"""Seeded intensity segmentation on the original physical grid."""
from unittest.mock import patch

import numpy as np
import pytest
from scipy import ndimage as ndi

from eonmedimage import ImageVolume, Spatial, backend, mpr, segmentation
from eonmedimage.cli import main
from eonmedimage.io.volume import read_volume, write_volume
from eonmedimage.segmentation import region_grow, seed_index, threshold


@pytest.fixture(params=("python", "cpp"))
def engine(request, monkeypatch):
    impl = None if request.param == "python" else pytest.importorskip("_eonmed_native")
    monkeypatch.setattr(backend, "native", impl)
    return impl


def grid():
    return Spatial([316, -375, 617], [.5, 1.3, 2.7],
                   mpr.rotation_basis([27, -13, 44]) @ np.diag([-1., 1., 1.]))


def test_cli_preserves_uint64_thresholds(engine, tmp_path):
    value = 2**64 - 2
    source = tmp_path / "source.npz"
    target = tmp_path / "mask.npz"
    data = np.array([value-1, value, value+1], dtype="u8").reshape(1, 1, 3)
    image = ImageVolume(data, grid())
    write_volume(image, source)
    seed = list(map(str, image.spatial.world([0, 0, 1])))
    assert main(["segment", str(source), str(target), "--low", str(value),
                 "--high", str(value), "--seed", *seed]) == 0
    np.testing.assert_array_equal(read_volume(target, "mask").data, data == value)


def test_physical_seeds_multiple_components_and_diagonals(engine):
    data = np.full((6, 4, 7), -600, np.int16, order="F")
    data[1:3, 0, :] = 120
    data[2, 0, 3] = 500
    data[3, 1, 1] = 250  # diagonal only
    data[4, 2, :] = 240
    image = ImageVolume(data, grid())
    points = image.spatial.world([[.5, -.5, 0], [2, 0, 3], [4, 2, 3], [4, 2, 3]])
    assert seed_index(image, points[0]) == (1, 0, 0)
    result = region_grow(image, iter(points), 120, 500)
    expected = data >= 120
    expected[3, 1, 1] = False
    np.testing.assert_array_equal(result.data, expected)
    np.testing.assert_array_equal(image.data, data)
    assert result.spatial.same(image.spatial) and result.kind == "mask"
    assert result.data.dtype == np.bool_ and not result.data.flags.writeable
    for index in ([5.5, 0, 0], [0, -.5001, 0], [0, 0, 6.5]):
        with pytest.raises(ValueError, match="seed outside grid"):
            seed_index(image, image.spatial.world(index))


@pytest.mark.parametrize("dtype", ["u1", "i1", "i2", ">u2", "u4", "i4", "f2", "f4", "f8"])
def test_random_components_match_independent_labels(engine, dtype):
    rng = np.random.default_rng(38)
    data = rng.integers(0, 9, (17, 13, 11)).astype(dtype)
    image = ImageVolume(data, grid())
    support = (data >= 3) & (data <= 5)
    components, _ = ndi.label(support, structure=ndi.generate_binary_structure(3, 1))
    indices = np.argwhere(support)[::97]
    expected = np.isin(components, components[tuple(indices.T)])
    points = image.spatial.world(indices)
    mask = region_grow(image, points, 2.3, 5.7)
    np.testing.assert_array_equal(mask.data, expected)
    np.testing.assert_array_equal(threshold(image, 2.3, 5.7).data, support)


@pytest.mark.parametrize("dtype", ["int64", "uint64", ">u8"])
def test_integer_interval_near_max_is_exact(engine, dtype):
    high = int(np.iinfo(dtype).max)
    data = np.array([high, high-1, high-1, high], dtype=dtype).reshape(4, 1, 1)
    image = ImageVolume(data)
    mask = region_grow(image, [[1, 0, 0]], high-1, high-1)
    np.testing.assert_array_equal(mask.data.ravel(), [False, True, True, False])
    np.testing.assert_array_equal(mask.data, threshold(image, high-1, high-1).data)
    with pytest.raises(ValueError, match="outside threshold"):
        region_grow(image, [[0, 0, 0]], high-1, high-1)


def test_reject_invalid_seed_and_empty_integer_interval(engine):
    image = ImageVolume(np.arange(3, dtype=np.int16).reshape(3, 1, 1))
    for seeds in ([], None, [[np.nan, 0, 0]], [[1, 0]], [[False, 0, 0]], [[0, 0, 0], [4, 0, 0]]):
        with pytest.raises(ValueError):
            region_grow(image, seeds, 0, 2)
    with pytest.raises(ValueError, match="outside threshold"):
        region_grow(image, [[0, 0, 0], [2, 0, 0]], 0, 1)
    for low, high in ((.25, .75), (4, 8), (-5, -1)):
        assert not threshold(image, low, high).data.any()
        with pytest.raises(ValueError, match="outside threshold"):
            region_grow(image, [[0, 0, 0]], low, high)
    for low, high in ((2, 1), (np.inf, np.inf), (0, np.nan), ([], 2)):
        with pytest.raises(ValueError, match="threshold"):
            region_grow(image, [[1, 0, 0]], low, high)


def test_native_uses_imported_buffer_without_materializing_threshold(monkeypatch):
    cpp = pytest.importorskip("_eonmed_native")
    monkeypatch.setattr(backend, "native", cpp)
    image = ImageVolume(np.arange(7*11*13, dtype=np.int16).reshape(7, 11, 13).T)
    assert image.data.flags.f_contiguous
    with (patch.object(cpp, "region_grow", wraps=cpp.region_grow) as kernel,
          patch("eonmedimage.segmentation._allowed", side_effect=AssertionError)):
        mask = region_grow(image, [[0, 0, 0]], -1, 15)
        kernel.assert_called_once()
        assert np.shares_memory(kernel.call_args.args[0], image.data)
    np.testing.assert_array_equal(mask.data, image.data <= 15)


def test_native_rejects_invalid_inputs():
    cpp = pytest.importorskip("_eonmed_native")
    data = np.ones((3, 4, 5), np.float32)
    misaligned = np.ndarray(data.shape, dtype=np.float32, buffer=bytearray(data.nbytes+1), offset=1)
    for bad in (data.T, data[:0], data[0], misaligned, data.astype(np.float16)):
        with pytest.raises(ValueError):
            cpp.region_grow(bad, [[0, 0, 0]], 1, 1)
    for seeds in ([], [[-1, 0, 0]], [[0, 0, 5]], [[1, 0]], None):
        with pytest.raises(ValueError):
            cpp.region_grow(data, seeds, 1, 1)
    for low, high in ((1, 0), (np.nan, 1), (0, np.inf)):
        with pytest.raises(ValueError):
            cpp.region_grow(data, [[0, 0, 0]], low, high)
    data[-1, -1, -1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        cpp.region_grow(data, [[0, 0, 0]], 1, 1)


def test_seed_stream_and_large_input_fallback(monkeypatch):
    cpp = pytest.importorskip("_eonmed_native")
    monkeypatch.setattr(backend, "native", cpp)
    image = ImageVolume(np.array([0, 1, 2], np.int16).reshape(3, 1, 1))
    with patch.object(cpp, "region_grow", wraps=cpp.region_grow) as kernel:
        first = region_grow(image, ([0, 0, 0] for _ in range(1100)), 0, 1)
        assert kernel.call_args.args[1] == [(0, 0, 0)]
        monkeypatch.setattr(segmentation, "_NATIVE_LIMIT", 2)
        second = region_grow(image, [[0, 0, 0]], 0, 1)
        kernel.assert_called_once()
    np.testing.assert_array_equal(first.data, second.data)
