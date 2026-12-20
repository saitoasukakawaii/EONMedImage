"""Independent physical-ball and distance-map checks on synthetic volumes."""
from unittest.mock import patch

import numpy as np
import pytest
from scipy import ndimage as ndi

from eonmedimage import ImageVolume, Spatial, backend
from eonmedimage.cli import main
from eonmedimage.io.volume import read_volume, write_volume
from eonmedimage.morphology import binary_morphology, distance_transform


@pytest.fixture(params=["python", "cpp"])
def engine(request, monkeypatch):
    impl = None if request.param == "python" else pytest.importorskip("_eonmed_native")
    monkeypatch.setattr(backend, "native", impl)
    return impl


def grid():
    return Spatial([13, -2, 101], [.4, .8, 1.6], [[0, -1, 0], [1, 0, 0], [0, 0, -1]])


@pytest.mark.parametrize("radius", [0., .3999999, .4, np.hypot(.4, .8), 1.2, 2.1])
def test_exact_physical_ball_and_pass_order(engine, radius):
    rng = np.random.default_rng(91)
    data = np.asfortranarray(rng.random((19, 13, 7)) > .8, dtype=np.uint8)
    data[3:15, 1:10, 2:6] = 1
    data[10, 3, 3] = 0
    mask = ImageVolume(data, grid(), "mask")
    # Brute-force offsets, independent of either implementation's choice
    # between a stencil and the Euclidean distance transform.
    x, y, z = np.ogrid[-6:7, -4:5, -2:3]
    ball = np.sqrt((.4*x)**2+(.8*y)**2+(1.6*z)**2) <= radius+1e-13
    for op, apply in [("dilate", ndi.binary_dilation), ("erode", ndi.binary_erosion),
                      ("open", ndi.binary_opening), ("close", ndi.binary_closing)]:
        result = binary_morphology(mask, op, radius)
        assert result.kind == "mask" and result.data.dtype == bool
        assert result.spatial.same(mask.spatial) and not result.data.flags.writeable
        np.testing.assert_array_equal(result.data, apply(data, structure=ball, border_value=0))
    np.testing.assert_array_equal(mask.data, data)


@pytest.mark.parametrize("shape", [(7, 5, 3), (1, 8, 3), (6, 1, 1)])
def test_signed_distances_in_mm_and_zero_exterior(engine, shape):
    data = np.zeros(shape, dtype=np.float32, order="F")
    data[0, 0, 0] = data[-1, -1, -1] = 1.
    mask = ImageVolume(data, grid(), "mask")
    inside = distance_transform(mask)
    outside = distance_transform(mask, "outside")
    signed = distance_transform(mask, "signed")
    coords = np.indices(shape).reshape(3, -1).T
    ends = np.array([[0,0,0], np.array(shape)-1])
    distances = np.linalg.norm((coords[:,None]-ends)*mask.spatial.spacing, axis=-1)
    np.testing.assert_allclose(outside.data, distances.min(axis=1).reshape(shape), atol=1e-14)
    np.testing.assert_allclose(inside.data, .4*data.astype(float))
    np.testing.assert_array_equal(signed.data, inside.data-outside.data)
    assert signed.spatial.same(mask.spatial) and signed.kind=="intensity"
    assert signed.data.dtype == np.float64 and not signed.data.flags.writeable
    np.testing.assert_array_equal(signed.data > 0, data)


def test_full_empty_very_large_radius_and_single_plane(engine):
    mask = ImageVolume(np.ones((7, 5, 1), bool), grid(), "mask")
    assert distance_transform(mask).data[3, 2, 0] == pytest.approx(1.6)
    assert distance_transform(mask).data[0, 2, 0] == pytest.approx(.4)
    assert not distance_transform(mask, "outside").data.any()
    empty = binary_morphology(mask, "erode", 1e8)
    assert not empty.data.any() and not distance_transform(empty).data.any()
    for op in ("dilate", "erode", "open", "close"):
        assert not binary_morphology(empty, op, 1e8).data.any()
    for mode in ("outside", "signed"):
        with pytest.raises(ValueError, match="foreground"):
            distance_transform(empty, mode)


def test_bad_parameters_and_mask_type(engine):
    mask = ImageVolume(np.ones((3, 4, 5)), grid(), "mask")
    for r in [-1, np.nan, np.inf, False, [.4], "1"]:
        with pytest.raises(ValueError):
            binary_morphology(mask, "open", r)
    with pytest.raises(ValueError):
        binary_morphology(mask, "other", .8)
    with pytest.raises(ValueError):
        distance_transform(mask, "other")
    with pytest.raises(ValueError):
        distance_transform(mask.with_data(mask.data, "intensity"))
    with pytest.raises(ValueError):
        binary_morphology(mask.with_data(mask.data.astype(int), "label"), "erode", 0)


def test_native_contract_and_shared_storage():
    cpp = pytest.importorskip("_eonmed_native")
    data = np.ones((3,4,5), np.uint8)
    mask = ImageVolume(data.T, grid(), "mask")
    with (patch.object(backend, "native", cpp),
          patch.object(cpp, "distance_transform", wraps=cpp.distance_transform) as edt,
          patch.object(cpp, "binary_morphology", wraps=cpp.binary_morphology) as morph):
        distance_transform(mask, "signed")
        binary_morphology(mask, "open", .8)
        for kernel in (edt, morph):
            assert np.shares_memory(kernel.call_args.args[0], mask.data)
    for bad in (data.T, data[0], data[:0], data.astype(np.int16), data*2):
        with pytest.raises(ValueError):
            cpp.distance_transform(bad, [1]*3)
        for radius in (1., 5.):
            with pytest.raises(ValueError):
                cpp.binary_morphology(bad, [1]*3, "close", radius)
    for spacing in ([1,0,1], [np.nan,1,1], [1e-300,1,1], [1,1,1e300]):
        with pytest.raises(ValueError):
            cpp.distance_transform(data, spacing)
        with pytest.raises(ValueError):
            cpp.binary_morphology(data, spacing, "erode", .5)


def test_cli_uses_exact_npz_output_path(engine, tmp_path):
    source = tmp_path / "mask.npz"
    field = tmp_path / "field.NPZ"
    other = tmp_path / "field.NPZ.npz"
    other.write_bytes(b"keep")
    mask = ImageVolume(np.ones((1, 1, 1), bool), grid(), "mask")
    write_volume(mask, source)
    assert main(["distance", str(source), str(field)]) == 0
    assert other.read_bytes() == b"keep"
    assert read_volume(field).data.item() == pytest.approx(min(mask.spatial.spacing))


@pytest.mark.parametrize("suffix", [".npz", ".mha"])
def test_filter_segment_close_measure_workflow(engine, suffix, tmp_path):
    if suffix == ".mha":
        pytest.importorskip("SimpleITK")
    source, smooth, segment, closed, field = [
        str(tmp_path / (name+suffix)) for name in ("强度", "平滑", "分割", "闭运算", "距离")]
    data = np.zeros((21, 13, 9), dtype=np.int16)
    data[3:14, 2:10, 2:7] = 300
    data[8, 6, :] = 0
    data[17:20, 2:6, 2:5] = 300
    image = ImageVolume(data, grid())
    write_volume(image, source)
    assert main(["gaussian", source, smooth, "--sigma-mm", ".2"]) == 0
    seed = list(map(str, image.spatial.world([5, 4, 3])))
    assert main(["segment", smooth, segment, "--low", "150", "--high", "350", "--seed", *seed]) == 0
    assert main(["morphology", segment, closed, "--operation", "close", "--radius-mm", ".8"]) == 0
    assert main(["distance", closed, field, "--mode", "signed"]) == 0
    before = read_volume(segment, "mask")
    result = read_volume(closed, "mask")
    measured = read_volume(field)
    assert not before.data[8,6,4] and result.data[8,6,4]
    assert not result.data[18,4,3]
    assert measured.spatial.same(image.spatial) and measured.shape == image.shape
    np.testing.assert_array_equal(measured.data > 0, result.data)
    assert main(["distance", closed, field, "--mode", "outside"]) == 2
    np.testing.assert_array_equal(read_volume(field).data, measured.data)
