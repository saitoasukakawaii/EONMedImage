"""Physical pull resampling, boundary coverage and exact label transport."""
from unittest.mock import patch

import numpy as np
import pytest
from scipy.ndimage import affine_transform

from eonmedimage import ImageVolume, Spatial, backend, mpr, preprocessing as pp
from eonmedimage.registration import resample_affine


@pytest.fixture(params=("python", "cpp"))
def engine(request):
    impl = None if request.param == "python" else pytest.importorskip("_eonmed_native")
    with patch.object(backend, "native", impl):
        if impl is None:
            yield
        else:
            with patch.object(impl, "resample_affine", wraps=impl.resample_affine) as kernel:
                yield
                assert kernel.called


def reflected_grid(angles=(23, -37, 8)):
    direction = mpr.rotation_basis(angles) @ np.diag([-1., 1., 1.])
    return Spatial([23, -17, 11], [.7, 1.3, 2.1], direction)


def test_oblique_spacing_change_keeps_all_six_faces(engine):
    grid = reflected_grid([26, 20, 18])
    data = np.arange(7*5*3, dtype=np.int16).reshape(7, 5, 3)
    result = pp.resample(ImageVolume(data, grid), grid.spacing/2, fill=-1000)
    assert result.shape == (13, 9, 5)
    assert result.spatial.same(Spatial(grid.origin, grid.spacing/2, grid.direction))
    np.testing.assert_allclose(result.data[::2, ::2, ::2], data, atol=1e-11, rtol=0)


def test_coarse_localization_preserves_reflected_fov_and_boundary_signal(engine):
    from eonmedimage.ai_pipeline.cascade import coarse_image

    source = ImageVolume(np.full((14, 8, 5), 314, np.int16), reflected_grid())
    result = coarse_image(source, [1.6, 2.2, 3.7], max_voxels=500)
    assert result.shape == (7, 6, 4)
    np.testing.assert_allclose(result.spatial.world([6, 5, 3]), source.spatial.world([13, 7, 4]),
                               atol=1e-12, rtol=0)
    np.testing.assert_allclose(result.data, 314, atol=1e-11, rtol=0)


@pytest.mark.parametrize("dtype", [np.float32, np.uint16, np.int16])
def test_transposed_source_on_permuted_grid_with_partial_support(engine, dtype):
    grid = reflected_grid()
    x, y, z = np.indices((7, 5, 3))
    source = ImageVolume(np.asfortranarray(8 + 17*x + 3*y - 2*z, dtype=dtype), grid)
    assert source.data.flags.f_contiguous
    direction = grid.direction[:, [2, 1, 0]] * [1, 1, -1]
    target = Spatial(grid.world([5.75, -.2, .125]), [1.05, .65, .35], direction)
    shape = (7, 10, 14)
    result = pp.resample_to(source, target, shape, fill=-1234.5)
    i, j, k = np.indices(shape)
    x, y, z = 5.75 - .5*k, -.2 + .5*j, .125 + .5*i
    inside = (x >= 0) & (y >= 0) & (y <= 4) & (z <= 2)
    expected = np.where(inside, 8 + 17*x + 3*y - 2*z, -1234.5)
    assert result.spatial.same(target) and result.data.dtype == np.float64
    np.testing.assert_allclose(result.data, expected, atol=1e-11, rtol=0)


def test_registered_single_slice_uses_fixed_to_moving_lps(engine):
    grid = reflected_grid()
    ids = np.arange(20, dtype=np.uint64).reshape(1, 5, 4).T + np.uint64(2**63 + 19)
    moving = ImageVolume(ids, grid, "label")
    target = Spatial(grid.world([0, -1, 0]), grid.spacing, grid.direction)
    fixed = ImageVolume(np.zeros((4, 6, 1)), target)
    transform = np.eye(4)
    transform[:3, 3] = grid.matrix @ [.5, 1., 0.]
    # Pull (x,y,0) from (x+.5,y,0). Roundoff in the singleton axis
    # must not turn the entire registered slice into background.
    result = resample_affine(moving, fixed, transform)
    expected = np.zeros(fixed.shape, dtype=np.uint64)
    expected[:3, :5] = ids[1:]
    assert result.spatial.same(target) and result.kind == "label"
    assert result.data.dtype == np.uint64 and not result.data.flags.writeable
    np.testing.assert_array_equal(result.data, expected)


def test_uint64_ids_and_fill_do_not_pass_through_float64(engine):
    ids = np.arange(5, dtype=np.uint64) + np.uint64(2**63 + 19)
    source = ImageVolume(ids[:, None, None], kind="label")
    target = Spatial([-1, 0, 0], [.5, 1, 1])
    fill = 2**64 - 1
    result = pp.resample_to(source, target, (12, 1, 1), fill=fill)
    expected = np.full(12, fill, dtype=np.uint64)
    expected[2:11] = ids[[0, 1, 1, 2, 2, 3, 3, 4, 4]]
    assert result.data.dtype == np.uint64
    np.testing.assert_array_equal(result.data[:, 0, 0], expected)


def test_mask_just_outside_grid_and_just_below_half_tie(engine):
    source = ImageVolume(np.array([False, True, False])[:, None, None], kind="mask")
    target = Spatial([-1e-7, 0, 0], [.5, 1, 1])
    result = pp.resample_to(source, target, (6, 1, 1), fill=1)
    assert result.data.dtype == np.bool_ and result.kind == "mask"
    np.testing.assert_array_equal(result.data[:, 0, 0], [1, 0, 1, 1, 0, 1])


def test_cubic_remains_scipy_with_native_backend():
    cpp = pytest.importorskip("_eonmed_native")
    image = ImageVolume(np.random.default_rng(7).normal(size=(5, 6, 7)))
    target = Spatial([.2, .3, .4], [.75, 1., .5])
    shape = (9, 3, 5)
    ref = affine_transform(image.data, target.matrix, target.origin,
                           output_shape=shape, order=3, mode="constant", cval=-2.)
    with patch.object(backend, "native", cpp), patch.object(cpp, "resample_affine") as kernel:
        result = pp.resample_to(image, target, shape, order=3, fill=-2.)
        kernel.assert_not_called()
    np.testing.assert_allclose(result.data, ref, atol=1e-12, rtol=0)


@pytest.mark.parametrize("dtype", ["int16", ">u8", "int64", "uint32"])
def test_identity_registration_preserves_oblique_outer_planes_and_dtype(engine, dtype):
    grid = Spatial([300, -400, 1132], [.7, .8, 2.5], reflected_grid([23, -42, 15]).direction)
    data = np.full((13, 9, 8), np.iinfo(dtype).max, dtype=dtype, order="F")
    image = ImageVolume(data, grid, "label")
    result = resample_affine(image, image, np.eye(4))
    assert result.data.dtype == data.dtype
    np.testing.assert_array_equal(result.data, data)


def test_nearest_integer_background_and_unsigned_limits(engine):
    target = Spatial([-1, 0, 0])
    image = ImageVolume(np.array([1, -2], np.int16)[:, None, None])
    for fill, expected in ((-1.5, -2), (1e9, 32767), (-1e9, -32768)):
        data = pp.resample_to(image, target, (3, 1, 1), order=0, fill=fill).data
        np.testing.assert_array_equal(data[:, 0, 0], [expected, 1, -2])
    labels = image.with_data(np.zeros(image.shape, np.uint64), "label")
    for fill in (-1, np.float64(2**64), .5):
        with pytest.raises(ValueError):
            pp.resample_to(labels, target, labels.shape, fill=fill)


def test_converted_float16_and_tiled_oblique_cubic(monkeypatch):
    image = ImageVolume(np.arange(60, dtype=np.float16).reshape(3, 4, 5))
    target = Spatial([.125, .25, -.125], [.5, .75, 1.], mpr.rotation_basis([13, 24, 5]))
    shape = (6, 5, 5)
    monkeypatch.setattr(pp, "_TILE_VOXELS", 7)
    for order in (0, 1, 3):
        expected = affine_transform(image.data.astype(float), target.matrix, target.origin,
                                    output_shape=shape, order=order, mode="constant", cval=-7.)
        actual = pp.resample_to(image, target, shape, order=order, fill=-7.)
        assert actual.data.dtype == (np.float16 if order == 0 else np.float64)
        np.testing.assert_allclose(actual.data, expected, atol=1e-12, rtol=0)


def test_native_rejects_bad_buffers_and_dimensions():
    cpp = pytest.importorskip("_eonmed_native")
    data = np.ones((3, 4, 5), np.int16)
    # Equivalent NumPy dtype descriptors need not be the same Python object.
    view = data.view(data.dtype.newbyteorder("="))
    result = cpp.resample_affine(view, data.shape, np.eye(3), [0]*3, 1, 0, 0.)
    np.testing.assert_array_equal(result, data)
    misaligned = np.ndarray(data.shape, data.dtype, buffer=bytearray(data.nbytes+1), offset=1)
    for invalid in (data.T, misaligned, data[0], data.astype(np.float16), data[:0]):
        with pytest.raises(ValueError):
            cpp.resample_affine(invalid, data.shape, np.eye(3), [0]*3, 0, 0, 0.)
    for shape, order, tol in [((0, 2, 3), 1, 0.), ((128000001, 1, 1), 1, 0.),
                              (data.shape, 3, 0.), (data.shape, 1, np.nan)]:
        with pytest.raises(ValueError):
            cpp.resample_affine(data, shape, np.eye(3), [0]*3, order, 0, tol)
    with pytest.raises(ValueError):
        cpp.resample_affine(data, data.shape, np.eye(3), [0, np.inf, 0], 1, 0, 0.)
