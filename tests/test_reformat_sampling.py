"""Shared sampling invariants for planar and curved reformats."""
import numpy as np
import pytest

from eonmedimage import ImageVolume, Spatial, mpr, slab
from eonmedimage.vascular.cpr import curved_reformat
from eonmedimage.vascular.paths import VesselPath


@pytest.fixture(params=("python", "cpp"), autouse=True)
def sampling_backend(request, monkeypatch):
    impl = None if request.param == "python" else pytest.importorskip("_eonmed_native")
    monkeypatch.setattr(slab, "native", impl)


@pytest.mark.parametrize("mode, sign", [("mip", 1), ("minip", -1)])
def test_distant_outliers_do_not_erase_local_peak(mode, sign):
    voxels = np.zeros((5, 5, 5))
    voxels[0, 0, :2] = [-1e16, 1e16]
    voxels[2, 2, 3] = sign
    result = mpr.reformat(ImageVolume(voxels), [2]*3, mode="plane", half_width_mm=1,
                          pixel_step_mm=1, projection=mode, slab_thickness_mm=2, slab_step_mm=1)
    assert result["intensity"][0, 1, 1] == sign
    assert result["peak_offset_mm"][0, 1, 1] == 1


@pytest.mark.parametrize("mode", ["single", "mip"])
def test_half_precision_image_with_floating_binary_overlay(mode):
    x, y, z = np.indices((5, 5, 5))
    image = ImageVolume((x + 4*y + 2*z + .5).astype(np.float16))
    mask = image.with_data((x >= 2).astype(np.float32), "mask")
    path = VesselPath([[2, 2, 1], [2, 2, 3]])
    options = dict(half_width_mm=1, overlay=mask, projection=mode)
    if mode == "mip":
        options.update(slab_thickness_mm=2, slab_step_mm=1)
    strip = curved_reformat(image, path, angles_deg=[0], sample_step_mm=1,
                            station_step_mm=1, **options)
    plane = mpr.reformat(image, [2]*3, mode="plane", pixel_step_mm=1, **options)
    # At zero degrees the strip's normal is +y and the plane's is +z.
    assert strip["intensity"][0, 1, 1] == (18.5 if mode == "mip" else 14.5)
    assert plane["intensity"][0, 1, 1] == (16.5 if mode == "mip" else 14.5)
    for result in (strip, plane):
        assert result["overlay"].dtype == np.bool_
        np.testing.assert_array_equal(result["overlay"][0], [[False, True, True]]*3)
    plain = mpr.preview_rgb(plane, 0, 0, 30)
    marked = mpr.preview_rgb(plane, 0, 0, 30, label_id=1)
    np.testing.assert_array_equal(np.any(marked != plain, axis=-1), plane["overlay"][0])


def test_oblique_boundary_pixel_and_inspector_use_same_lps_point():
    grid = Spatial([300, -400, -1300], [.5]*3, mpr.rotation_basis([25, -31, 8]))
    image = ImageVolume(np.ones((9, 9, 9), np.int16), grid)
    center = grid.world([4]*3)
    data = mpr.reformat(image, center, mode="plane", basis_lps=grid.direction,
                        half_width_mm=2, pixel_step_mm=.5)
    # Reconstructing this corner from the top-left translation instead of
    # the center can move it just outside the voxel-center tolerance.
    at = (0, 0, 8)
    point = center + 4*grid.matrix[:, 0] - 4*grid.matrix[:, 1]
    np.testing.assert_array_equal(mpr.pixel_info(data, *at)["lps_mm"], point)
    trace = mpr.depth_profile(image, data, *at)
    assert data["valid"][at] == np.isfinite(trace[0])
    np.testing.assert_array_equal(trace, [data["intensity"][at]])
