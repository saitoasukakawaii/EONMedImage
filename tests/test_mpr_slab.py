"""Independent physical and per-ray checks of thick-slab MPR."""
import numpy as np
import pytest

from eonmedimage import mpr
from eonmedimage.core.image import ImageVolume, Spatial


@pytest.mark.parametrize("projection", ["mip", "minip", "mean"])
def test_oblique_slab_in_reflected_anisotropic_grid(projection):
    # Exactly trilinear in image coordinates, nonlinear along oblique rays.
    def field(x, y, z):
        return 2*x - 3*y + z + (x-8)*(y-7)*(z-6)

    direction = mpr.rotation_basis([24, -31, 8]) @ np.diag([-1., 1., 1.])
    spatial = Spatial([23, -5, 40], [.7, 1.4, 2.2], direction)
    image = ImageVolume(field(*np.indices((17, 15, 13))), spatial)
    center = spatial.world([8.1, 7.2, 6.3])
    basis = mpr.rotation_basis([-13, 21, 30])
    data = mpr.reformat(image, center, half_width_mm=1, pixel_step_mm=.5,
                        basis_lps=basis, projection=projection,
                        slab_thickness_mm=5, slab_step_mm=1)
    depths = np.linspace(-2.5, 2.5, 7)
    np.testing.assert_allclose(data["depth_offsets_mm"], depths)
    assert data["valid"].all() and data["center_valid"].all()
    assert data["valid_count"].dtype == np.uint16
    assert np.all(data["valid_count"] == len(depths))
    x, y, z = basis.T
    row, col = (np.indices((5, 5)) - 2) * .5
    for view, (right, down, normal) in enumerate([(x, y, z), (x, -z, y), (y, -z, -x)]):
        plane = center + col[..., None]*right + row[..., None]*down
        points = plane[:, :, None, :] + depths[:, None]*normal
        values = field(*np.moveaxis(spatial.index(points), -1, 0))
        reduce = {"mip": np.max, "minip": np.min, "mean": np.mean}[projection]
        np.testing.assert_allclose(data["intensity"][view], reduce(values, axis=-1),
                                   rtol=0, atol=1e-10)
        profile = mpr.depth_profile(image, data, view, 1, 3)
        np.testing.assert_allclose(profile, values[1, 3], rtol=0, atol=1e-10)
        info = mpr.pixel_info(data, view, 1, 3)
        np.testing.assert_allclose(info["lps_mm"], plane[1, 3])
        assert info["projection"] == projection
        if projection == "mean":
            assert "peak_offset_mm" not in data
            assert info["peak_lps_mm"] is None and info["peak_offset_mm"] is None
        else:
            peak = (np.argmax if projection == "mip" else np.argmin)(values, axis=-1)
            np.testing.assert_allclose(data["peak_offset_mm"][view], depths[peak], atol=1e-12)
            np.testing.assert_allclose(info["peak_lps_mm"], points[1, 3, peak[1, 3]])


@pytest.mark.parametrize("projection, sign", [("mip", 1), ("minip", -1)])
def test_extrema_tie_order_and_exact_source_labels(projection, sign):
    # Adjacent rays resolve ties at center, nearest depth, and negative side.
    rays = np.array([[9, 9, 9, 9, 9], [9, 0, 0, 9, 0], [0, 9, 0, 9, 0]])
    image = ImageVolume(np.broadcast_to(sign*rays[:, None, :], (3, 3, 5)))
    ids = np.arange(5, dtype=np.uint64) + np.uint64(2**63)
    labels = image.with_data(np.broadcast_to(ids, image.shape), "label")
    data = mpr.reformat(image, [1, 1, 2], half_width_mm=1, pixel_step_mm=1,
                        mode="plane", overlay=labels, projection=projection,
                        slab_thickness_mm=4, slab_step_mm=1)
    assert data["overlay"].dtype == np.uint64
    np.testing.assert_array_equal(data["peak_offset_mm"][0, 1], [0, 1, -1])
    np.testing.assert_array_equal(data["overlay"][0, 1], ids[[2, 3, 1]])
    assert mpr.pixel_info(data, 0, 1, 2)["label"] == str(2**63 + 1)


@pytest.mark.parametrize("projection, expected_z", [("mip", 5), ("minip", 3), ("mean", 4)])
def test_label_at_tilted_half_voxel_uses_peak_or_mean_center(projection, expected_z):
    basis = mpr.rotation_basis([23, -17, 9])
    spatial = Spatial([12, -5, 30], [.8, 1.3, 2.1], basis)
    z = np.broadcast_to(np.arange(8), (9, 9, 8))
    image = ImageVolume(z, spatial)
    labels = image.with_data(z.astype(np.uint64) + np.uint64(2**63), "label")
    data = mpr.reformat(image, spatial.world([4, 4, 3.5]), half_width_mm=2,
                        pixel_step_mm=.5, mode="plane", basis_lps=basis, overlay=labels,
                        projection=projection, slab_thickness_mm=4.2, slab_step_mm=2.1)
    np.testing.assert_allclose(data["intensity"], expected_z - .5, rtol=0, atol=1e-12)
    assert np.all(data["overlay"] == np.uint64(2**63 + expected_z))


@pytest.mark.parametrize("projection, expected, peak", [
    ("mip", -5, 2), ("minip", -11, 1), ("mean", -8, None),
])
def test_partial_slab_with_center_outside_source(projection, expected, peak):
    image = ImageVolume(np.broadcast_to([-11, -5, 23], (3, 3, 3)))
    labels = image.with_data(np.broadcast_to([7, 8, 9], image.shape), "label")
    data = mpr.reformat(image, [0, 1, -1], half_width_mm=1, pixel_step_mm=1,
                        mode="plane", overlay=labels, projection=projection,
                        slab_thickness_mm=4, slab_step_mm=1)
    info = mpr.pixel_info(data, 0, 1, 1)
    assert info["valid"] and not info["center_valid"]
    assert info["valid_count"] == 2 and info["sample_count"] == 5
    assert info["intensity"] == expected and info["peak_offset_mm"] == peak
    assert info["label"] == (None if peak is None else str(6 + peak))
    if peak is None:
        assert not data["overlay"].any()
    np.testing.assert_allclose(mpr.depth_profile(image, data, 0, 1, 1),
                               [np.nan, np.nan, np.nan, -11, -5])
    empty = mpr.pixel_info(data, 0, 1, 0)
    assert not empty["valid"] and empty["valid_count"] == 0
    assert empty["intensity"] is empty["peak_lps_mm"] is empty["label"] is None
    assert np.isnan(data["intensity"][0, 1, 0])
    if peak is not None:
        assert np.isnan(data["peak_offset_mm"][0, 1, 0])
