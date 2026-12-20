"""Independent physical-space checks for multiscale 3D vessel enhancement."""
import math

import numpy as np
import pytest

from eonmedimage import ImageVolume, Spatial
from eonmedimage.vessel_enhancement import enhance


@pytest.mark.parametrize("polarity,sign", [("bright", 1), ("dark", -1)])
def test_known_world_curvature_on_reflected_oblique_grid(polarity, sign):
    # A reflection across an oblique plane makes all three mixed derivatives
    # nonzero in voxel coordinates. The LPS eigenvalues remain 1, -5, -8.
    normal = np.array([1., 2., 2.])
    direction = np.eye(3) - 2*np.outer(normal, normal)/(normal @ normal)
    grid = Spatial([12, -5, 21], [.5, 1., 1.5], direction)
    xyz = np.moveaxis(np.indices((29, 17, 13)), 0, -1)
    x, y, z = np.moveaxis(grid.world(xyz) - grid.world([14, 8, 6]), -1, 0)
    field = 500 + 3*x - 2*y + sign*(x*x - 5*y*y - 8*z*z)/2
    image = ImageVolume(field, grid)
    sigma, gamma = 1.5, 17.
    result = enhance(image, sigmas_mm=[sigma], polarity=polarity, gamma=gamma)

    # Gaussian smoothing changes a quadratic by a constant. The normalized
    # principal curvatures are the exact physical curvatures times sigma².
    expected = ((1 - math.exp(-2*(5/8)**2)) * math.exp(-2/(5*8))
                * (1 - math.exp(-sigma**4*(1 + 25 + 64)/(2*gamma**2))))
    interior = np.s_[12:-12, 6:-6, 4:-4]  # Four sigma from each boundary.
    np.testing.assert_allclose(result.response.data[interior], expected, rtol=2e-6)
    np.testing.assert_array_equal(result.scale_mm.data[interior], sigma)
    for volume in (result.response, result.scale_mm):
        assert volume.shape == image.shape and volume.spatial.same(grid)
        assert volume.data.dtype == np.float32


@pytest.mark.parametrize("width", [1., 2.])
def test_gaussian_tube_selects_its_physical_scale(width):
    grid = Spatial(spacing=[.5, .75, 1.6])
    x, y, _ = np.indices((39, 29, 5))
    r2 = ((x - 19)*.5)**2 + ((y - 14)*.75)**2
    image = ImageVolume(160*np.exp(-r2/(2*width**2)), grid)
    result = enhance(image, sigmas_mm=[2., 1., 1.5], polarity="bright", gamma=50.)
    # For an infinite Gaussian tube the transverse normalized curvature is
    # 160*w²*s²/(w²+s²)². Its maximum of 40 occurs at s = w.
    expected = (1 - math.exp(-2)) * (1 - math.exp(-(40/50)**2))
    np.testing.assert_array_equal(result.scale_mm.data[19, 14, :], width)
    np.testing.assert_allclose(result.response.data[19, 14, :], expected, rtol=.03)
    reverse = enhance(image, sigmas_mm=[1., 1.5, 2.], polarity="dark", gamma=50.)
    assert not reverse.response.data[19, 14, :].any()
    assert not reverse.scale_mm.data[19, 14, :].any()


@pytest.mark.parametrize("transverse", [0, 4])
def test_sheet_and_saddle_are_suppressed(transverse):
    x, y, _ = np.indices((13, 13, 5))
    image = ImageVolume(100 - 8*(x-6)**2 + transverse*(y-6)**2)
    for polarity in ("bright", "dark"):
        result = enhance(image, sigmas_mm=[1.], polarity=polarity, gamma=10.)
        assert result.response.data[6, 6, 2] < 1e-8


@pytest.mark.parametrize("perturbation", [0., 1e-14, -1e-14, 1e-4, -1e-4])
def test_opposite_curvature_ties_have_no_arbitrary_polarity(perturbation):
    # Absolute eigenvalues tie for the choice of the smaller transverse
    # curvature. Invert the intensity and rotate the same quadratic.
    xyz = np.moveaxis(np.indices((11, 11, 11)), 0, -1) - 5
    for basis in (np.eye(3), np.array([[.6, -.8, 0], [.8, .6, 0], [0, 0, 1]])):
        x, y, z = np.moveaxis(xyz @ basis, -1, 0)
        data = (-2*x*x - y*y + (1 + perturbation)*z*z)/2
        scores = []
        for name, values in (("bright", data), ("dark", -data)):
            maps = enhance(ImageVolume(values), sigmas_mm=[1.], polarity=name, gamma=1.)
            scores.append(maps.response.data[5, 5, 5])
        assert scores[0] == scores[1]
        if perturbation < -1e-10:
            assert scores[0] > .1
        else:
            assert scores[0] == 0.
