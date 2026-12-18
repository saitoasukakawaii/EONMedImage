"""Physical depth, labels and provenance in projected centerline strips."""
import json

import numpy as np
import pytest

from eonmedimage.cli import main
from eonmedimage import mpr
from eonmedimage.core.image import ImageVolume, Spatial
from eonmedimage.cpr_panel import render
from eonmedimage.io.volume import write_volume
from eonmedimage.vascular.cpr import pixel_lps
from eonmedimage.vascular.cpr_preview import pixel_info, preview_rgb, read_cpr
from eonmedimage.vascular.paths import VesselPath
from test_cpr import phantom, run
from test_cpr_panel import UI


def test_center_overlay_matches_single_at_half_voxels():
    grid = Spatial([12, -5, 30], [.8, 1.3, 2.1], mpr.rotation_basis([23, -17, 9]))
    image = ImageVolume(np.ones((12, 12, 12)), grid)
    path = VesselPath(grid.world([[4.5, 4, 2], [4.5, 4, 7]]))
    labels = image.with_data(np.indices(image.shape)[0], "label")
    for options in ({}, dict(projection="mean", slab_thickness_mm=1, slab_step_mm=.5)):
        data = run(image, path, half_width_mm=1, sample_step_mm=.5,
                   station_step_mm=2.1, overlay=labels, **options)
        np.testing.assert_array_equal(data["overlay"][0, :, 2], 5)
    mask = image.with_data(np.ones(image.shape, bool), "mask")
    data = run(image, path, overlay=mask, projection="mip", slab_thickness_mm=1, slab_step_mm=.5)
    np.testing.assert_array_equal(preview_rgb(data, 0, 0, 2, label_id=2**63), preview_rgb(data, 0, 0, 2))


@pytest.mark.parametrize("projection,sign", [("mip", 1), ("minip", -1), ("mean", 0)])
def test_bent_path_oblique_views_on_reflected_anisotropic_ramp(projection, sign):
    image, path, _ = phantom(np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]]))
    data = run(image, path, angles_deg=[17, 63, 131], projection=projection,
               slab_thickness_mm=2.5, slab_step_mm=.6)
    np.testing.assert_allclose(data["depth_offsets_mm"], np.linspace(-1.25, 1.25, 7))
    assert data["center_valid"].all() and np.all(data["valid_count"] == 7)
    # The derivative along tangent x offset direction determines which
    # end of the slab has the extremum. A symmetric mean recovers the center.
    gradient = np.array([2., -3., .7])
    for view, angle in enumerate(np.deg2rad(data["angles_deg"])):
        direction = np.cos(angle)*data["u_lps"] + np.sin(angle)*data["v_lps"]
        normal = np.cross(data["tangent_lps"], direction)
        centers = (data["origins_lps_mm"][:, None, :]
                   + data["offset_mm"][None, :, None]*direction[:, None, :])
        depths = sign*1.25*np.sign(normal @ gradient)
        expected = centers + depths[:, None, None]*normal[:, None, :]
        np.testing.assert_allclose(data["intensity"][view], expected @ gradient + 10,
                                   rtol=0, atol=1e-10)
        row = len(depths)//2
        at = (view, row, 2)
        info = pixel_info(data, *at)
        np.testing.assert_allclose(pixel_lps(data, *at), centers[row, 2])
        np.testing.assert_allclose(info["lps_mm"], centers[row, 2])
        if sign:
            assert info["peak_offset_mm"] == depths[row]
            np.testing.assert_allclose(info["peak_lps_mm"], expected[row, 2], atol=1e-12)
        else:
            assert info["peak_lps_mm"] is None and info["peak_offset_mm"] is None


def _strip(tmp_path, mode, y):
    # Straight z path. At 0 degrees each row runs along x, depth along y.
    image = ImageVolume(np.broadcast_to(np.array([12, -4, 100, 9, -10])[None, :, None], (3, 5, 3)))
    ids = np.arange(5, dtype=np.uint64) + np.uint64(2**63 + 17)
    labels = image.with_data(np.broadcast_to(ids[None, :, None], image.shape), "label")
    write_volume(image, tmp_path/"image.npz")
    write_volume(labels, tmp_path/"labels.npz")
    paths = dict(coordinate_system="LPS", units="mm", paths=[dict(points=[[0, y, 0], [0, y, 2]])])
    (tmp_path/"paths.json").write_text(json.dumps(paths), encoding="utf-8")
    spec = dict(image="image.npz", overlay="labels.npz", paths="paths.json", path_index=0,
                half_width_mm=1., sample_step_mm=1., station_step_mm=1., angles_deg=[0],
                projection=mode, slab_thickness_mm=4., slab_step_mm=1., reviewed=True)
    config, out = tmp_path/"config.json", tmp_path/"strip.npz"
    config.write_text(json.dumps(spec), encoding="utf-8")
    assert main(["cpr", str(config), str(out)]) == 0
    return out


@pytest.mark.parametrize("mode,value,label_index", [
    ("mip", 100., 2), ("minip", -10., 4), ("mean", 21.4, 2)])
def test_cli_strip_inspection_and_highlight(tmp_path, mode, value, label_index):
    out = _strip(tmp_path, mode, 2)
    meta, data = read_cpr(out)
    assert meta["version"] == 2 and meta["affine_image"] is False
    label = 2**63 + 17 + label_index
    ui = UI(out, label=str(label))
    render(ui)
    assert not ui.errors
    info, = ui.details
    assert info["projection"] == mode
    assert info["valid_count"] == info["sample_count"] == 5
    assert info["intensity"] == pytest.approx(value)
    assert info["label"] == str(label)
    assert data["overlay"].dtype == np.uint64
    rgb = preview_rgb(data, 0, -100, 110, label_id=label)
    assert rgb[0, 1, 2] > rgb[0, 1, 0]
    assert pixel_info(data, 0, 0, 0)["label"] is None
    np.testing.assert_array_equal(rgb[0, 0], [90, 28, 68])


@pytest.mark.parametrize("mode,value,y", [("mip", 12., 0), ("minip", -4., 1), ("mean", 4., None)])
def test_center_outside_with_two_valid_samples(tmp_path, mode, value, y):
    _, data = read_cpr(_strip(tmp_path, mode, -1))
    info = pixel_info(data, 0, 1, 1)
    assert info["valid"] and not info["center_valid"]
    assert info["valid_count"] == 2 and info["intensity"] == pytest.approx(value)
    assert info["lps_mm"] == [0., -1., 1.]
    if y is None:
        assert info["peak_lps_mm"] is None and info["label"] is None
        assert not np.any(data["overlay"])
    else:
        assert info["peak_lps_mm"] == [0., y, 1.]
        assert info["label"] == str(2**63 + 17 + y)
    outside = pixel_info(data, 0, 1, 0)
    assert not outside["valid"] and outside["valid_count"] == 0
    assert outside["peak_lps_mm"] is None and outside["intensity"] is None


@pytest.mark.parametrize("fault", ["missing", "version", "count", "off_grid", "gapped", "depths",
                                   "mode", "center", "mean_label", "mean_peak"])
def test_reject_inconsistent_projected_archive(tmp_path, fault):
    out = _strip(tmp_path, "mean" if fault.startswith("mean") else "mip", -1)
    meta, data = read_cpr(out)
    if fault == "missing":
        del data["valid_count"]
    elif fault == "version":
        meta["version"] = 1
    elif fault == "count":
        data["valid_count"][0, 0, 1] = 0
    elif fault == "off_grid":
        data["peak_offset_mm"][0, 0, 1] = 1.5
    elif fault == "gapped":
        # The voxel-center support is convex. A valid center and a peak
        # one sample away require at least two supported samples.
        data["center_valid"][0, 0, 1] = True
        data["valid_count"][0, 0, 1] = 1
        data["peak_offset_mm"][0, 0, 1] = 1.
    elif fault == "depths":
        data["depth_offsets_mm"][1] = .25
    elif fault == "mode":
        data["projection"] = np.array("minip")
    elif fault == "center":
        data["center_valid"] = np.array(True)
    elif fault == "mean_label":
        data["overlay"][0, 0, 1] = 13
    else:
        data["peak_offset_mm"] = np.where(data["valid"], 1., np.nan)
    np.savez_compressed(out, metadata=json.dumps(meta), **data)
    with pytest.raises(ValueError):
        read_cpr(out)


def test_combined_pixel_depth_budget():
    image = ImageVolume(np.ones((2, 2, 2)))
    path = VesselPath([[0, 0, 0], [0, 0, 1000]])
    with pytest.raises(ValueError, match="budget"):
        run(image, path, angles_deg=[0], half_width_mm=100, sample_step_mm=1,
            projection="mip", slab_thickness_mm=512, slab_step_mm=1)
