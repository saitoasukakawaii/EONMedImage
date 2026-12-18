"""Projection limits, archive compatibility and numerical edge cases."""
import json

import numpy as np
import pytest

from eonmedimage import ImageVolume, mpr, slab
from eonmedimage.cli import main
from eonmedimage.io.volume import write_volume


@pytest.mark.parametrize("mode,thickness,step", [
    ("single", 1, 1), ("max", 1, 1), ([], 1, 1),
    ("mip", None, 1), ("minip", 3, None), ("mean", True, 1),
    ("mean", 1, False), ("mip", 0, 1), ("mip", -1, 1),
    ("mip", 1, np.inf), ("mean", np.nan, 1), ("mean", 10**400, 1),
    ("minip", 1, 1e-310), ("minip", 513, 1),
])
def test_reject_invalid_requests(mode, thickness, step):
    with pytest.raises(ValueError):
        slab.depth_grid(mode, thickness, step, 9)


def test_depth_and_combined_sample_budgets():
    assert len(slab.depth_grid("mip", 512, 1, 9)) == slab.MAX_DEPTH_SAMPLES
    np.testing.assert_array_equal(slab.depth_grid("mean", 1, 10, 9), [-.5, 0, .5])
    with pytest.raises(ValueError, match="budget"):
        mpr.reformat(ImageVolume(np.ones((1, 1, 1))), [0]*3,
                     half_width_mm=512, pixel_step_mm=1, projection="mip",
                     slab_thickness_mm=20, slab_step_mm=1)


@pytest.mark.parametrize("mode", ["minip", "mip"])
@pytest.mark.parametrize("magnitude", [1000, 1e-20])
def test_cancelling_signed_intensities_keep_center_label(mode, magnitude):
    x = np.array([-magnitude, magnitude])[:, None, None]
    image = ImageVolume(np.broadcast_to(x, (2, 10, 10)))
    overlay = image.with_data(np.indices(image.shape)[2], "label")
    data = mpr.reformat(image, [.5, 4.2, 5.4], half_width_mm=.1, pixel_step_mm=.1,
                        mode="plane", projection=mode, slab_thickness_mm=6, slab_step_mm=.4,
                        overlay=overlay)
    assert data["peak_offset_mm"][0, 1, 1] == 0
    assert data["overlay"][0, 1, 1] == 5


@pytest.mark.parametrize("dtype,value", [(np.float16, -1.5), (np.float64, 1e307)])
def test_flat_oblique_plateau_and_long_mean(dtype, value):
    image = ImageVolume(np.full((9, 9, 9), value, dtype=dtype))
    for mode in ("mip", "minip", "mean"):
        data = mpr.reformat(image, [4]*3, mode="plane", half_width_mm=1, pixel_step_mm=.5,
                            basis_lps=mpr.rotation_basis([14, 23, 51]), projection=mode,
                            slab_thickness_mm=6, slab_step_mm=.25)
        np.testing.assert_allclose(data["intensity"], value, rtol=1e-14, atol=0)
        if mode != "mean":
            np.testing.assert_array_equal(data["peak_offset_mm"], 0)


@pytest.mark.parametrize("mode", ["single", "mip", "mean"])
def test_cli_metadata_and_depth_roundtrip(tmp_path, capsys, mode):
    image = ImageVolume(np.indices((5, 5, 7))[2].astype(np.int16))
    write_volume(image, tmp_path/"ramp.npz")
    body = dict(image="ramp.npz", center_lps_mm=[2, 2, 3], reviewed=True, mode="plane",
                coordinate_system="LPS", units="mm", half_width_mm=1, pixel_step_mm=1)
    if mode != "single":
        body.update(projection=mode, slab_thickness_mm=5, slab_step_mm=1)
    spec, out = tmp_path/"mpr.json", tmp_path/"new.npz"
    spec.write_text(json.dumps(body), encoding="utf-8")
    args = ["mpr", str(spec), str(out)]
    assert main(args) == 0
    summary = json.loads(capsys.readouterr().out)
    with np.load(out, allow_pickle=False) as archive:
        meta = json.loads(archive["metadata"].item())
        data = {k: archive[k] for k in archive if k != "metadata"}
    slab.validate_projection(meta, data)
    assert meta["version"] == (1 if mode == "single" else 2)
    if mode == "single":
        assert summary == {"shape": [1, 3, 3], "valid_pixels": 9}
        assert "depth_offsets_mm" not in data
    else:
        assert summary["projection"] == mode and summary["sample_count"] == 7
        assert meta["slab_thickness_mm"] == 5 and meta["slab_step_mm"] == pytest.approx(5/6)
        assert meta["overlay_depth"] == ("peak" if mode == "mip" else "center")
    info = mpr.pixel_info(data, 0, 1, 1)
    assert info["intensity"] == pytest.approx(5.5 if mode == "mip" else 3)
    expected = [3.] if mode == "single" else np.linspace(.5, 5.5, 7)
    np.testing.assert_allclose(mpr.depth_profile(image, data, 0, 1, 1), expected)
    before = out.read_bytes()
    assert main(args) == 2 and out.read_bytes() == before
