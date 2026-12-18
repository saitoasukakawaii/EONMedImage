"""Local enhancement review on two disconnected tubes in a native anisotropic grid."""
import json
from pathlib import Path

import numpy as np
import pytest

from eonmedimage import ImageVolume, Spatial, workbench
from eonmedimage.io.volume import read_volume, write_volume


def test_downsampled_crosshair_keeps_inspected_voxel():
    from types import SimpleNamespace
    from eonmedimage.vessel_enhancement_panel import _preview
    point = (257, 257, 1)
    source = np.zeros((512, 512, 3), np.uint8)
    source[point] = 1
    image = ImageVolume(source)
    result = SimpleNamespace(response=image, scale_mm=image, sigmas_mm=(1.,))
    panels = _preview(image, result, image.with_data(source, "mask"), 2, point, 0., 1.)
    x = int((point[0]+.5)*panels[0].shape[1]/512)
    for plane in panels[:3]:
        np.testing.assert_array_equal(plane[x, x], [255, 255, 255])
    assert panels[3][x, x, 2] > panels[3][x, x, 0]


@pytest.fixture
def viewer(tmp_path):
    app = pytest.importorskip("streamlit.testing.v1")
    x, y, z = np.ogrid[-8:8:33j, -4.5:4.5:19j, -4:4:9j]
    signal = 400*np.exp(-((abs(x)-4)**2+y**2)/2) + 0*z
    image = ImageVolume(signal, Spatial([-8, -4.5, -4], [.5, .5, 1]))
    write_volume(image, tmp_path/"image.npz")
    roi = image.with_data(np.broadcast_to(x < 0, signal.shape), "mask")
    write_volume(roi, tmp_path/"roi.npz")
    at = app.AppTest.from_file(str(Path(workbench.__file__).with_name("workbench_app.py")),
                               default_timeout=30).run()
    at.selectbox[0].select("Vessel enhancement").run()
    at.text_input(key="ve_source").set_value(str(tmp_path/"image.npz")).run()
    assert not at.exception and not at.button
    at.checkbox(key="ve_review").check().run()
    return at


def test_seeded_preview_export_and_review_gate(viewer, tmp_path):
    at = viewer
    at.button(key="ve_run").click().run()
    assert not at.error and not at.exception
    assert len(at.get("image") or at.get("imgs")) == 4
    at.number_input(key="ve_index_0").set_value(8).run()
    info = json.loads(at.json[-1].value)
    assert info["lps_mm"] == [-4., 0., 0.] and info["candidate"]
    assert info["response"] > .3 and info["sigma_mm"] == pytest.approx(1.2)
    at.button(key="ve_set_seed").click().run()
    assert at.text_area(key="ve_seeds").value == "-4.0 0.0 0.0"
    out = tmp_path/"maps"
    at.text_input(key="ve_output").set_value(str(out)).run()
    at.button(key="ve_save").click().run()
    assert not at.error and not at.exception and at.success
    mask = read_volume(out/"candidate.npz", "mask")
    assert mask.data[8, 9, 4] and not mask.data[24, 9, 4]
    assert mask.spatial.same(read_volume(tmp_path/"image.npz").spatial)
    assert read_volume(out/"response.npz").data[8, 9, 4] == pytest.approx(info["response"])
    assert read_volume(out/"scale_mm.npz").data[8, 9, 4] == pytest.approx(info["sigma_mm"])
    before = (out/"report.json").read_bytes()
    at.button(key="ve_save").click().run()
    assert at.error and "already exists" in at.error[0].value
    assert (out/"report.json").read_bytes() == before
    at.checkbox(key="ve_review").uncheck().run()
    assert not at.button and not at.json and "ve_session" not in at.session_state


def test_roi_and_changed_controls_cannot_export_old_result(viewer, tmp_path):
    at = viewer
    at.text_input(key="ve_roi").set_value(str(tmp_path/"roi.npz"))
    at.button(key="ve_run").click().run()
    at.number_input(key="ve_index_0").set_value(24).run()
    info = json.loads(at.json[-1].value)
    assert info["response"] == 0 and not info["candidate"]
    at.radio(key="ve_axis").set_value("X").run()
    assert not at.exception and at.slider(key="ve_slice_0").max == 32
    at.text_area(key="ve_seeds").set_value("4 0 0").run()
    assert at.error and not at.json and len(at.button) == 1
    at.text_area(key="ve_seeds").set_value("")
    at.number_input(key="ve_high").set_value(.01).run()
    assert at.error and not at.json and len(at.button) == 1
    at.number_input(key="ve_high").set_value(1.).run()
    assert not at.error and "No voxels" in at.warning[-1].value
    assert not json.loads(at.json[-1].value)["candidate"]
    at.radio(key="ve_polarity").set_value("dark").run()
    assert not at.exception and "changed" in at.warning[-1].value and not at.json
    assert "ve_session" not in at.session_state
    at.text_input(key="ve_scales").set_value("0.01")
    at.button(key="ve_run").click().run()
    assert at.error and not at.json and len(at.button) == 1


def test_changed_source_file_invalidates_save(viewer, tmp_path):
    at = viewer
    at.button(key="ve_run").click().run()
    out = tmp_path/"maps"
    at.text_input(key="ve_output").set_value(str(out)).run()
    write_volume(ImageVolume(np.zeros((7, 7, 7))), tmp_path/"image.npz")
    at.button(key="ve_save").click().run()
    assert not at.exception and "changed" in at.warning[-1].value and not at.json and not out.exists()


def test_optional_mha_export_without_refiltering(viewer, tmp_path):
    pytest.importorskip("SimpleITK")
    at = viewer
    at.button(key="ve_run").click().run()
    out = tmp_path/"with-mha"
    at.selectbox(key="ve_format").select("NPZ + MHA")
    at.text_input(key="ve_output").set_value(str(out)).run()
    at.button(key="ve_save").click().run()
    assert not at.exception and not at.error and at.success
    for name in ("response", "candidate", "scale_mm"):
        a = read_volume(out/f"{name}.mha")
        b = read_volume(out/f"{name}.npz")
        assert a.spatial.same(b.spatial)
        np.testing.assert_array_equal(a.data, b.data)
