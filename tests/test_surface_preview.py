import numpy as np
import pytest

from eonmedimage import ImageVolume, Spatial
from eonmedimage.mpr import reformat, rotation_basis
from eonmedimage.surface_preview import reconstruct, clip_display, plane_frames


def sample():
    grid = Spatial([10, -4, 7], [.9, .6, 2], [[0,-1,0],[1,0,0],[0,0,-1]])
    data = np.zeros((9,7,5), np.uint16)
    data[1:4,2:5,:2] = 300
    data[6:8,1:3,3:] = 7
    return ImageVolume(data, grid, "label")


def test_reflected_grid():
    volume = sample()
    layers = reconstruct(volume, [300, 7])
    mesh, info = layers[300]
    assert info["voxels"] == 18 and layers[7][1]["voxels"] == 8
    assert info["touches_border"] and info["components"] == 1
    assert info["voxel_volume_mm3"] == pytest.approx(18*.9*.6*2)
    assert mesh.quality()["signed_volume_mm3"] > 0
    np.testing.assert_allclose(mesh.points.min(axis=0), [7.3,-3.55,4])
    np.testing.assert_allclose(mesh.points.max(axis=0), [9.1,-.85,8])


@pytest.mark.parametrize("labels", [[], [0], [True], [7,7], [9], [7.0], list(range(1,10))])
def test_label_policy(labels):
    with pytest.raises(ValueError):
        reconstruct(sample(), labels)


def test_reject_dense_noise_before_extraction():
    data = np.indices((34,34,34)).sum(axis=0) % 2
    with pytest.raises(ValueError, match="budget"):
        reconstruct(ImageVolume(data, kind="label"), [1])


def test_exact_uint64_label():
    label = 2**63+9
    a = np.zeros((4,4,4), np.uint64)
    a[1,1,1], a[2,2,2] = label, label+1
    assert reconstruct(ImageVolume(a, kind="label"), [label])[label][1]["voxels"] == 1


def test_plane_frames_oblique():
    vol = sample()
    center = vol.spatial.world([2,3,1])
    mpr = reformat(vol.with_data(vol.data, "intensity"), center,
                   half_width_mm=3.1, pixel_step_mm=.5, basis_lps=rotation_basis([17,24,35]))
    for frame, matrix in zip(plane_frames(mpr), mpr["pixel_to_lps"]):
        np.testing.assert_allclose(frame[0], frame[-1])
        np.testing.assert_allclose(frame[:4].mean(axis=0), center)
        np.testing.assert_allclose((frame-center) @ matrix[:3,2], 0, atol=1e-12)
        assert np.linalg.norm(frame[1]-frame[0]) == pytest.approx(7)


@pytest.mark.parametrize("normal", [[1,0,0], [0,0,-1], np.array([1,2,3])/np.sqrt(14)])
def test_clip_area_partition(normal):
    vol = sample()
    mesh, info = reconstruct(vol, [300])[300]
    center = vol.spatial.world([2,3,.5])
    area = 0
    for direction in (np.array(normal), -np.array(normal)):
        p, f = clip_display(mesh, center, direction)
        assert len(f) and ((p-center) @ direction).min() >= -1e-12
        a, b, c = p[f].transpose(1,0,2)
        area += np.linalg.norm(np.cross(b-a,c-a), axis=1).sum()/2
    assert area == pytest.approx(info["surface_area_mm2"])


def test_clip_empty_and_invalid():
    mesh = reconstruct(sample(), [7])[7][0]
    assert not len(clip_display(mesh, [100,0,0], [1,0,0])[1])
    with pytest.raises(ValueError):
        clip_display(mesh, [0,0,0], [0,0,0])


def test_plot_layers():
    pytest.importorskip("plotly")
    from eonmedimage.surface_panel import figure
    v = sample()
    mpr = reformat(v.with_data(v.data,"intensity"), [8,-2,6], half_width_mm=5, pixel_step_mm=1)
    fig = figure(reconstruct(v,[300,7]), {300:("#ffffff",.4),7:("#000000",.7)}, mpr)
    assert [trace.type for trace in fig.data] == ["mesh3d"]*2 + ["scatter3d"]*4
    assert fig.data[0].opacity == .4 and fig.data[1].color == "#000000"
    assert fig.layout.scene.aspectmode == "data"


def test_workbench_brush_preview(tmp_path):
    pytest.importorskip("plotly")
    app = pytest.importorskip("streamlit.testing.v1")
    from eonmedimage.io.volume import write_volume
    from pathlib import Path
    path = tmp_path / "labels.npz"
    write_volume(sample(), path)
    at = app.AppTest.from_file(str(Path(__file__).resolve().parents[1] /
                                   "eonmedimage" / "workbench_app.py"), default_timeout=25).run()
    at.selectbox[0].select("Local segmentation editor").run()
    at.text_input(key="le_source").set_value(str(path))
    at.text_input(key="le_image").set_value(str(path))
    at.text_input(key="le_allowed").set_value("0 7 300")
    at.checkbox(key="le_review").check().run()
    at.button(key="le_load").click().run()
    at.checkbox(key="edit3d_show").check().run()
    assert not at.exception and not at.error
    assert len(at.get("plotly_chart")) == 1
    at.number_input(key="le_radius").set_value(.1)
    at.text_input(key="le_new").set_value("7")
    for action, count in [("le_apply",9), ("le_undo",8), ("le_redo",9)]:
        at.button(key=action).click().run()
        assert not at.error and not at.exception
        assert int(at.dataframe[0].value.iloc[0]["voxels"]) == count
    at.selectbox(key="edit3d_cut").select("axial").run()
    assert not at.exception and len(at.get("plotly_chart")) == 1
    at.selectbox[0].select("Linked MPR viewer").run()
    at.text_input(key="mpr_source").set_value(str(path))
    at.text_input(key="mpr_overlay").set_value(str(path))
    at.checkbox(key="mpr_reviewed").check().run()
    at.text_input(key="mpr_angles").set_value("10 15 20")
    at.checkbox(key="mpr3d_show").check().run()
    assert not at.error and not at.exception and len(at.get("plotly_chart")) == 1
