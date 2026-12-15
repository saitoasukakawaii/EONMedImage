"""Physical checks independent of canvas rendering."""
import json

import numpy as np
import pytest

from eonmedimage.io.volume import write_volume
from eonmedimage.vascular.tear_editor import TearEditor
from eonmedimage.vascular.tear_morphometry import measure_spec
from test_tear_morphometry import phantom


def fixture_spec(root, direction=None, **changes):
    for name, mask in zip(("tl", "fl", "opening"), phantom(direction)):
        write_volume(mask, root / (name + ".npz"))
    spec = dict(true_lumen="tl.npz", false_lumen="fl.npz", tears={"A": "opening.npz"},
                reviewed=True, coordinate_system="LPS", units="mm")
    spec.update(changes)
    path = root / "spec.json"
    path.write_text(json.dumps(spec))
    return path


@pytest.mark.parametrize("direction", [np.eye(3), np.diag([-1., 1., 1.]),
    np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])])
def test_physical_rectangle_and_replay(tmp_path, direction):
    source = fixture_spec(tmp_path, direction)
    editor = TearEditor(source)
    plane = editor.plane("A")
    assert plane.image[200, 200] == 3
    rect = np.array([[-1.5, -4], [1.5, -4], [1.5, 4], [-1.5, 4]])
    pixels = (rect / plane.step + 200).tolist()
    pts, draft = plane.evaluate(pixels)
    assert not editor.export()["contours"]
    np.testing.assert_allclose(editor.tl.spatial.index(pts)[:, 0], 4)
    assert draft["area_mm2"] == pytest.approx(24)
    assert draft["projected_perimeter_mm"] == pytest.approx(22)
    editor.confirm("A", pixels)
    assert editor.row("A")["reviewed_planar_contour"]["area_mm2"] == pytest.approx(24)
    updated = tmp_path / "reviewed.json"
    updated.write_text(json.dumps(dict(editor.spec, contours=editor.contours)))
    assert "contours" not in json.loads(source.read_text())
    assert measure_spec(updated, tmp_path / "report.json") == editor.report
    assert TearEditor(updated).export() == editor.export()


def test_rejection_preserves_reviewed_outline(tmp_path):
    editor = TearEditor(fixture_spec(tmp_path))
    editor.confirm("A", [[180, 180], [220, 180], [200, 220]])
    before = json.dumps(editor.export())
    for points in ([[180, 180], [220, 220], [220, 180], [180, 220]],
                   [[300, 200], [310, 200], [310, 210]],
                   [[180, 180], [180, 180], [200, 220]],
                   [[180, 180], [401, 200], [200, 220]]):
        with pytest.raises(ValueError):
            editor.confirm("A", points)
        assert json.dumps(editor.export()) == before


@pytest.mark.parametrize("changes", [{"reviewed": False}, {"contours": []}, {"units": "cm"}])
def test_invalid_spec(tmp_path, changes):
    with pytest.raises(ValueError):
        TearEditor(fixture_spec(tmp_path, **changes))


def test_linked_intensity_ramp_and_oblique_review(tmp_path):
    from eonmedimage.core.image import ImageVolume
    source = fixture_spec(tmp_path, np.diag([-1.,1.,1.]))
    spatial = phantom(np.diag([-1.,1.,1.]))[0].spatial
    x,y,z = np.indices((9,10,12))
    path = tmp_path / "ramp.npz"
    write_volume(ImageVolume((10*x+5*y+2*z).astype(np.int16), spatial), path)
    editor = TearEditor(source, path)
    pose = (25., -15., .05)
    plane = editor.plane("A", pose)
    f = plane.frame
    np.testing.assert_allclose(f.origin, spatial.world([4,4,5.5]) + .05*f.tangent)
    np.testing.assert_allclose(np.cross(f.u, f.v), f.tangent)
    images = list(plane.views(editor.intensity, level=127.5, width=255, opacity=0))
    assert len(images)==3
    for img,(a,b) in zip(images, [(f.u,f.v), (f.u,f.tangent), (f.v,f.tangent)]):
        for dx,dy in [(0,0), (5,-6), (-3,4)]:
            idx = spatial.index(f.origin + plane.step*(dx*a + dy*b))
            expected = round(idx @ [10,5,2])
            assert np.all(img[200+dy,200+dx] == expected)
        assert np.any(np.all(img==[132,56,116],axis=2)) or img is images[0]
    pixels = [[190,190],[210,190],[210,210],[190,210]]
    editor.confirm("A",pixels,pose)
    view = editor.inspection()["session_confirmed_planes"]["A"]
    assert view["intensity_sha256"] == editor.intensity_hash
    assert view["tilt_u_deg"] == 25.
    points = np.array(editor.contours["A"]["points_lps_mm"])
    np.testing.assert_allclose((points-f.origin) @ f.tangent,0,atol=1e-10)
    assert editor.row("A")["reviewed_planar_contour"]["area_mm2"] == pytest.approx((20*plane.step)**2)
    updated = tmp_path / "rotated.json"
    updated.write_text(json.dumps(dict(editor.spec, contours=editor.contours)))
    assert measure_spec(updated,tmp_path / "rotated-report.json") == editor.report


def test_reject_misaligned_cta_and_empty_plane(tmp_path):
    from eonmedimage.core.image import ImageVolume, Spatial
    source = fixture_spec(tmp_path)
    path = tmp_path / "shift.npz"
    write_volume(ImageVolume(np.zeros((9,10,12)), Spatial([11,20,30],[.5,1.,2.])),path)
    with pytest.raises(ValueError,match="voxel grid"):
        TearEditor(source,path)
    editor = TearEditor(source)
    for pose in [(91,0,0),(0,0,np.nan),(0,0,1)]:
        with pytest.raises(ValueError):
            editor.plane("A",pose)
    assert not editor.inspection()["session_confirmed_planes"]
    with pytest.raises(ValueError):
        list(editor.plane("A").views(width=0))
