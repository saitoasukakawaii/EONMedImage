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
