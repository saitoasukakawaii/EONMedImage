"""Synthetic, non-clinical checks of draft generation and edge adjustment."""
import json
from pathlib import Path
from runpy import run_path
import numpy as np
import pytest

from eonmedimage.vascular.tear_assist import mask_outline, snap_outline
from eonmedimage.vascular.tear_editor import TearEditor
from eonmedimage.vascular.tear_morphometry import measure_spec


@pytest.fixture
def case(tmp_path):
    root = tmp_path / "demo"
    run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "tear_demo.py"))["generate"](root)
    editor = TearEditor(root / "spec.json", root / "edge.npz")
    return editor, editor.plane("Proximal"), root


def test_snap_known_rectangle_and_replay(case):
    editor, plane, root = case
    seed = mask_outline(plane)
    before = json.dumps(seed)
    adjusted, stats = snap_outline(plane, seed, editor.intensity, 1.)
    assert json.dumps(seed) == before
    assert not editor.inspection()["contours"]
    assert not editor.inspection()["session_confirmed_planes"]
    assert plane.evaluate(seed)[1]["area_mm2"] == pytest.approx(5.5*7, abs=.2)
    assert plane.evaluate(adjusted)[1]["area_mm2"] == pytest.approx(4.5*7, abs=.4)
    moves = np.linalg.norm(np.subtract(adjusted, seed), axis=1)*plane.step
    assert 0 < moves.max() <= 1.000001
    assert stats["max_shift_mm"] == pytest.approx(moves.max())
    assert stats["moved_vertices"] == np.count_nonzero(moves>1e-9)
    editor.confirm("Proximal", adjusted)
    spec = root / "reviewed.json"
    spec.write_text(json.dumps(dict(editor.spec, contours=editor.contours)))
    assert measure_spec(spec, root / "report.json") == editor.report


def test_flat_ramp_and_invalid_inputs_preserve_review(case):
    editor, plane, root = case
    seed = mask_outline(plane)
    editor.confirm("Proximal", seed)
    before = json.dumps(editor.inspection())
    flat = editor.intensity.with_data(np.ones(editor.tl.shape))
    ramp = TearEditor(root / "spec.json", root / "intensity.npz").intensity
    for image, radius, slope in [(None, 1, 20), (flat, 1, 20), (ramp, 1, 1),
                                  (editor.intensity, 1, 1e6), (editor.intensity, 0, 20),
                                  (editor.intensity, 1, np.nan)]:
        with pytest.raises(ValueError):
            snap_outline(plane, seed, image, radius, slope)
    assert json.dumps(editor.inspection()) == before


@pytest.mark.parametrize("hole", [True, False])
def test_reject_multiple_boundaries(case, hole):
    _, plane, _ = case
    if hole:
        plane.image[190:210,190:210] = 0
    else:
        plane.image[10:20,10:20] = 3
    with pytest.raises(ValueError, match="one closed"):
        mask_outline(plane)
