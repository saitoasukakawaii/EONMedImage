import json

import numpy as np
import pytest

from eonmedimage.vascular.section_explorer import Explorer
from eonmedimage.vascular.section_track import SectionTrack
from test_section_explorer import spec


@pytest.mark.parametrize("direction", [None, [[0,1,0],[1,0,0],[0,0,1]]])
def test_nonuniform_blend_and_exact_open_mesh(tmp_path, direction):
    source = spec(tmp_path,direction=direction)
    path = tmp_path / "path.json"
    data = json.loads(path.read_text())
    points = data["paths"][0]["points"]
    points[1] = (.75*np.array(points[0])+.25*np.array(points[-1])).tolist()
    path.write_text(json.dumps(data))
    view = Explorer(source)
    before = view.export()
    track = SectionTrack(view,"true_lumen",0,2)
    initial = track.export()
    track.edit(0,track.base[0]+[.4,0])
    np.testing.assert_allclose(track.rings, track.base+[.4,0], atol=1e-10)
    track.edit(2,track.base[2]+[0,.4])
    np.testing.assert_allclose(track.rings[1], track.base[1]+[.3,.1], atol=1e-10)
    result = track.export()
    mesh = result["surface"]
    assert mesh["quality"]["nonmanifold_edges"]==0
    assert mesh["quality"]["signed_volume_mm3"] is None
    assert len(track.mesh.boundary_loops())==2
    assert len(mesh["triangles"])==128
    for j,r in enumerate(result["stations"]):
        assert r["anchor"] == (j!=1)
        assert mesh["points"][32*j:32*(j+1)]==r["points_lps_mm"]
        row = view.report["stations"][j]
        d = np.array(r["points_lps_mm"])-view.path.points[j]
        np.testing.assert_allclose(d @ row["normal_lps"],0,atol=1e-10)
        np.testing.assert_allclose(d @ row["u_lps"],track.rings[j,:,0],atol=1e-10)
    track.undo()
    track.undo()
    assert track.export()==initial
    assert before==view.export()


def test_atomic_rejection_and_bad_planes(tmp_path):
    view = Explorer(spec(tmp_path))
    track = SectionTrack(view,"false_lumen",1,2)
    before = json.dumps(track.export())
    ring = track.rings[0]
    for bad in [ring[::-1],ring+[12,0],ring[:-1],ring*np.nan,
                np.vstack([ring[1],ring[1:]])]:
        with pytest.raises(ValueError):
            track.edit(1,bad)
        assert json.dumps(track.export())==before and not track.history
    for name,start,stop in [("flap",0,2),("false_lumen",0,3),("true_lumen",0,0)]:
        with pytest.raises(ValueError):
            SectionTrack(view,name,start,stop)
    view.planes[1] = view.planes[1].copy()
    view.planes[1][2:5,2:5]=2
    with pytest.raises(ValueError,match="Station 1"):
        SectionTrack(view,"false_lumen",0,2)
    view.move(1,.2,0)
    with pytest.raises(ValueError,match="reviewed"):
        SectionTrack(view,"true_lumen",0,2)


def test_crop_blocked(tmp_path):
    with pytest.raises(ValueError,match="roi_edge_contact"):
        SectionTrack(Explorer(spec(tmp_path,width=3.)),"true_lumen",0,2)
