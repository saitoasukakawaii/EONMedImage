import math

import numpy as np
import pytest

from eonmedimage import ImageVolume, Spatial
from eonmedimage.label_editor import LabelSession, replay
from eonmedimage.surface_pick import pick, view_geometry
from eonmedimage.surface_preview import reconstruct

LABEL = 2**63 + 123


def phantom(reflect=False):
    data = np.zeros((9,11,13),np.uint64)
    data[2:7,1:4,3:10] = LABEL
    data[2:7,7:10,3:10] = LABEL
    direction = np.diag([-1,1,1]) if reflect else np.eye(3)
    v = ImageVolume(data,Spatial([10,20,-30],[.5,1,2],direction),"label")
    return v,reconstruct(v,[LABEL])[LABEL][0]


def event(**kwargs):
    return dict(dict(revision="v1",yaw=0.,pitch=0.,x=0.,y=0.),**kwargs)


@pytest.mark.parametrize("yaw,y,hit",[(0,1,20.5),(math.pi,9,29.5)])
@pytest.mark.parametrize("reflect",[False,True])
def test_nearest_layer_and_reversal(yaw,y,hit,reflect):
    v,m = phantom(reflect)
    result = pick(v,m,LABEL,"v1",event(yaw=yaw))
    assert result["label"] == str(LABEL)
    assert result["index_xyz"] == [4,y,6]
    assert result["hit_lps_mm"][1] == pytest.approx(hit)
    assert result["snap_mm"] == pytest.approx(.5)
    np.testing.assert_allclose(result["center_lps_mm"],v.spatial.world([4,y,6]))


def test_tilted_camera_and_off_axis_click():
    v,m = phantom()
    center,radius = view_geometry(m)
    # Looking down from superior. Offset from the screen center to the first slab.
    evt = event(pitch=math.pi/2,x=.5/radius,y=-3/radius)
    result = pick(v,m,LABEL,"v1",evt)
    assert result["index_xyz"] == [5,2,9]
    np.testing.assert_allclose(result["hit_lps_mm"],[12.5,22,-11],atol=1e-10)


@pytest.mark.parametrize("evt",[None,{},event(revision="old"),event(x=.98,y=.98),
                                event(x=True),event(yaw=float("nan")),event(pitch=2),
                                event(x=float("inf")),event(label=1)])
def test_invalid_or_stale(evt):
    v,m = phantom()
    with pytest.raises(ValueError):
        pick(v,m,LABEL,"v1",evt)


def test_pick_brush_undo_redo_replay():
    v,m = phantom()
    session = LabelSession(v,[0,2,LABEL])
    result = pick(v,m,LABEL,"v1",event())
    assert session.report()["net_changed_voxels"] == 0
    stroke = session.brush(result["center_lps_mm"],.6,int(result["label"]),2)
    assert stroke["changed_voxels"] == 3
    session.undo()
    np.testing.assert_array_equal(session.volume().data,v.data)
    session.redo()
    np.testing.assert_array_equal(replay(v,session.report()).volume().data,session.volume().data)
