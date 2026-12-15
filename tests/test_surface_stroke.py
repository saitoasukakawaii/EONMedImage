import copy

import numpy as np
import pytest

from eonmedimage.label_editor import LabelSession, replay, save_proposal, verify_proposal
from eonmedimage.surface_pick import pick_stroke, view_geometry
from test_surface_pick import phantom, LABEL


def event(trail):
    return dict(revision="v1",yaw=0,pitch=0,trail=trail)


def test_drag_snaps_and_densifies():
    v,m = phantom(True)
    _,r = view_geometry(m)
    result = pick_stroke(v,m,LABEL,"v1",event([[-1/r,0],[1/r,0]]))
    assert result["indices_xyz"] == [[i,1,6] for i in range(6,1,-1)]
    assert result["label"] == str(LABEL)


@pytest.mark.parametrize("payload",[
    event([]), event([[0,0],[.8,.8]]),event([[False,0]]),event([[float("nan"),0]]),
    event([[0,0]]*257),dict(event([[0,0]]),revision="old"),dict(event([[0,0]]),yaw=7),
    event([[0,-.6],[0,.6]]*15)])
def test_bad_trail_rejected(payload):
    v,m = phantom()
    with pytest.raises(ValueError):
        pick_stroke(v,m,LABEL,"v1",payload)


def test_discontinuous_hidden_layer():
    v,m = phantom()
    data=v.data.copy()
    data[4:,1:4,:]=0
    v=v.with_data(data)
    from eonmedimage.surface_preview import reconstruct
    m=reconstruct(v,[LABEL])[LABEL][0]
    _,r=view_geometry(m)
    with pytest.raises(ValueError,match="discontinuity"):
        pick_stroke(v,m,LABEL,"v1",event([[-1/r,0],[1/r,0]]))


def test_physical_sweep_against_exhaustive_reference(tmp_path):
    v,_ = phantom(True)
    session = LabelSession(v,[LABEL,0,4])
    pts = [[2,1,3],[3,2,4],[4,3,5],[3,2,4],[2,1,3]]
    radius = 1.15
    xyz = v.spatial.world(np.indices(v.shape).transpose(1,2,3,0))
    distance = np.full(v.shape,np.inf)
    path = v.spatial.world(pts)
    for a,b in zip(path,path[1:]):
        d = b-a
        t = np.clip((xyz-a) @ d/(d@d),0,1)
        distance = np.minimum(distance,np.linalg.norm(xyz-a-t[...,None]*d,axis=-1))
    expected = v.data.copy()
    changed = (distance<=radius)&(expected==LABEL)
    expected[changed]=4
    preview=session.stroke(pts,radius,LABEL,4,preview=True)
    assert preview["changed_voxels"] == int(changed.sum()) and not session.can_undo
    assert session.stroke(pts,radius,LABEL,4)==preview
    pts[0][0]=0
    np.testing.assert_array_equal(session.volume().data,expected)
    session.undo()
    assert not session.can_undo
    np.testing.assert_array_equal(session.volume().data,v.data)
    session.redo()
    path=tmp_path/"proposal.npz"
    save_proposal(session,path)
    restored=verify_proposal(v,path)
    assert restored.report()==session.report()
    np.testing.assert_array_equal(restored.volume().data,expected)
    tampered=copy.deepcopy(session.report())
    tampered["events"][0]["changed_voxels"]+=1
    with pytest.raises(ValueError):
        replay(v,tampered)


def test_erase_and_budget_atomicity():
    v,_ = phantom()
    session=LabelSession(v,[LABEL,0,4],max_edits=3)
    pts=[[i,2,6] for i in range(2,6)]
    initial=session.report()
    with pytest.raises(ValueError,match="budget"):
        session.stroke(pts,.1,LABEL,0)
    assert session.report()==initial
    session.stroke(pts[:3]+pts[:3][::-1],.1,LABEL,0)
    assert np.count_nonzero(session.volume().data!=v.data)==3
    session.undo()
    before=session.report()
    with pytest.raises(ValueError,match="budget"):
        session.stroke(pts[:1],.1,LABEL,0)
    assert session.report()==before and session.can_redo


@pytest.mark.parametrize("bad",[[],[[1,2,3]],[[2,1,4],[4,1,4]],[[True,2,3]],
                                 [[2,2,3]]*257,[[2,2,-1]]])
def test_invalid_stroke_is_atomic(bad):
    v,_=phantom()
    s=LabelSession(v,[0,LABEL])
    with pytest.raises(ValueError):
        s.stroke(bad,.5,LABEL,0)
    assert not s.report()["events"]
