"""Physical route and section comparisons with independent reference kernels."""
from pathlib import Path
from runpy import run_path
from unittest.mock import patch

import numpy as np
import pytest
from scipy.ndimage import distance_transform_edt
from skimage.measure import find_contours

from eonmedimage import ImageVolume, Spatial
from eonmedimage.io.volume import read_volume
from eonmedimage.vascular import paths, skeleton
from eonmedimage.vascular.path_editor import PathEditor

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def cpp():
    return pytest.importorskip("_eonmed_native")


@pytest.mark.parametrize("shape", [(1,7,4), (13,8,11), (8,3,2)])
def test_clearance(cpp,shape):
    spacing = [.21,1.7,.89]
    for a in (np.ones(shape,bool),np.random.default_rng(37).random(shape)>.2):
        a[0,0,:2] = True
        field,_ = cpp.routes(np.asfortranarray(a),spacing,[0,0,0],[[0,0,1]])
        ref = distance_transform_edt(np.pad(a,1),sampling=spacing)[1:-1,1:-1,1:-1]
        np.testing.assert_allclose(field,ref,rtol=1e-13)


def cost(p):
    w = p.radii**-2
    return np.sum(.5*(w[:-1]+w[1:])*np.linalg.norm(np.diff(p.points,axis=0),axis=1))


def test_multi_target_physical_cost(cpp):
    a = np.ones((21,17,13),bool)
    a[8:11,:11,:8] = False
    grid = Spatial([10,-8,14],[.3,1.2,2.1],np.diag([-1,1,1]))
    mask = ImageVolume(a,grid,"mask")
    start,left,right = grid.world([[2,2,2],[18,1,1],[19,12,9]])
    def extract(impl):
        with patch.object(paths,"native",impl):
            return paths.image_paths(mask,start,[left,right])
    for ref,p,repeat in zip(extract(None),extract(cpp),extract(cpp)):
        np.testing.assert_array_equal(p.points,repeat.points)
        np.testing.assert_allclose(p.points[[0,-1]],ref.points[[0,-1]])
        idx = np.rint(grid.index(p.points)).astype(int)
        assert a[tuple(idx.T)].all() and (np.abs(np.diff(idx,axis=0)).sum(axis=1)==1).all()
        assert cost(p)==pytest.approx(cost(ref),rel=1e-12)


def test_route_guards(cpp):
    a = np.ones((3,2,1),bool)
    a[1] = False
    for ends in ([],[[0,0,0]],[[0,1,0]]*2,[[1,0,0]],[[3,0,0]],[[0,1,0],[2,1,0]]):
        with pytest.raises(ValueError):
            cpp.routes(a,[1,1,1],[0,0,0],ends)
    with pytest.raises(ValueError):
        cpp.routes(a,[1,0,1],[0,0,0],[[0,1,0]])


def test_binary_topologies(cpp):
    for bits in range(1,512):
        a = np.pad(((bits>>np.arange(9))&1).reshape(3,3),1)
        ref = find_contours(a,.5)
        if len(ref)==1:
            np.testing.assert_array_equal(cpp.boundary(a),ref[0])
        else:
            with pytest.raises(ValueError):
                cpp.boundary(a)
    for a in (np.zeros((5,5)),np.eye(5),np.ones((5,5))):
        with pytest.raises(ValueError):
            cpp.boundary(a)


def test_section_nearest_and_support(cpp):
    a = np.arange(12,dtype=np.uint8).reshape(3,2,2)
    xyz = np.array([[[-.5,0,0],[.5,.5,.5],[2.49,1,1]]])
    np.testing.assert_array_equal(cpp.label_plane(a,xyz),[[0,7,11]])
    for v in (np.nan,-.51,2.5):
        xyz[0,1,0] = v
        assert cpp.label_plane(a,xyz) is None


def test_nonuniform_anchor_displacements(cpp):
    s = np.array([0.,2.,3.,7.,9.])
    base = np.arange(40.).reshape(5,4,2)
    shifts = np.stack([np.ones((4,2)),np.full((4,2),11.)])
    result = cpp.propagate(base,s,[1,3],shifts)
    np.testing.assert_array_equal(result,base+np.array([1,1,3,11,11])[:,None,None])
    for keys in ([1,1],[2,1],[1,5]):
        with pytest.raises(ValueError):
            cpp.propagate(base,s,keys,shifts)
    with pytest.raises(ValueError):
        cpp.propagate(base,s[::-1],[1,3],shifts)


def test_corner_graph_parity(cpp):
    rng = np.random.default_rng(147)
    for _ in range(20):
        a = rng.random((7,6,5))<.35
        assert set(map(tuple,cpp.skeleton_edges(a)))==set(skeleton._links(np.argwhere(a)))


def test_terminal_filter_and_guards():
    a = np.zeros((9,5,1),bool)
    a[1:8,1,0] = True
    a[4,2:4,0] = True
    grid = Spatial(spacing=[2,.5,1])
    result = skeleton.terminals(a,grid,2.)
    assert [e["terminal_length_mm"] for e in result["endpoints"]]==[6.,6.]
    assert result["excluded"][0]["terminal_length_mm"]==1.
    for threshold in (-1.,np.nan,10.,True):
        with pytest.raises(ValueError):
            skeleton.terminals(a,grid,threshold)
    a[1:8,3,0] = True
    a[1,2,0] = True
    with pytest.raises(ValueError,match="cyclic"):
        skeleton.terminals(a,grid,0.)
    a[4,:,:] = False
    with pytest.raises(ValueError,match="six-connected"):
        skeleton.propose(ImageVolume(a,grid,"mask"))


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    root = tmp_path_factory.mktemp("seeds")/"demo"
    run_path(str(ROOT/"scripts"/"branch_demo.py"))["generate"](root)
    return root/"branches.npz"


def reviewed(demo):
    e = PathEditor(read_volume(demo,"label"),1)
    e.set_source([0,0,5])
    e.set_target("Left",[-22,0,53])
    initial = e.extract()
    proposal = e.propose_seeds()
    assert len(proposal["endpoints"])==3
    for bad in (-1,3,True):
        with pytest.raises(ValueError):
            e.apply_seeds(bad)
    assert e.report is initial
    e.apply_seeds(1)
    assert e.report is None and len(e.extract()["segments"])==3
    return e,initial


def test_review_undo(demo):
    e,initial = reviewed(demo)
    e.undo()
    assert e.extract()==initial


def test_suggested_ports(demo):
    pytest.importorskip("vtkmodules.vtkFiltersCore")
    from eonmedimage.vascular.branch_ports import BranchPorts
    e,_ = reviewed(demo)
    mesh,_ = BranchPorts(e,6.).surface([1,2,3])
    q = mesh.quality()
    assert q["components"]==1 and not q["boundary_edges"] and not q["nonmanifold_edges"]


def test_review_workbench(demo):
    pytest.importorskip("plotly")
    app = pytest.importorskip("streamlit.testing.v1")
    at = app.AppTest.from_file(str(ROOT/"eonmedimage"/"workbench_app.py"),default_timeout=25).run()
    at.selectbox[0].select("Centerline branch editor").run()
    at.text_input(key="branch_path").set_value(str(demo))
    at.checkbox(key="branch_review").check().run()
    at.button(key="branch_load").click().run()
    at.button(key="branch_propose").click().run()
    assert at.button(key="branch_accept").disabled
    next(s for s in at.selectbox if s.label=="Source terminal").select(2).run()
    at.button(key="branch_accept").click().run()
    at.button(key="branch_extract").click().run()
    assert not at.exception and not at.error
    assert len(at.session_state["branch_session"][1].report["paths"])==2
