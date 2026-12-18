"""Cross-backend surface qualification on synthetic labels and oblique cuts."""
import io
import json
from pathlib import Path
from runpy import run_path
from unittest.mock import patch
import zipfile

import numpy as np
import pytest
from skimage.measure import marching_cubes

from eonmedimage import ImageVolume, Spatial, reconstruction as rec
from eonmedimage.io.branch_exchange import package
from eonmedimage.io.surface_exchange import _vtp, tagged_surface
from eonmedimage.io.volume import read_volume
from eonmedimage.vascular import branch_ports as ports
from eonmedimage.vascular.path_editor import PathEditor

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def cpp():
    return pytest.importorskip("_eonmed_native")


def test_all_stencils_and_shared_edges(cpp):
    cases = rec._binary_cases()
    rng = np.random.default_rng(1701)
    cubes = [((k>>np.arange(8))&1).reshape(2,2,2) for k in range(1,255)]
    cubes += [rng.random((9,10,11))<.43 for _ in range(12)]
    for cube in cubes:
        a = np.pad(cube.astype(np.uint8),1)
        p,f,_,_ = marching_cubes(a,.5,gradient_direction="ascent",allow_degenerate=False)
        x,t = cpp.binary_surface(a,cases)
        np.testing.assert_array_equal(x,p)
        np.testing.assert_array_equal(t,f)


def phantom():
    x,y,z = np.ogrid[:22,:19,:17]
    grid = Spatial([10,-6,3],[.3,.8,1.5],[[0,-1,0],[1,0,0],[0,0,-1]])
    return ImageVolume((x-9)**2+(y-8)**2+(z-8)**2<=8**2,grid,"mask")


def test_reflected_surface(cpp):
    with patch.object(rec,"native",None):
        ref = rec.mask_to_surface(phantom())
    with patch.object(rec,"native",cpp):
        out = rec.mask_to_surface(phantom())
    np.testing.assert_array_equal(ref.points,out.points)
    np.testing.assert_array_equal(ref.faces,out.faces)
    assert out.quality()==ref.quality()
    rec._closed_vertex_links(out)


@pytest.mark.parametrize("n",[[1.,0,0],[1,2,3]])
def test_cut_area_and_shared_rim(cpp,n):
    mesh = rec.mask_to_surface(phantom())
    normal = np.asarray(n,float)
    center = mesh.points[32] if n[1]==0 else mesh.points.mean(0)+[.012,.031,.067]
    area = 0.
    for direction in (normal,-normal):
        part = rec.Surface(*cpp.cut(mesh.points,mesh.faces,center,direction))
        loop, = part.boundary_loops()
        assert len(np.unique(part.points[loop],axis=0))==len(loop)
        np.testing.assert_allclose((part.points[loop]-center)@direction,0,atol=1e-11)
        assert ((part.points-center)@direction>=-1e-11).all()
        area += part.quality()["area_mm2"]
    assert area==pytest.approx(mesh.quality()["area_mm2"],rel=1e-12)


def test_fixed_rim_parity(cpp):
    mesh = rec.mask_to_surface(phantom())
    part = rec.Surface(*cpp.cut(mesh.points,mesh.faces,[3.55,0,0],[1,0,0]))
    rim, = part.boundary_loops()
    with patch.object(rec,"native",None):
        ref = rec.smooth_surface(part,2)
    with patch.object(rec,"native",cpp):
        result = rec.smooth_surface(part,2)
    np.testing.assert_array_equal(result.points[rim],part.points[rim])
    np.testing.assert_array_equal(result.faces,part.faces)
    np.testing.assert_allclose(result.points,ref.points,rtol=1e-14,atol=1e-14)
    assert not np.array_equal(result.points,part.points)


def test_concave_cap_with_collinear_vertex(cpp):
    xy = np.array([[0,0],[1,0],[3,0],[3,1],[1,1],[1,2],[0,2]],float)
    f = cpp.cap(xy)
    assert len(f)==len(xy)-2 and set(f.ravel())==set(range(len(xy)))
    a,b,c = xy[f].transpose(1,0,2)
    tri = np.linalg.det(np.stack([b-a,c-a],axis=1))/2
    assert (tri>0).all() and tri.sum()==pytest.approx(4.)
    with pytest.raises(ValueError):
        cpp.cap(xy[::-1])


def test_native_guards(cpp):
    mesh = rec.mask_to_surface(phantom())
    for normal in ([0,0,0],[0,np.nan,1]):
        with pytest.raises(ValueError):
            cpp.cut(mesh.points,mesh.faces,[0]*3,normal)
    with pytest.raises(ValueError):
        cpp.smooth(mesh.points,[[-1,0,1]],1)
    with pytest.raises(ValueError):
        cpp.binary_surface(np.ones((3,3,3)),[(27,0,0)]*256)
    for cycles in (0,11,True,1.5):
        with pytest.raises(ValueError):
            rec.smooth_surface(mesh,cycles)


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    root = tmp_path_factory.mktemp("ports")/"demo"
    run_path(str(ROOT/"scripts"/"branch_demo.py"))["generate"](root)
    return root/"branches.npz"


def make_tree(demo):
    e = PathEditor(read_volume(demo,"label"),1)
    e.propose_seeds()
    e.apply_seeds(1)
    e.extract()
    return e


def test_branch_without_vtk(cpp,demo):
    with patch.object(rec,"native",cpp),patch.object(ports,"native",cpp),patch.object(
            rec,"to_vtk",side_effect=AssertionError("unexpected VTK dispatch")):
        editor = make_tree(demo)
        before = editor.mesh().points.copy()
        tree = ports.BranchPorts(editor,6.,smoothing_cycles=1)
        np.testing.assert_array_equal(editor.mesh().points,before)
        assert abs(tree.volume_change)<.05
        for chosen in ([],[1],[2,3],[1,2,3]):
            mesh,tags = tree.surface(chosen)
            assert len(mesh.boundary_loops())==3-len(chosen)
            assert set(tags)=={0,*chosen}
            for p in tree.ports:
                if p["id"] in chosen:
                    a,b,c = mesh.points[mesh.faces[tags==p["id"]]].transpose(1,0,2)
                    signed = np.cross(b-a,c-a)@p["outward_lps"]
                    assert np.all(signed>0) and signed.sum()/2==pytest.approx(p["area_mm2"])
        rec._closed_vertex_links(mesh)
        assert mesh.quality()["signed_volume_mm3"]>0


def test_reference_cut_comparison(cpp,demo):
    pytest.importorskip("vtkmodules.vtkFiltersCore")
    editor = make_tree(demo)
    def build(impl):
        with patch.object(rec,"native",impl),patch.object(ports,"native",impl):
            return ports.BranchPorts(editor,6.)
    ref,out = build(None),build(cpp)
    for p,q in zip(ref.ports,out.ports):
        assert p["area_mm2"]==pytest.approx(q["area_mm2"],rel=1e-6)
        assert p["perimeter_mm"]==pytest.approx(q["perimeter_mm"],rel=1e-6)
    for metric in ("area_mm2","signed_volume_mm3"):
        def measure(tree):
            return tree.surface([1,2,3])[0].quality()[metric]
        assert measure(out)==pytest.approx(measure(ref),rel=1e-6)


def test_tag_contract(demo):
    reader = pytest.importorskip("vtkmodules.vtkIOXML").vtkXMLPolyDataReader()
    tree = ports.BranchPorts(make_tree(demo),6.,smoothing_cycles=1)
    with zipfile.ZipFile(io.BytesIO(package(tree,[1,3],1))) as z:
        assert json.loads(z.read("manifest.json"))["smoothing"]["cycles"]==1
    mesh,tags = tree.surface([1,3])
    raw,_ = _vtp(mesh,2**63+17,face_ids=tags)
    reader.ReadFromInputStringOn()
    reader.SetInputString(raw)
    reader.Update()
    poly = reader.GetOutput()
    copy,labels,regions = tagged_surface(poly)
    np.testing.assert_array_equal(copy.points,mesh.points)
    np.testing.assert_array_equal(copy.faces,mesh.faces)
    np.testing.assert_array_equal(labels,np.full(len(tags),2**63+17,np.uint64))
    np.testing.assert_array_equal(regions,tags)
    poly.GetFieldData().RemoveArray("EONMedImage_LPS_mm")
    with pytest.raises(ValueError):
        tagged_surface(poly)
    for bad in (-1,2**31):
        with pytest.raises(ValueError):
            _vtp(mesh,1,face_ids=np.full(len(tags),bad,np.int64))


def test_prior_label_archive_still_replays():
    pytest.importorskip("vtkmodules.vtkIOXML")
    from eonmedimage.io.surface_exchange import _build, verify
    volume = phantom()
    archive,expected = _build(volume,[1],["obj","vtp"],None,legacy=True)
    assert verify(volume,[1],["obj","vtp"],io.BytesIO(archive))==expected
    buffer = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(archive)) as old, zipfile.ZipFile(buffer,"w",zipfile.ZIP_DEFLATED) as new:
        for name in old.namelist():
            raw = old.read(name)
            new.writestr(name,raw if not name.endswith("vtp") else raw[:-1]+b"!")
    with pytest.raises(ValueError):
        verify(volume,[1],["obj","vtp"],buffer)


def test_workbench_smoothing_invalidates_cache(demo):
    pytest.importorskip("plotly")
    if rec.native is None:
        pytest.importorskip("vtkmodules.vtkFiltersCore")
    app = pytest.importorskip("streamlit.testing.v1")
    at = app.AppTest.from_file(str(ROOT/"eonmedimage"/"workbench_app.py"),default_timeout=30).run()
    at.selectbox[0].select("Centerline branch editor").run()
    at.text_input(key="branch_path").set_value(str(demo))
    at.checkbox(key="branch_review").check().run()
    at.button(key="branch_load").click().run()
    at.button(key="branch_propose").click().run()
    next(s for s in at.selectbox if s.label=="Source terminal").select(2).run()
    at.button(key="branch_accept").click().run()
    at.button(key="branch_extract").click().run()
    at.checkbox(key="branch_enable_ports").check().run()
    at.number_input(key="branch_smoothing").set_value(1).run()
    next(b for b in at.button if b.label=="Build branch surface").click().run()
    assert not at.exception and not at.error
    assert at.session_state["branch_ports"][0].smoothing_cycles==1
    review = next(c for c in at.checkbox if c.label.endswith("for EONMesh."))
    review.check().run()
    def mesh_downloads():
        return [b.label for b in at.get("download_button") if b.label.startswith(
            ("Download EONMesh", "Download branch replay"))]
    assert not at.exception and not at.error
    assert len(mesh_downloads()) == 2
    next(s for s in at.selectbox if s.label=="Inlet port").select(2).run()
    assert not mesh_downloads()
    next(c for c in at.checkbox if c.label.endswith("for EONMesh.")).check().run()
    assert len(mesh_downloads()) == 2
    at.number_input(key="branch_max_volume").set_value(.5).run()
    assert not mesh_downloads()
    at.number_input(key="branch_smoothing").set_value(0).run()
    assert "branch_ports" not in at.session_state
    next(b for b in at.button if b.label=="Build branch surface").click().run()
    at.checkbox(key="branch_axes").check().run()
    assert "branch_ports" in at.session_state
    next(s for s in at.selectbox if s.label.startswith("Outward normal")).select("-Z").run()
    assert "branch_ports" not in at.session_state and not mesh_downloads()


def test_workbench_closed_vtp_review(demo):
    pytest.importorskip("plotly")
    pytest.importorskip("vtkmodules.vtkIOXML")
    app = pytest.importorskip("streamlit.testing.v1")
    editor = PathEditor(read_volume(demo,"label"),1)
    editor.set_source([0,0,5])
    editor.set_target("Left",[-22,0,53])
    editor.set_target("Right",[22,0,53])
    editor.extract()
    at = app.AppTest.from_string(
        "import streamlit as st\nfrom eonmedimage.branch_panel import render\n"
        "render(st,st.session_state['editor'])",default_timeout=30)
    at.session_state["editor"] = editor
    at.run()
    at.button[0].click().run()
    assert at.radio(key="branch_mesh_type").value=="Open wall"
    assert not at.session_state["branch_ports"][0].exact_cuts
    at.checkbox(key="branch_exact_cuts").check().run()
    assert "branch_ports" not in at.session_state and not at.radio
    at.button[0].click().run()
    assert not at.exception and not at.error
    assert at.session_state["branch_ports"][0].exact_cuts
    at.radio(key="branch_mesh_type").set_value("Closed VTP").run()
    mapping = at.dataframe[-1].value.set_index("ModelFaceID")["Boundary tag"].to_dict()
    assert mapping=={1:1,2:100,3:101}
    assert at.number_input(key="branch_cap_spacing").value==.7
    assert at.checkbox(key="branch_cap_repair").value
    assert not at.get("download_button")

    def approve():
        next(c for c in at.checkbox if c.label.endswith("for EONMesh.")).check().run()
        assert not at.exception and not at.error
        assert [b.label for b in at.get("download_button")]==["Download EONMesh closed VTP ZIP"]
        assert set(at.dataframe[-1].value["Boundary tag"])=={1,100,101}

    at.multiselect[0].set_value([]).run()
    approve()
    at.checkbox(key="branch_cap_repair").uncheck().run()
    assert not at.get("download_button")
    approve()
    at.number_input(key="branch_cap_spacing").set_value(.8).run()
    assert not at.get("download_button")
    assert not next(c for c in at.checkbox if c.label.endswith("for EONMesh.")).value
    at.radio(key="branch_mesh_type").set_value("Open wall").run()
    assert not at.get("download_button") and not at.exception
