import hashlib
import io
import json
from pathlib import Path
from runpy import run_path
import zipfile

import numpy as np
import pytest

from eonmedimage.io.branch_exchange import package
from eonmedimage.io.volume import read_volume
from eonmedimage.vascular.branch_ports import BranchPorts, terminals
from eonmedimage.vascular.path_editor import PathEditor
from test_path_editor import seeded


def test_interior_target_is_not_a_port():
    editor = seeded()
    editor.set_target("Middle",[7,-6,12])
    report = editor.extract()
    ports = terminals(report,1.)
    assert [p["name"] for p in ports]==["Source","A","B"]
    assert [p["role"] for p in ports]==["inlet","outlet","outlet"]
    for p in ports:
        assert np.linalg.norm(p["outward_lps"])==pytest.approx(1.)
    for d in [0,-1,True,np.nan,100]:
        with pytest.raises(ValueError):
            terminals(report,d)


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    pytest.importorskip("vtkmodules.vtkFiltersCore")
    root = tmp_path_factory.mktemp("branch")/"demo"
    run_path(str(Path(__file__).resolve().parents[1]/"scripts"/"branch_demo.py"))["generate"](root)
    editor = PathEditor(read_volume(root/"branches.npz","label"),1)
    editor.set_source([0,0,5])
    editor.set_target("Left",[-22,0,53])
    editor.set_target("Right",[22,0,53])
    editor.extract()
    return BranchPorts(editor,6.)


@pytest.mark.parametrize("selected",[[],[1],[2,3],[1,2,3]])
def test_port_topology_and_winding(tree,selected):
    mesh,tags = tree.surface(selected)
    assert len(mesh.boundary_loops())==3-len(selected)
    assert set(tags)=={0,*selected}
    q=mesh.quality()
    assert q["components"]==1 and q["nonmanifold_edges"]==0
    assert (q["signed_volume_mm3"] is None)==(len(selected)<3)
    for port in tree.ports:
        assert 40 < port["area_mm2"] < 60
        n=np.array(port["outward_lps"])
        loop=mesh.points[port["loop"]]
        np.testing.assert_allclose((loop-port["origin_lps_mm"])@n,0,atol=1e-5)
        if port["id"] in selected:
            a,b,c = mesh.points[mesh.faces[tags==port["id"]]].transpose(1,0,2)
            projected=np.cross(b-a,c-a)@n
            assert (projected>0).all()
            assert projected.sum()/2==pytest.approx(port["area_mm2"])


def test_partial_export_role_and_vtp_tags(tree):
    from vtkmodules.vtkIOXML import vtkXMLPolyDataReader
    from vtkmodules.util.numpy_support import vtk_to_numpy
    mesh,tags = tree.surface([1,3])
    with zipfile.ZipFile(io.BytesIO(package(tree,[1,3],2))) as z:
        manifest=json.loads(z.read("manifest.json"))
        assert [p["role"] for p in manifest["ports"]]==["outlet","inlet","outlet"]
        assert [p["capped"] for p in manifest["ports"]]==[True,False,True]
        for name,digest in manifest["sha256"].items():
            assert hashlib.sha256(z.read(name)).hexdigest()==digest
        reader=vtkXMLPolyDataReader()
        reader.ReadFromInputStringOn()
        reader.SetInputString(z.read("branches.vtp"))
        reader.Update()
        out=reader.GetOutput()
        np.testing.assert_array_equal(vtk_to_numpy(out.GetCellData().GetArray("ModelFaceID")),tags)
        np.testing.assert_array_equal(vtk_to_numpy(out.GetPoints().GetData()),mesh.points)
    assert tree.ports[0]["role"]=="inlet"
    for bad in [[1,1],[4],[True]]:
        with pytest.raises(ValueError):
            tree.surface(bad)
    with pytest.raises(ValueError):
        package(tree,[],0)
