import hashlib
import io
import json
import zipfile

import numpy as np
import pytest

from eonmedimage import ImageVolume, Spatial
from eonmedimage.io.surface_exchange import build, publish, verify, section_source
from eonmedimage.io.volume import write_volume
from eonmedimage.surface_preview import reconstruct
from test_section_profile import phantom

BIG = 2**63+17


def labels(origin=1.12345678, spacing=.7):
    grid = Spatial([origin,2,3], [spacing,1,2], np.diag([-1,1,1]))
    data = np.zeros((6,7,8),np.uint64)
    data[1:4,1:4,2:6] = BIG
    data[5,3,2] = 4
    return ImageVolume(data,grid,"label")


def test_full_archive():
    volume = labels()
    data,report = build(volume,[BIG,4],["obj","stl"])
    assert verify(volume,[BIG,4],["obj","stl"],io.BytesIO(data)) == report
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        assert json.loads(z.read("manifest.json")) == report
        assert len(z.namelist()) == 5
        assert [r["touches_border"] for r in report["layers"]] == [False,True]
        assert [r["label"] for r in report["layers"]] == [str(BIG),"4"]
        for layer in report["layers"]:
            assert layer["quality"]["boundary_edges"] == 0
            assert layer["quality"]["signed_volume_mm3"] > 0
            for name,info in layer["files"].items():
                assert hashlib.sha256(z.read(name)).hexdigest() == info["sha256"]
                assert info["max_vertex_error_mm"] <= 1e-4
                if name.endswith(".stl"):
                    assert len(z.read(name)) == 84+50*layer["triangles"]


@pytest.mark.parametrize("mode",["missing","extra","swapped","manifest","source","invalid_zip"])
def test_reject_changed_bundle(mode):
    data,_ = build(labels(),[BIG,4],["obj"])
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        members = {k:z.read(k) for k in z.namelist()}
    if mode == "missing":
        del members["label_4.obj"]
    if mode == "extra":
        members["unexpected"] = b""
    if mode == "swapped":
        members["label_4.obj"] = members[f"label_{BIG}.obj"]
    if mode == "manifest":
        members["manifest.json"] = members["manifest.json"].replace(b"LPS",b"RAS")
    modified = io.BytesIO()
    with zipfile.ZipFile(modified,"w",zipfile.ZIP_DEFLATED) as z:
        for k,v in members.items():
            z.writestr(k,v)
    with pytest.raises(ValueError):
        verify(labels(2.) if mode=="source" else labels(), [BIG,4], ["obj"],
               io.BytesIO(b"bad") if mode=="invalid_zip" else modified)


@pytest.mark.parametrize("formats",[[],["obj","obj"],["ply"]])
def test_formats(formats):
    with pytest.raises(ValueError):
        build(labels(),[BIG],formats)


def test_no_overwrite_or_partial_archive(tmp_path):
    path = tmp_path/"model.zip"
    with pytest.raises(ValueError,match="coordinate error"):
        publish(labels(1e8),[BIG],["obj","stl"],path)
    assert not path.exists()
    publish(labels(),[BIG],["obj"],path)
    previous = path.read_bytes()
    with pytest.raises(FileExistsError):
        publish(labels(),[4],["stl"],path)
    assert path.read_bytes() == previous


def test_precision_collapse():
    with pytest.raises(ValueError,match="merges"):
        build(labels(1000.,1e-6),[BIG],["stl"])


def test_section_mapping():
    masks,_ = phantom()
    masks["flap"] = masks.pop("thrombus")
    volume,names = section_source(masks)
    assert names == {1:"true_lumen",2:"false_lumen",4:"flap"}
    assert np.array_equal(volume.data==4,masks["flap"].data)
    data,report = build(volume,[4],["stl"],anatomy=names)
    assert report["layers"][0]["anatomy"] == "flap"
    verify(volume,[4],["stl"],io.BytesIO(data),anatomy=names)


def test_cli(tmp_path):
    from eonmedimage.cli import main
    source, out = tmp_path/"in.npz",tmp_path/"out.zip"
    write_volume(labels(),source)
    args = [str(source),str(out),"--labels",str(BIG),"4","--formats","stl","obj"]
    assert main(["surface-export",*args]) == 0
    assert main(["surface-verify",*args]) == 0
    assert main(["surface-export",*args]) == 2
    assert main(["surface-verify",*args[:-1]]) == 2


def test_vtk_readers(tmp_path):
    vtk = pytest.importorskip("vtk")
    from vtk.util.numpy_support import vtk_to_numpy
    from eonmedimage.reconstruction import from_vtk
    v = labels()
    raw,_ = build(v,[BIG],["obj","stl","vtp"])
    verify(v,[BIG],["obj","stl","vtp"],io.BytesIO(raw))
    mesh = reconstruct(v,[BIG])[BIG][0]
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for fmt,reader in (("obj",vtk.vtkOBJReader()),("stl",vtk.vtkSTLReader()),
                           ("vtp",vtk.vtkXMLPolyDataReader())):
            path = tmp_path/f"label_{BIG}.{fmt}"
            path.write_bytes(z.read(path.name))
            reader.SetFileName(str(path))
            reader.Update()
            poly = reader.GetOutput()
            restored = from_vtk(poly)
            assert len(restored.points) == len(mesh.points)
            np.testing.assert_allclose(restored.points[restored.faces],mesh.points[mesh.faces],
                                       rtol=0,atol=1e-4)
            if fmt=="vtp":
                ids = vtk_to_numpy(poly.GetCellData().GetArray("LabelID"))
                assert ids.dtype==np.uint64 and all(int(i)==BIG for i in ids)
