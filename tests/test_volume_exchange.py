"""Verified research volume exchange: native xyz and physical LPS."""
import json

import numpy as np
import pytest

from eonmedimage.core.image import ImageVolume,Spatial
from eonmedimage.io.volume import write_volume
from eonmedimage.io.volume_exchange import export,verify,check_roundtrip,export_spec


def phantom(kind="label"):
    s=Spatial([3.25,-7.5,12.],[.5,1.,2.],
              [[0,1,0],[1,0,0],[0,0,1]])  # reflection and unequal axes
    a=np.arange(60,dtype=np.uint64).reshape(3,4,5)
    if kind=="label":
        a+=np.uint64(2**63+7)
    elif kind=="mask":
        a=a%2==0
    else:
        a=a.astype(np.int16)-25
    return ImageVolume(a,s,kind)


def test_npz_exact_and_non_overwrite(tmp_path):
    v=phantom()
    dest=tmp_path/"bundle"
    report=export(v,["npz"],dest,max_geometry_error_mm=.001,reviewed=True)
    assert report["artifacts"]["npz"]["roundtrip"]["exact_voxel_values"]
    assert verify(v,dest)==report
    before=(dest/"manifest.json").read_bytes()
    with pytest.raises(ValueError):
        export(v,["npz"],dest,max_geometry_error_mm=.001,reviewed=True)
    assert (dest/"manifest.json").read_bytes()==before


@pytest.mark.parametrize("kind",["label","mask","intensity"])
def test_vti_native_xyz_reflection_and_exact_scalar(tmp_path,kind):
    pytest.importorskip("vtk")
    v=phantom(kind)
    root=tmp_path/"bundle"
    receipt=export(v,["vti"],root,max_geometry_error_mm=.00001,reviewed=True)
    audit=receipt["artifacts"]["vti"]["roundtrip"]
    assert audit["max_physical_probe_error_mm"]<=1e-8
    assert audit["bool_stored_as_uint8"]==(kind=="mask")
    assert verify(v,root)==receipt
    from eonmedimage.io.volume_exchange import _read_vti
    got=_read_vti(root/"volume.vti",kind)
    np.testing.assert_array_equal(got.data,v.data)
    assert got.spatial.same(v.spatial)
    if kind=="label":
        assert got.data.dtype==np.uint64
        assert int(got.data[0,0,0])==2**63+7


@pytest.mark.parametrize("fmt",["nifti","nrrd","mha"])
@pytest.mark.parametrize("kind",["intensity","mask","label"])
def test_medical_format_native_roundtrip(tmp_path,fmt,kind):
    pytest.importorskip("SimpleITK")
    v=phantom(kind)
    if kind=="label":
        # Cross-backend portable integer label fixture; uint64 is
        # separately covered by NPZ and VTI.
        v=v.with_data(np.arange(60,dtype=np.uint16).reshape(v.shape))
    root=tmp_path/"bundle"
    report=export(v,[fmt],root,max_geometry_error_mm=.001,reviewed=True)
    assert verify(v,root)==report
    assert report["artifacts"][fmt]["roundtrip"]["exact_voxel_values"]


def test_roundtrip_rejects_geometry_and_voxel_changes():
    v=phantom()
    shifted=ImageVolume(v.data,Spatial(v.spatial.origin+[.2,0,0],
                       v.spatial.spacing,v.spatial.direction),v.kind)
    with pytest.raises(ValueError,match="geometry"):
        check_roundtrip(v,shifted,max_geometry_error_mm=.001)
    a=v.data.copy(); a[0,0,0]+=np.uint64(1)
    with pytest.raises(ValueError,match="voxel"):
        check_roundtrip(v,v.with_data(a),max_geometry_error_mm=.001)
    with pytest.raises(ValueError,match="dtype"):
        check_roundtrip(v,v.with_data(v.data.astype(np.float64).astype(np.uint64)),
                        max_geometry_error_mm=.001)


def test_manifest_and_inventory_tamper(tmp_path):
    v=phantom()
    dest=tmp_path/"bundle"
    export(v,["npz"],dest,max_geometry_error_mm=.001,reviewed=True)
    extra=dest/"extra.txt"; extra.write_text("extra")
    with pytest.raises(ValueError,match="inventory"): verify(v,dest)
    extra.unlink()
    manifest=dest/"manifest.json"
    before=manifest.read_text()
    data=json.loads(before);data["clinical_validation"]=True
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError,match="manifest differs"): verify(v,dest)
    manifest.write_text(before)
    with (dest/"volume.npz").open("ab") as f: f.write(b"changed")
    with pytest.raises(ValueError,match="hash"): verify(v,dest)


@pytest.mark.parametrize("formats,tol,reviewed",[
    (["dicom-seg"],.001,True),(["npz","npz"],.001,True),
    (["npz"],0,True),(["npz"],.2,True),(["npz"],.001,False)])
def test_invalid_spec_no_output(tmp_path,formats,tol,reviewed):
    p=tmp_path/"bundle"
    with pytest.raises(ValueError):
        export(phantom(),formats,p,max_geometry_error_mm=tol,reviewed=reviewed)
    assert not p.exists()


def test_cli_workbench_and_verification(tmp_path,capsys):
    from eonmedimage.cli import main
    from eonmedimage.workbench import command
    src=tmp_path/"source.npz";spec=tmp_path/"spec.json";dest=tmp_path/"bundle"
    write_volume(phantom(),src)
    body={"source":src.name,"kind":"label","formats":["npz"],
          "max_geometry_error_mm":.001,"reviewed":True}
    spec.write_text(json.dumps(body),encoding="utf-8")
    args=command("Verified volume exchange",[str(spec),str(dest)])
    assert args[1:4]==["-m","eonmedimage","volume-exchange"]
    assert main(args[3:])==0
    capsys.readouterr()
    args=command("Verify volume exchange bundle",[str(src),str(dest)])
    assert args[1:4]==["-m","eonmedimage","volume-exchange-verify"]
    assert main(args[3:])==0
    assert json.loads(capsys.readouterr().out)["status"]=="RESEARCH_ROUNDTRIP_VERIFIED"
    assert main(["volume-exchange",str(spec),str(dest)])==2
