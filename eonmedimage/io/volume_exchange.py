"""Research volume exchange with exact voxels and explicit LPS round-trip gates.

DICOM SEG is deliberately separate: ordinary scalar volume files do not
encode source SOP instance references or segment terminology.
"""
import hashlib
import itertools
import json
import math
from pathlib import Path
import shutil
import tempfile

import numpy as np

from ..core.image import ImageVolume, Spatial
from ..label_editor import fingerprint
from .volume import read_volume, write_volume

SCHEMA = "eonmedimage.volume-exchange.v1"
MAX_VOXELS = 8_000_000
FORMATS = {"npz":"volume.npz", "nifti":"volume.nii.gz", "nrrd":"volume.nrrd",
           "mha":"volume.mha", "vti":"volume.vti"}
KINDS = ("intensity","label","mask")


def _digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def _pairs(items):
    result=dict(items)
    if len(result)!=len(items):
        raise ValueError("duplicate exchange JSON key")
    return result


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"),object_pairs_hook=_pairs)


def _check_volume(volume):
    if (not isinstance(volume,ImageVolume) or volume.data.size>MAX_VOXELS
            or volume.kind not in KINDS):
        raise ValueError("bounded scalar intensity, label or mask volume required")
    return volume


def _tolerance(value):
    if (type(value) not in (int,float) or not math.isfinite(value)
            or not 0<value<=.1):
        raise ValueError("explicit physical geometry tolerance in (0,0.1] mm required")
    return float(value)


def _formats(values):
    if (not isinstance(values,list) or not 1<=len(values)<=len(FORMATS)
            or any(type(k) is not str or k not in FORMATS for k in values)
            or len(set(values))!=len(values)):
        raise ValueError("explicit unique supported exchange formats required")
    return values


def _vtk():
    try:
        import vtk
        from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy
    except ImportError as exc:
        raise RuntimeError("install eonmedimage[geometry] for VTI exchange") from exc
    return vtk,numpy_to_vtk,vtk_to_numpy


def _write_vti(volume,path):
    vtk,numpy_to_vtk,_=_vtk()
    a=volume.data
    if a.dtype.kind=="b":
        a=a.astype(np.uint8)
    elif a.dtype.kind=="f" and a.dtype.itemsize not in (4,8):
        raise ValueError("VTI requires supported float32 or float64 intensity dtype")
    # VTK point IDs are x-fastest; ndarray is indexed x,y,z. Normalize
    # only byte order, not scalar precision or integer label values.
    a=a.astype(a.dtype.newbyteorder("="),copy=False)
    values=np.ascontiguousarray(a.ravel(order="F"))
    image=vtk.vtkImageData()
    image.SetDimensions(*volume.shape)
    image.SetOrigin(*volume.spatial.origin)
    image.SetSpacing(*volume.spatial.spacing)
    image.SetDirectionMatrix(*volume.spatial.direction.ravel())
    scalars=numpy_to_vtk(values,deep=True)
    scalars.SetName("voxels")
    image.GetPointData().SetScalars(scalars)
    for name,value in (("coordinate_system","LPS"),("units","mm"),("kind",volume.kind)):
        arr=vtk.vtkStringArray()
        arr.SetName(name)
        arr.InsertNextValue(value)
        image.GetFieldData().AddArray(arr)
    writer=vtk.vtkXMLImageDataWriter()
    writer.SetFileName(str(path))
    writer.SetInputData(image)
    if writer.Write()!=1 or writer.GetErrorCode()!=0:
        raise RuntimeError("VTK image write failed")


def _read_vti(path,kind):
    vtk,_,vtk_to_numpy=_vtk()
    reader=vtk.vtkXMLImageDataReader()
    reader.SetFileName(str(path))
    reader.Update()
    image=reader.GetOutput()
    shape=tuple(image.GetDimensions())
    if (reader.GetErrorCode()!=0 or min(shape)<1 or math.prod(shape)>MAX_VOXELS
            or tuple(image.GetExtent())!=tuple(x for n in shape for x in (0,n-1))):
        raise ValueError("invalid or oversized VTI image")
    fields=image.GetFieldData()
    for name,value in (("coordinate_system","LPS"),("units","mm"),("kind",kind)):
        arr=fields.GetAbstractArray(name)
        if (arr is None or not arr.IsA("vtkStringArray") or arr.GetNumberOfValues()!=1
                or arr.GetValue(0)!=value):
            raise ValueError("missing or inconsistent VTI physical metadata")
    scalars=image.GetPointData().GetScalars()
    if (scalars is None or scalars.GetName()!="voxels"
            or scalars.GetNumberOfComponents()!=1 or scalars.GetNumberOfTuples()!=math.prod(shape)):
        raise ValueError("scalar point-centered VTI voxels required")
    d=image.GetDirectionMatrix()
    direction=np.array([[d.GetElement(i,j) for j in range(3)] for i in range(3)])
    spatial=Spatial(image.GetOrigin(),image.GetSpacing(),direction)
    values=vtk_to_numpy(scalars).reshape(shape,order="F")
    return ImageVolume(values,spatial,kind)


def _write(volume,path,fmt):
    if fmt=="vti":
        _write_vti(volume,path)
    else:
        write_volume(volume,path)


def _read(path,fmt,kind):
    return _check_volume(_read_vti(path,kind) if fmt=="vti" else read_volume(path,kind))


def check_roundtrip(source,restored,*,max_geometry_error_mm,allow_bool_uint8=False):
    """Strict exact scalar equality and physical corner/basis consistency."""
    _check_volume(source); _check_volume(restored)
    return compare_volumes(source, restored, max_geometry_error_mm=max_geometry_error_mm,
                           allow_bool_uint8=allow_bool_uint8)


def compare_volumes(source, restored, *, max_geometry_error_mm, allow_bool_uint8=False):
    """Compare two already loaded volumes. Callers enforce their own voxel budgets."""
    tol=_tolerance(max_geometry_error_mm)
    if source.shape!=restored.shape or source.kind!=restored.kind:
        raise ValueError("round-trip shape or semantic kind changed")
    a,b=source.data,restored.data
    same_dtype=(a.dtype.kind,a.dtype.itemsize)==(b.dtype.kind,b.dtype.itemsize)
    bool_conversion=(allow_bool_uint8 and a.dtype.kind=="b" and b.dtype==np.dtype("uint8"))
    if not (same_dtype or bool_conversion) or not np.array_equal(a,b):
        raise ValueError("round-trip scalar dtype or voxel values changed")
    # Corners bound the affine error throughout the voxel-center box.
    # Unit basis probes additionally constrain singleton axes' metadata.
    points=np.array(list(itertools.product(*[(0,n-1) for n in source.shape]))
                    +[[0,0,0],[1,0,0],[0,1,0],[0,0,1]],float)
    diff=source.spatial.world(points)-restored.spatial.world(points)
    distances=np.linalg.norm(diff,axis=1)
    worst=float(distances.max())
    if not math.isfinite(worst) or worst>tol:
        raise ValueError("round-trip physical geometry exceeds explicit tolerance")
    if np.sign(np.linalg.det(source.spatial.direction))!=np.sign(np.linalg.det(restored.spatial.direction)):
        raise ValueError("round-trip image handedness changed")
    return {"shape_xyz":list(source.shape),"source_dtype":a.dtype.str,
            "restored_dtype":b.dtype.str,"exact_voxel_values":True,
            "bool_stored_as_uint8":bool(bool_conversion),
            "max_physical_probe_error_mm":worst,
            "geometry_tolerance_mm":tol,
            "restored_spatial":restored.spatial.to_dict()}


def _new_folder(path):
    out=Path(path).absolute()
    if out.exists() or out.is_symlink() or not out.parent.is_dir():
        raise ValueError("new exchange directory under existing parent required")
    return out


def export(volume,formats,destination,*,max_geometry_error_mm,reviewed):
    """Stage all round trips before exclusive publication; manifest is last."""
    _check_volume(volume)
    formats=_formats(formats)
    tol=_tolerance(max_geometry_error_mm)
    if reviewed is not True:
        raise ValueError("explicit local export review required")
    out=_new_folder(destination)
    report={"schema":SCHEMA,"coordinate_system":"LPS","units":"mm",
            "axis_order":"xyz","kind":volume.kind,"source_sha256":fingerprint(volume),
            "source_spatial":volume.spatial.to_dict(),"source_shape_xyz":list(volume.shape),
            "max_geometry_error_mm":tol,"clinical_validation":False,
            "status":"RESEARCH_ROUNDTRIP_VERIFIED","artifacts":{}}
    with tempfile.TemporaryDirectory(prefix=".medimg-exchange-",dir=out.parent) as tmp:
        stage=Path(tmp)
        for fmt in formats:
            p=stage/FORMATS[fmt]
            _write(volume,p,fmt)
            restored=_read(p,fmt,volume.kind)
            receipt=check_roundtrip(volume,restored,max_geometry_error_mm=tol,
                                    allow_bool_uint8=fmt!="npz")
            report["artifacts"][fmt]={"file":p.name,"sha256":_digest(p),
                                      "roundtrip":receipt}
        manifest=json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n"
        # The output path is never replaced. A successful manifest marks a
        # complete bundle. On a publication failure remove only our files.
        out.mkdir()
        created=[]
        try:
            for fmt in formats:
                dest=out/FORMATS[fmt]
                with dest.open("xb") as f:
                    created.append(dest)
                    with (stage/dest.name).open("rb") as src:
                        shutil.copyfileobj(src,f)
                if _digest(dest)!=report["artifacts"][fmt]["sha256"]:
                    raise IOError("published exchange artifact differs")
            dest=out/"manifest.json"
            with dest.open("x",encoding="utf-8") as f:
                created.append(dest)
                f.write(manifest)
        except BaseException:
            for p in reversed(created):
                p.unlink(missing_ok=True)
            try: out.rmdir()
            except OSError: pass
            raise
    return report


def verify(volume,directory):
    """Independently reopen every declared file against the original volume."""
    _check_volume(volume)
    root=Path(directory)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("local exchange directory required")
    entries=list(root.iterdir())
    if any(p.is_symlink() or not p.is_file() for p in entries):
        raise ValueError("unexpected exchange bundle member")
    if not (root/"manifest.json").is_file() or (root/"manifest.json").stat().st_size>1_000_000:
        raise ValueError("bounded exchange manifest required")
    report=_json(root/"manifest.json")
    if (not isinstance(report,dict) or report.get("schema")!=SCHEMA
            or report.get("kind")!=volume.kind or report.get("source_sha256")!=fingerprint(volume)
            or not isinstance(report.get("artifacts"),dict)):
        raise ValueError("exchange source or manifest identity mismatch")
    formats=_formats(list(report["artifacts"]))
    tol=_tolerance(report["max_geometry_error_mm"])
    if {p.name for p in entries}!={"manifest.json",*(FORMATS[k] for k in formats)}:
        raise ValueError("exchange file inventory differs")
    expected={"schema":SCHEMA,"coordinate_system":"LPS","units":"mm",
              "axis_order":"xyz","kind":volume.kind,"source_sha256":fingerprint(volume),
              "source_spatial":volume.spatial.to_dict(),"source_shape_xyz":list(volume.shape),
              "max_geometry_error_mm":tol,"clinical_validation":False,
              "status":"RESEARCH_ROUNDTRIP_VERIFIED","artifacts":{}}
    for fmt in formats:
        p=root/FORMATS[fmt]
        entry=report["artifacts"][fmt]
        if not isinstance(entry,dict) or entry.get("file")!=p.name or _digest(p)!=entry.get("sha256"):
            raise ValueError("exchange artifact hash differs")
        restored=_read(p,fmt,volume.kind)
        receipt=check_roundtrip(volume,restored,max_geometry_error_mm=tol,
                                allow_bool_uint8=fmt!="npz")
        expected["artifacts"][fmt]={"file":p.name,"sha256":_digest(p),"roundtrip":receipt}
    # Physical floating results can differ at tiny roundoff on another backend.
    # Verify categorical metadata and numeric receipt within tight tolerances,
    # never substitute the saved error for the actual independently measured gate.
    for fmt in formats:
        saved=report["artifacts"][fmt]["roundtrip"]
        actual=expected["artifacts"][fmt]["roundtrip"]
        if not isinstance(saved,dict) or set(saved)!=set(actual):
            raise ValueError("round-trip receipt fields differ")
        error=saved["max_physical_probe_error_mm"]
        if type(error) not in (int,float) or not math.isfinite(error) or not 0<=error<=tol:
            raise ValueError("invalid saved physical error")
        if not math.isclose(error,actual["max_physical_probe_error_mm"],rel_tol=1e-8,abs_tol=1e-9):
            raise ValueError("replayed physical error differs")
        actual["max_physical_probe_error_mm"]=error
    if report!=expected:
        raise ValueError("exchange manifest differs from independent replay")
    return report


def export_spec(spec_path,destination):
    spec_path=Path(spec_path).resolve()
    spec=_json(spec_path)
    if (not isinstance(spec,dict) or set(spec)!={"source","kind","formats","max_geometry_error_mm","reviewed"}
            or spec["reviewed"] is not True or spec["kind"] not in KINDS):
        raise ValueError("explicit reviewed local volume exchange request required")
    volume=read_volume(spec_path.parent/spec["source"],spec["kind"])
    return export(volume,spec["formats"],destination,
                  max_geometry_error_mm=spec["max_geometry_error_mm"],reviewed=True)


def verify_files(source,directory):
    root=Path(directory)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("local exchange directory required")
    p=root/"manifest.json"
    if p.is_symlink() or not p.is_file() or p.stat().st_size>1_000_000:
        raise ValueError("bounded local exchange manifest required")
    report=_json(p)
    if not isinstance(report,dict) or report.get("kind") not in KINDS:
        raise ValueError("unknown exchange semantic kind")
    return verify(read_volume(source,report["kind"]),root)
