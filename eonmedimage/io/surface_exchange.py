"""Verified full-label surface exchange in physical LPS millimetres."""
import hashlib
import io
import json
import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import zipfile
import zlib

import numpy as np

from ..label_editor import fingerprint
from ..reconstruction import _closed_vertex_links, to_vtk, from_vtk
from ..surface_preview import reconstruct

FORMATS = ("obj", "stl", "vtp")
STL_LIMIT_MM = 1e-4
FACET = np.dtype([("normal", "<f4", (3,)), ("vertices", "<f4", (3,3)), ("attribute", "<u2")])


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _obj(mesh, label):
    buf = io.StringIO()
    buf.write(f"# LPS mm\no label_{label}\n")
    for point in mesh.points:
        buf.write("v %.17g %.17g %.17g\n" % tuple(point))
    for face in mesh.faces:
        buf.write("f %d %d %d\n" % tuple(face + 1))
    data = buf.getvalue().encode("ascii")
    lines = data.splitlines()
    n = len(mesh.points)
    points = np.loadtxt(lines[2:n+2], usecols=(1,2,3))
    faces = np.loadtxt(lines[n+2:], usecols=(1,2,3), dtype=np.int64)
    _require(lines[1] == f"o label_{label}".encode() and np.array_equal(points,mesh.points)
             and np.array_equal(faces-1,mesh.faces), "OBJ geometry or label mismatch")
    return data, 0.


def _stl(mesh, label):
    # STL duplicates vertices and reduces each coordinate to float32.
    with np.errstate(over="ignore"):
        points = mesh.points.astype("<f4")
    error = float(np.linalg.norm(points-mesh.points, axis=1).max())
    _require(error <= STL_LIMIT_MM, "STL coordinate error exceeds 0.0001 mm. Use OBJ or VTP.")
    _require(len(np.unique(points, axis=0)) == len(points), "STL merges distinct vertices")
    a,b,c = points.astype(float)[mesh.faces].transpose(1,0,2)
    normals = np.cross(b-a,c-a)
    u,v,w = mesh.points[mesh.faces].transpose(1,0,2)
    _require(np.all(np.einsum("ij,ij->i", normals, np.cross(v-u,w-u)) > 0),
             "STL collapses or reverses a triangle")
    normals /= np.linalg.norm(normals,axis=1)[:,None]
    facets = np.zeros(len(mesh.faces), dtype=FACET)
    facets["vertices"] = points[mesh.faces]
    facets["normal"] = normals
    header = f"EONMedImage LPS mm label_{label}".encode("ascii").ljust(80,b" ")
    data = header + struct.pack("<I",len(facets)) + facets.tobytes()
    count, = struct.unpack_from("<I",data,80)
    decoded = np.frombuffer(data, dtype=FACET, offset=84)
    _require(len(decoded) == count == len(mesh.faces)
             and np.array_equal(decoded["vertices"],points[mesh.faces])
             and np.allclose(decoded["normal"],normals,atol=1e-7,rtol=0),
             "STL facet mismatch")
    return data, error


def _vtp(mesh, label, *, face_ids=None, legacy=False):
    try:
        from vtkmodules.vtkIOXML import vtkXMLPolyDataWriter, vtkXMLPolyDataReader
        from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
    except ImportError as exc:
        raise RuntimeError("Install eonmedimage[geometry] for VTP.") from exc
    poly = to_vtk(mesh)
    ids = np.full(len(mesh.faces),label,dtype=np.uint64)
    arr = numpy_to_vtk(ids,deep=True)
    arr.SetName("LabelID")
    poly.GetCellData().SetScalars(arr)
    if not legacy:
        version = numpy_to_vtk(np.array([1],np.int32),deep=True)
        version.SetName("EONMedImage_LPS_mm")
        poly.GetFieldData().AddArray(version)
        face_ids = np.zeros(len(mesh.faces),np.int32) if face_ids is None else np.asarray(face_ids)
        _require(face_ids.shape==(len(mesh.faces),) and face_ids.dtype.kind in "iu"
                 and face_ids.min()>=0 and face_ids.max()<=np.iinfo(np.int32).max,
                 "Expected one nonnegative int32 ID per triangle.")
        face_ids = face_ids.astype(np.int32)
        regions = numpy_to_vtk(face_ids,deep=True)
        regions.SetName("ModelFaceID")
        poly.GetCellData().AddArray(regions)
    writer = vtkXMLPolyDataWriter()
    writer.SetInputData(poly)
    writer.SetDataModeToBinary()
    writer.WriteToOutputStringOn()
    _require(writer.Write() == 1 and not writer.GetErrorCode(), "VTP write failed")
    data = writer.GetOutputString()
    if isinstance(data,str):
        data = data.encode("utf-8")
    reader = vtkXMLPolyDataReader()
    reader.ReadFromInputStringOn()
    reader.SetInputString(data)
    reader.Update()
    result = reader.GetOutput()
    if legacy:
        # Reproduce the pre-API-3 label-only VTP bytes solely for archive replay.
        check = from_vtk(result)
        tags = vtk_to_numpy(result.GetCellData().GetArray("LabelID"))
    else:
        check,tags,regions = tagged_surface(result)
        _require(np.array_equal(regions,face_ids), "VTP face ID mismatch")
    _require(not reader.GetErrorCode() and np.array_equal(check.points,mesh.points)
             and np.array_equal(check.faces,mesh.faces) and tags.dtype==ids.dtype
             and np.array_equal(tags,ids), "VTP geometry or tag mismatch")
    return data, 0.


def tagged_surface(poly):
    """Decode versioned LPS/mm polydata, retaining integer labels without a float cast."""
    from vtkmodules.util.numpy_support import vtk_to_numpy
    version = poly.GetFieldData().GetArray("EONMedImage_LPS_mm")
    labels = poly.GetCellData().GetArray("LabelID")
    faces = poly.GetCellData().GetArray("ModelFaceID")
    _require(version is not None and labels is not None and faces is not None
             and poly.GetPoints() is not None, "Missing version or surface fields")
    revision = vtk_to_numpy(version)
    _require(revision.dtype==np.int32 and np.array_equal(revision,[1]) and
             vtk_to_numpy(poly.GetPoints().GetData()).dtype==np.float64, "Invalid LPS surface schema")
    mesh = from_vtk(poly)
    ids,regions = vtk_to_numpy(labels),vtk_to_numpy(faces)
    _require(ids.dtype==np.uint64 and regions.dtype==np.int32
             and ids.shape==regions.shape==(len(mesh.faces),) and regions.min()>=0,
             "Invalid triangle label or port ID")
    return mesh,ids.copy(),regions.copy()


def _json(obj):
    return (json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()


def build(volume, labels, formats, *, anatomy=None):
    """Build one archive from the actual volume, never from clipped display triangles."""
    return _build(volume,labels,formats,anatomy,legacy=False)


def _build(volume,labels,formats,anatomy,legacy):
    _require(isinstance(formats,(list,tuple)) and 0 < len(formats) <= 3
             and all(f in FORMATS for f in formats) and len(set(formats)) == len(formats),
             "Select distinct OBJ, STL or VTP formats.")
    layers = reconstruct(volume,labels)
    report = dict(schema="eonmedimage.surface-exchange.v1", coordinate_system="LPS", units="mm",
                  source_sha256=fingerprint(volume), shape_xyz=list(volume.shape),
                  spatial=volume.spatial.to_dict(), full_labels=True, clinical_validation=False,
                  status="unreviewed", layers=[])
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
        for label,(mesh,stats) in layers.items():
            _closed_vertex_links(mesh)
            quality = mesh.quality()
            _require(quality["signed_volume_mm3"] is not None and quality["signed_volume_mm3"] > 0,
                     "Expected a closed oriented surface with positive signed volume.")
            layer = dict(stats, quality=quality, level=mesh.reconstruction_level, files={})
            if anatomy is not None:
                layer["anatomy"] = anatomy[label]
            report["layers"].append(layer)
            for fmt in formats:
                if fmt=="vtp":
                    data,error = _vtp(mesh,label,legacy=legacy)
                else:
                    data,error = {"obj":_obj,"stl":_stl}[fmt](mesh,label)
                name = f"label_{label}.{fmt}"
                archive.writestr(name,data)
                layer["files"][name] = dict(sha256=hashlib.sha256(data).hexdigest(),
                                            bytes=len(data), max_vertex_error_mm=error)
        archive.writestr("manifest.json",_json(report))
    return stream.getvalue(),report


def verify(volume, labels, formats, archive, *, anatomy=None):
    """Replay in the same environment. Never extract files or parse outside mesh data."""
    _,expected = build(volume,labels,formats,anatomy=anatomy)
    try:
        _match_archive(archive,expected)
    except ValueError:
        if "vtp" not in formats:
            raise
        _,expected = _build(volume,labels,formats,anatomy,legacy=True)
        _match_archive(archive,expected)
    return expected


def _match_archive(archive,expected):
    entries = {k:v for layer in expected["layers"] for k,v in layer["files"].items()}
    manifest = _json(expected)
    entries["manifest.json"] = dict(bytes=len(manifest),sha256=hashlib.sha256(manifest).hexdigest())
    try:
        with zipfile.ZipFile(archive) as z:
            _require(sorted(z.namelist()) == sorted(entries), "Surface archive inventory mismatch")
            for name,info in entries.items():
                member = z.getinfo(name)
                _require(member.file_size == info["bytes"] and member.compress_type == zipfile.ZIP_DEFLATED,
                         "Unexpected surface member size or encoding")
                _require(hashlib.sha256(z.read(member)).hexdigest() == info["sha256"],
                         "Surface payload or provenance mismatch")
    except (zipfile.BadZipFile, EOFError, zlib.error) as exc:
        raise ValueError("Invalid surface ZIP") from exc


def publish(volume, labels, formats, output, *, anatomy=None):
    data,report = build(volume,labels,formats,anatomy=anatomy)
    target = Path(output)
    with TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp)/"surfaces.zip"
        staged.write_bytes(data)
        os.link(staged,target)
    return report


def section_source(masks):
    from ..vascular.section_profile import _labels, REQUIRED, OPTIONAL
    _,data = _labels(masks)
    anatomy = {i:name for i,name in enumerate(REQUIRED+OPTIONAL,1) if name in masks}
    return masks["true_lumen"].with_data(data,"label"),anatomy
