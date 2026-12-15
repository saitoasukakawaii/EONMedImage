"""Checked open-surface exchange, separate from the closed label exporter."""
import hashlib
import io
import zipfile

import numpy as np

from .surface_exchange import _json, _stl, _vtp
from ..reconstruction import Surface
from ..vascular.track_quality import audit, contacts


def prepare(active, opposite, formats):
    if not formats or len(set(formats))!=len(formats) or not set(formats)<={"stl","vtp"}:
        raise ValueError("Choose STL, VTP or both.")
    report = audit(active,opposite)
    if not report["passed"]:
        return None, report
    label = {"true_lumen":1,"false_lumen":2}[active.name]
    files = {"active.json":_json(active.export()), "opposite.json":_json(opposite.export())}
    for fmt in formats:
        data,error = {"stl":_stl,"vtp":_vtp}[fmt](active.mesh,label)
        if fmt=="stl":
            reduced = Surface(active.mesh.points.astype(np.float32),active.mesh.faces)
            report["stl_max_vertex_error_mm"] = error
            report["stl_checks"] = dict(active_self=contacts(reduced),
                                        between=contacts(reduced,opposite.mesh))
            if any(c["contact_pairs"] for c in report["stl_checks"].values()):
                report["passed"] = False
                return None, report
        files[active.name+"."+fmt] = data
    report["files"] = {name:dict(sha256=hashlib.sha256(data).hexdigest(),bytes=len(data))
                       for name,data in files.items()}
    report.update(coordinate_system="LPS",units="mm",open_ends=True,label_id=label)
    stream = io.BytesIO()
    with zipfile.ZipFile(stream,"w",zipfile.ZIP_DEFLATED) as archive:
        for name,data in files.items():
            archive.writestr(name,data)
        archive.writestr("manifest.json",_json(report))
    return stream.getvalue(),report
