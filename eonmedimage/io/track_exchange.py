"""Checked open-surface exchange, separate from the closed label exporter."""
import hashlib
import io
import zipfile

import numpy as np

from .surface_exchange import _json, _stl, _vtp
from ..reconstruction import Surface
from ..vascular.track_quality import audit, contacts


def prepare(active, opposite, formats, *, paired=False):
    if not formats or len(set(formats))!=len(formats) or not set(formats)<={"stl","vtp"}:
        raise ValueError("Choose STL, VTP or both.")
    report = audit(active,opposite)
    if not report["passed"]:
        return None, report
    label = {"true_lumen":1,"false_lumen":2}[active.name]
    files = {"active.json":_json(active.export()), "opposite.json":_json(opposite.export())}
    tracks = (active,opposite) if paired else (active,)
    report["mesh_labels"] = {}
    rounded = []
    for track in tracks:
        tag = {"true_lumen":1,"false_lumen":2}[track.name]
        report["mesh_labels"][track.name] = tag
        for fmt in formats:
            data,error = {"stl":_stl,"vtp":_vtp}[fmt](track.mesh,tag)
            files[track.name+"."+fmt] = data
            if fmt=="stl":
                rounded.append(Surface(track.mesh.points.astype(np.float32),track.mesh.faces))
                report.setdefault("stl_errors_mm",{})[track.name] = error
    if rounded:
        report["stl_max_vertex_error_mm"] = max(report["stl_errors_mm"].values())
        checks = dict(active_self=contacts(rounded[0]),between=contacts(rounded[0],opposite.mesh))
        if paired:
            checks.update(opposite_self=contacts(rounded[1]),
                          opposite_against_active=contacts(rounded[1],active.mesh),
                          both_rounded=contacts(rounded[0],rounded[1]))
        report["stl_checks"] = checks
        if any(c["contact_pairs"] for c in checks.values()):
            report["passed"] = False
            return None, report
    report["files"] = {name:dict(sha256=hashlib.sha256(data).hexdigest(),bytes=len(data))
                       for name,data in files.items()}
    report.update(coordinate_system="LPS",units="mm",open_ends=True,label_id=label)
    stream = io.BytesIO()
    with zipfile.ZipFile(stream,"w",zipfile.ZIP_DEFLATED) as archive:
        for name,data in files.items():
            archive.writestr(name,data)
        archive.writestr("manifest.json",_json(report))
    return stream.getvalue(),report
