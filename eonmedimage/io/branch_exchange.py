"""Verified VTP with unambiguous port IDs and the source tree."""
import hashlib
import io
import zipfile

from .surface_exchange import _json, _vtp


def package(branch, selected, inlet):
    if type(inlet) is not int or inlet not in branch.caps:
        raise ValueError("Select an inlet from the reconstructed ports.")
    mesh,tags = branch.surface(selected)
    vtp,_ = _vtp(mesh,int(branch.report["label"]),face_ids=tags)
    tree = _json(branch.report)
    ports = [dict(p,role="inlet" if p["id"]==inlet else "outlet",
                  capped=p["id"] in selected) for p in branch.ports]
    files = {"branches.vtp":vtp,"centerlines.json":tree}
    manifest = dict(schema="eonmedimage.branch-ports.v1",clinical_validation=False,
                    coordinate_system="LPS",units="mm",source_sha256=branch.report["source_sha256"],
                    requested_inset_mm=branch.inset,exact_cuts=branch.exact_cuts,wall_face_id=0,ports=ports,
                    quality=mesh.quality(),sha256={k:hashlib.sha256(v).hexdigest() for k,v in files.items()})
    if branch.smoothing_cycles:
        manifest["smoothing"] = dict(method="taubin_fixed_rims",cycles=branch.smoothing_cycles,
                                     weights=[.5,-.53],closed_volume_change=branch.volume_change)
    stream = io.BytesIO()
    with zipfile.ZipFile(stream,"w",zipfile.ZIP_DEFLATED) as archive:
        for k,v in files.items():
            archive.writestr(k,v)
        archive.writestr("manifest.json",_json(manifest))
    return stream.getvalue()
