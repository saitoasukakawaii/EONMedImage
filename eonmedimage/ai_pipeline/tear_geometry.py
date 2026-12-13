"""3D reconstruction of explicitly reviewed tear masks, not tear detection."""
import numpy as np
from scipy import ndimage as ndi
from ..vascular.dissection import Dissection
from ..reconstruction import mask_to_surface
from .contracts import fingerprint
from .tear_measure import measure_reviewed_tear

def describe_tears(anatomy,*,reviewed,sections=None):
    if reviewed is not True or not isinstance(anatomy,Dissection):
        raise ValueError("explicit reviewed dissection required")
    report=anatomy.report()
    contacts={x["name"]:x for x in report["tears"]}
    if sections is not None and (not isinstance(sections,dict) or set(sections)!=set(contacts)):
        raise ValueError("explicit section for each reviewed tear required")
    out=[]
    for tear in anatomy.tears:
        v=tear.mask
        if ndi.label(v.data,ndi.generate_binary_structure(3,1))[1]!=1: raise ValueError("ambiguous tear component")
        p=v.spatial.world(np.argwhere(v.data))
        # Bounds refer to voxel centers, not the interpolated surface.
        row={"name":tear.name,"centroid_lps_mm":p.mean(axis=0).tolist(),
             "center_bounds_lps_mm":[p.min(0).tolist(),p.max(0).tolist()],
             "volume_mm3":float(len(p)*np.prod(v.spatial.spacing)),
             "mask_sha256":fingerprint(v),"contacts":contacts[tear.name]}
        s=mask_to_surface(v)
        q=s.quality()
        if q["components"]!=1 or q["boundary_edges"] or q["nonmanifold_edges"]:
            raise ValueError("invalid reconstructed tear surface")
        row["surface_quality"]=q
        if sections is not None:
            policy=sections[tear.name]
            row["section"]=measure_reviewed_tear(v,approved=True,**policy)
        out.append(row)
    return {"tears":out,"scope":"reviewed voxel-mask reconstruction and section estimates, not anatomical detection"}
