"""Quantify explicitly reviewed tear planes; voxel contacts are not orifice area."""
import numpy as np
from scipy.ndimage import map_coordinates,label,generate_binary_structure
from ..vascular.contours import Frame
from .contracts import fingerprint

def measure_reviewed_tear(mask,frame,*,half_width_mm,step_mm,approved):
    if approved is not True or mask.kind!="mask" or not mask.data.any() or not isinstance(frame,Frame):
        raise ValueError("explicit reviewed tear mask and section frame required")
    if not np.isfinite([half_width_mm,step_mm]).all() or half_width_mm<=0 or step_mm<=0:
        raise ValueError("positive physical section policy required")
    n=int(np.ceil(half_width_mm/step_mm))
    if n>1024: raise ValueError("section exceeds budget")
    grid=np.arange(-n,n+1)*step_mm
    uv=np.stack(np.meshgrid(grid,grid,indexing="ij"),axis=-1)
    idx=mask.spatial.index(frame.world(uv))
    section=map_coordinates(mask.data.astype(np.uint8),np.moveaxis(idx,-1,0),order=0,mode="constant",cval=0).astype(bool)
    if not section.any() or any(np.take(section,i,axis=ax).any() for ax in range(2) for i in (0,-1)):
        raise ValueError("empty or clipped tear section")
    if label(section,generate_binary_structure(2,1))[1]!=1:
        raise ValueError("ambiguous disconnected tear section")
    area=float(section.sum()*step_mm**2)
    centroid=frame.world(uv[section].mean(axis=0))
    return {"area_mm2":area,"equivalent_diameter_mm":float(np.sqrt(4*area/np.pi)),
            "centroid_lps_mm":centroid.tolist(),"normal_lps":frame.tangent.tolist(),
            "step_mm":step_mm,"mask_sha256":fingerprint(mask),
            "scope":"reviewed plane pixel quadrature; resolution-dependent, not clinical orifice ground truth"}
