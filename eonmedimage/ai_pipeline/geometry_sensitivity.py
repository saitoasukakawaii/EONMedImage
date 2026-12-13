"""Fixed physical sections and geometric resistance sensitivity.

Compare reviewed segmentation variants in a common physical coordinate
system. Do not automatically perturb or repair patient anatomy.
"""
import numpy as np
from scipy.ndimage import map_coordinates, label, generate_binary_structure
from ..vascular.contours import frames
from ..vascular.paths import VesselPath
from .contracts import fingerprint

def section_profile(mask,path,*,half_width_mm,step_mm):
    if mask.kind!="mask" or not mask.data.any() or not isinstance(path,VesselPath):
        raise ValueError("nonempty mask and explicit reviewed path required")
    if not np.isfinite([half_width_mm,step_mm]).all() or min(half_width_mm,step_mm)<=0:
        raise ValueError("positive section policy required")
    n=int(np.ceil(half_width_mm/step_mm))
    if n>1024 or len(path.points)*(2*n+1)**2>100_000_000: raise ValueError("section work exceeds budget")
    grid=np.arange(-n,n+1)*step_mm
    uv=np.stack(np.meshgrid(grid,grid,indexing="ij"),axis=-1)
    areas=[]
    for frame in frames(path):
        ijk=mask.spatial.index(frame.world(uv))
        if np.any(ijk<-.5) or np.any(ijk>np.array(mask.shape)-.5):
            raise ValueError("section field extends beyond source image")
        b=map_coordinates(mask.data,np.moveaxis(ijk,-1,0),order=0,mode="nearest").astype(bool)
        if not b.any() or any(np.take(b,i,axis=ax).any() for ax in range(2) for i in (0,-1)):
            raise ValueError("empty or clipped cross section")
        if label(b,generate_binary_structure(2,1))[1]!=1: raise ValueError("ambiguous multi-lumen cross section")
        if not b[n,n]: raise ValueError("reviewed centerline outside variant mask")
        areas.append(float(b.sum()*step_mm**2))
    return np.asarray(areas)

def geometry_sensitivity(baseline,variants,path,*,half_width_mm,step_mm,viscosity_pa_s,reviewed):
    if reviewed is not True or not isinstance(variants,dict) or not variants or "baseline" in variants:
        raise ValueError("explicit reviewed baseline and named alternatives required")
    if not np.isfinite(viscosity_pa_s) or viscosity_pa_s<=0: raise ValueError("positive viscosity required")
    all_masks={"baseline":baseline,**variants}; rows={}
    for name,v in all_masks.items():
        if not isinstance(name,str) or not name or v.shape!=baseline.shape or not v.spatial.same(baseline.spatial):
            raise ValueError("common segmentation grid required")
        a=section_profile(v,path,half_width_mm=half_width_mm,step_mm=step_mm)
        s=path.arc_length*1e-3; a_si=a*1e-6
        r=8*np.pi*viscosity_pa_s/a_si**2
        R=float(np.sum(np.diff(s)*(r[:-1]+r[1:])/2))
        rows[name]={"mask_sha256":fingerprint(v),"area_mm2":a.tolist(),
                    "equivalent_radius_mm":np.sqrt(a/np.pi).tolist(),"volume_mm3":float(v.data.sum()*np.prod(v.spatial.spacing)),
                    "resistance_pa_s_m3":R}
    base=rows["baseline"]; changes={}
    for name,row in rows.items():
        if name=="baseline": continue
        da=np.array(row["area_mm2"])/base["area_mm2"]-1.
        changes[name]={"max_abs_area_relative_change":float(np.max(abs(da))),
                       "volume_relative_change":row["volume_mm3"]/base["volume_mm3"]-1.,
                       "resistance_relative_change":row["resistance_pa_s_m3"]/base["resistance_pa_s_m3"]-1.}
    return {"baseline":base,"variants":{k:v for k,v in rows.items() if k!="baseline"},"changes":changes,
            "arc_length_mm":path.arc_length.tolist(),"scope":"fixed-section pixel estimates and locally circular Poiseuille resistance proxy; not CFD"}
