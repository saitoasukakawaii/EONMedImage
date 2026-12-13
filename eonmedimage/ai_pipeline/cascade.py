"""Coarse-to-fine segmentation on explicitly preserved physical grids.

The ROI comes only from the coarse prediction, never reference masks.
The fine model predicts the final vocabulary. No missing foreground is
silently repaired; border-touch flags trigger review.
"""
import numpy as np
from .contracts import aligned,fingerprint
from ..preprocessing import crop,resample_to,gaussian
from ..core.image import Spatial

def coarse_to_fine(image,coarse_predict,fine_predict,*,coarse_spacing_mm,roi_labels,
                   output_labels,margin_mm,max_voxels=64_000_000,fine_spacing_mm=None):
    if image.kind!="intensity" or not callable(coarse_predict) or not callable(fine_predict):
        raise ValueError("intensity image and explicit predictors required")
    s=np.asarray(coarse_spacing_mm,float)
    if s.shape!=(3,) or not np.isfinite(s).all() or np.any(s<image.spatial.spacing):
        raise ValueError("coarse spacing must not be finer than the source grid")
    if not np.isfinite(margin_mm) or margin_mm<0 or type(max_voxels)is not int or max_voxels<1:
        raise ValueError("positive grid budget and nonnegative physical margin required")
    for seq in (roi_labels,output_labels):
        if not seq or len(set(seq))!=len(seq) or any(type(k)is not int or not 0<k<=2**32-1 for k in seq):
            raise ValueError("explicit positive label vocabularies required")
    # Preserve both source endpoints with an adjusted uniform coarse spacing;
    # no label-derived geometry or crop is used before inference.
    extent=(np.array(image.shape)-1)*image.spatial.spacing
    shape=np.maximum(1,np.ceil(extent/s).astype(int)+1)
    spacing=np.where(shape>1,extent/np.maximum(shape-1,1),s)
    sp=Spatial(image.spatial.origin,spacing,image.spatial.direction)
    sigma=float(max(0,np.max((spacing-image.spatial.spacing)/2)))
    low=resample_to(gaussian(image,sigma) if sigma else image,sp,tuple(shape),max_voxels=max_voxels)
    coarse=aligned(low,coarse_predict(low))
    mask=coarse.with_data(np.isin(coarse.data,roi_labels),"mask")
    if not mask.data.any(): raise ValueError("coarse model produced no ROI")
    ij=np.argwhere(mask.data)
    lo=np.maximum(0,np.floor(image.spatial.index(low.spatial.world(ij.min(0))) - margin_mm/image.spatial.spacing).astype(int))
    hi=np.minimum(image.shape,np.ceil(image.spatial.index(low.spatial.world(ij.max(0))) + margin_mm/image.spatial.spacing).astype(int)+1)
    if np.any(hi<=lo) or np.prod(hi-lo)>max_voxels: raise ValueError("fine ROI exceeds budget")
    high=crop(image,lo,hi)
    fine_input=high
    if fine_spacing_mm is not None:
        fs=np.asarray(fine_spacing_mm,float)
        if fs.shape!=(3,) or not np.isfinite(fs).all() or (fs<=0).any():
            raise ValueError("positive fine spacing required")
        ext=(np.array(high.shape)-1)*high.spatial.spacing
        n=np.maximum(1,np.ceil(ext/fs).astype(int)+1)
        dsp=np.where(n>1,ext/np.maximum(n-1,1),fs)
        fine_input=resample_to(high,Spatial(high.spatial.origin,dsp,high.spatial.direction),tuple(n),max_voxels=max_voxels)
    fine=aligned(fine_input,fine_predict(fine_input))
    if not set(map(int,np.unique(fine.data)))<={0,*output_labels} or not fine.data.any():
        raise ValueError("fine output absent or outside declared vocabulary")
    mapped=resample_to(fine,high.spatial,high.shape,order=0,max_voxels=max_voxels) if fine_input is not high else fine
    if not mapped.data.any(): raise ValueError("fine labels lost during mapping")
    out=np.zeros(image.shape,np.uint32)
    out[tuple(slice(a,b) for a,b in zip(lo,hi))]=mapped.data
    # Any foreground touching an artificial crop boundary can indicate truncation.
    touched=[]
    for ax in range(3):
        for index,artificial in ((0,lo[ax]>0),(-1,hi[ax]<image.shape[ax])):
            if artificial and np.any(np.take(mapped.data,index,axis=ax)>0): touched.append([ax,index])
    result=image.with_data(out,"label")
    return result,{"scope":"COARSE_FINE_CANDIDATE_REVIEW_REQUIRED","source_sha256":fingerprint(image),
                   "coarse_sha256":fingerprint(coarse),"fine_sha256":fingerprint(fine),
                   "prediction_sha256":fingerprint(result),"roi_start_xyz":lo.tolist(),"roi_stop_xyz":hi.tolist(),
                   "artificial_boundary_touches":touched,"review_required":True}
