"""Coarse-to-fine segmentation on explicitly preserved physical grids.

The ROI comes only from the coarse prediction, never reference masks.
The fine model predicts the final vocabulary. No missing foreground is
silently repaired; border-touch flags trigger review.
"""
import numpy as np
from .contracts import aligned,fingerprint
from ..preprocessing import crop,resample_to,gaussian
from ..core.image import Spatial

def _grid(image,spacing,max_voxels,*,coarse=False):
    s=np.asarray(spacing,float)
    if s.shape!=(3,) or not np.isfinite(s).all() or (s<=0).any() or (coarse and np.any(s<image.spatial.spacing)):
        raise ValueError("invalid physical spacing for requested grid")
    if type(max_voxels)is not int or max_voxels<1:
        raise ValueError("positive voxel budget required")
    extent=(np.array(image.shape)-1)*image.spatial.spacing
    shape=np.maximum(1,np.ceil(extent/s).astype(int)+1)
    spacing=np.where(shape>1,extent/np.maximum(shape-1,1),s)
    sp=Spatial(image.spatial.origin,spacing,image.spatial.direction)
    if np.prod(shape)>max_voxels: raise ValueError("resampling exceeds voxel budget")
    sigma=float(max(0,np.max((spacing-image.spatial.spacing)/2))) if coarse else 0.
    return resample_to(gaussian(image,sigma) if sigma else image,sp,tuple(shape),max_voxels=max_voxels)

def coarse_image(image,coarse_spacing_mm,max_voxels):
    if image.kind!="intensity": raise ValueError("intensity image required")
    return _grid(image,coarse_spacing_mm,max_voxels,coarse=True)

def predicted_roi(image,low,coarse,*,roi_labels,margin_mm,max_voxels,fine_spacing_mm=None,max_roi_fraction=1.):
    """Single shared ROI implementation for development and test inference."""
    if not np.isfinite(margin_mm) or margin_mm<0 or type(max_voxels)is not int or max_voxels<1:
        raise ValueError("positive grid budget and nonnegative physical margin required")
    if not roi_labels or len(set(roi_labels))!=len(roi_labels) or any(type(k)is not int or not 0<k<=2**32-1 for k in roi_labels):
        raise ValueError("explicit positive ROI labels required")
    coarse=aligned(low,coarse)
    mask=np.isin(coarse.data,roi_labels)
    if not mask.any(): raise ValueError("coarse model produced no ROI")
    # Axis reductions avoid allocating three indices for every foreground voxel.
    axes=[np.flatnonzero(mask.any(axis=tuple(j for j in range(3) if j!=i))) for i in range(3)]
    first=np.array([a[0] for a in axes]); last=np.array([a[-1] for a in axes])
    lo=np.maximum(0,np.floor(image.spatial.index(low.spatial.world(first))-margin_mm/image.spatial.spacing).astype(int))
    hi=np.minimum(image.shape,np.ceil(image.spatial.index(low.spatial.world(last))+margin_mm/image.spatial.spacing).astype(int)+1)
    if np.any(hi<=lo) or np.prod(hi-lo)>max_voxels: raise ValueError("fine ROI exceeds budget")
    if not np.isfinite(max_roi_fraction) or not 0<max_roi_fraction<=1:
        raise ValueError("valid maximum ROI fraction required")
    if np.prod(hi-lo)/np.prod(image.shape)>max_roi_fraction:
        raise ValueError("predicted ROI exceeds frozen field-of-view fraction")
    high=crop(image,lo,hi)
    fine=high if fine_spacing_mm is None else _grid(high,fine_spacing_mm,max_voxels)
    return lo,hi,high,fine

def coarse_to_fine(image,coarse_predict,fine_predict,*,coarse_spacing_mm,roi_labels,
                   output_labels,margin_mm,max_voxels=64_000_000,fine_spacing_mm=None,max_roi_fraction=1.):
    if image.kind!="intensity" or not callable(coarse_predict) or not callable(fine_predict):
        raise ValueError("intensity image and explicit predictors required")
    if not output_labels or len(set(output_labels))!=len(output_labels) or any(type(k)is not int or not 0<k<=2**32-1 for k in output_labels):
        raise ValueError("explicit positive label vocabularies required")
    low=coarse_image(image,coarse_spacing_mm,max_voxels)
    coarse=aligned(low,coarse_predict(low))
    lo,hi,high,fine_input=predicted_roi(image,low,coarse,roi_labels=roi_labels,margin_mm=margin_mm,
                                       max_voxels=max_voxels,fine_spacing_mm=fine_spacing_mm,max_roi_fraction=max_roi_fraction)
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
                   "prediction_sha256":fingerprint(result),"roi_start_xyz":lo.tolist(),"roi_stop_xyz":hi.tolist(),"roi_fraction":float(np.prod(hi-lo)/np.prod(image.shape)),
                   "artificial_boundary_touches":touched,"review_required":True}
