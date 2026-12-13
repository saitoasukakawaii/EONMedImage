"""Prediction-only component selection and physical ROI diagnostics.

Component selection is an engineering localization heuristic, not an
anatomical classifier. A prospective validation split must qualify it.
"""
import numpy as np
from scipy import ndimage as ndi
from .contracts import aligned,fingerprint

def select_components(prediction,labels,*,component_policy=None):
    if prediction.kind!="label" or not labels or len(set(labels))!=len(labels) or any(type(k)is not int or k<=0 for k in labels):
        raise ValueError("integer prediction and explicit positive ROI labels required")
    mask=np.isin(prediction.data,labels)
    if not mask.any(): raise ValueError("coarse model produced no ROI")
    if component_policy is None:
        return mask,{"mode":"all","foreground_voxels":int(mask.sum()),"retained_voxels":int(mask.sum())}
    if not isinstance(component_policy,dict) or set(component_policy)!={"min_volume_mm3","max_components"}:
        raise ValueError("explicit component volume and count policy required")
    volume=component_policy["min_volume_mm3"]; limit=component_policy["max_components"]
    if type(volume) not in (int,float) or not np.isfinite(volume) or volume<0 or type(limit)is not int or limit<1:
        raise ValueError("invalid component policy")
    components,n=ndi.label(mask,ndi.generate_binary_structure(3,1))
    counts=np.bincount(components.ravel(),minlength=n+1)
    mm3=float(np.prod(prediction.spatial.spacing))
    eligible=np.flatnonzero(counts[1:]*mm3>=volume)+1
    order=np.lexsort((eligible,-counts[eligible]))
    keep=eligible[order[:limit]]
    if not len(keep): raise ValueError("no components satisfy frozen ROI policy")
    lookup=np.zeros(n+1,bool); lookup[keep]=True
    selected=lookup[components]
    return selected,{"mode":"components","components":n,"retained_components":len(keep),
                     "foreground_voxels":int(mask.sum()),"retained_voxels":int(selected.sum()),
                     "retained_volume_mm3":float(selected.sum()*mm3),"component_policy":dict(component_policy)}

def roi_bounds(image,low,coarse,*,roi_labels,margin_mm,max_voxels,max_roi_fraction=1.,component_policy=None):
    """Bound a prediction in the original physical grid, without looking at GT."""
    if image.kind!="intensity" or low.kind!="intensity":
        raise ValueError("intensity volumes required")
    if not np.isfinite(margin_mm) or margin_mm<0 or type(max_voxels)is not int or max_voxels<1:
        raise ValueError("positive grid budget and nonnegative physical margin required")
    if not np.isfinite(max_roi_fraction) or not 0<max_roi_fraction<=1:
        raise ValueError("valid maximum ROI fraction required")
    # The cascade creates an axis-aligned physical subgrid in the original
    # orientation. Reject unrelated grids rather than bounding two corners
    # of a rotated grid incorrectly.
    if not np.allclose(image.spatial.direction,low.spatial.direction,rtol=0,atol=1e-8):
        raise ValueError("coarse and source grid directions differ")
    coarse=aligned(low,coarse)
    mask,selection=select_components(coarse,roi_labels,component_policy=component_policy)
    axes=[np.flatnonzero(mask.any(axis=tuple(j for j in range(3) if j!=i))) for i in range(3)]
    first=np.array([a[0] for a in axes]); last=np.array([a[-1] for a in axes])
    lo=np.maximum(0,np.floor(image.spatial.index(low.spatial.world(first))-margin_mm/image.spatial.spacing).astype(int))
    hi=np.minimum(image.shape,np.ceil(image.spatial.index(low.spatial.world(last))+margin_mm/image.spatial.spacing).astype(int)+1)
    if np.any(hi<=lo) or np.prod(hi-lo)>max_voxels: raise ValueError("fine ROI exceeds budget")
    fraction=float(np.prod(hi-lo)/np.prod(image.shape))
    if fraction>max_roi_fraction:
        raise ValueError("predicted ROI exceeds frozen field-of-view fraction")
    return lo,hi,{"roi_fraction":fraction,"selection":selection}

def coverage(reference,lo,hi,labels=(1,2)):
    if reference.kind!="label": raise ValueError("reference label required")
    cropped=reference.data[tuple(slice(int(a),int(b)) for a,b in zip(lo,hi))]
    report={}
    for k in labels:
        total=int(np.count_nonzero(reference.data==k))
        if not total: raise ValueError("reference class absent for coverage")
        report[str(k)]=int(np.count_nonzero(cropped==k))/total
    return report

def check_geometry(image,prediction,geometry,*,max_roi_fraction=1.):
    """Independently recompute final prediction bounds and truncation flags."""
    pred=aligned(image,prediction)
    if geometry.get("source_sha256")!=fingerprint(image) or geometry.get("prediction_sha256")!=fingerprint(pred):
        raise ValueError("geometry source/prediction identity differs")
    raw=(geometry.get("roi_start_xyz"),geometry.get("roi_stop_xyz"))
    if any(not isinstance(x,list) or len(x)!=3 or any(type(v)is not int for v in x) for x in raw):
        raise ValueError("invalid ROI receipt bounds")
    lo,hi=map(np.asarray,raw)
    if np.any(lo<0) or np.any(hi>image.shape) or np.any(hi<=lo):
        raise ValueError("invalid ROI bounds")
    fraction=float(np.prod(hi-lo)/np.prod(image.shape))
    if not np.isfinite(max_roi_fraction) or not 0<max_roi_fraction<=1 or fraction>max_roi_fraction or geometry.get("roi_fraction")!=fraction:
        raise ValueError("ROI receipt fraction differs")
    sub=pred.data[tuple(slice(a,b) for a,b in zip(lo,hi))]
    if np.count_nonzero(sub)!=np.count_nonzero(pred.data):
        raise ValueError("prediction outside recorded ROI")
    touched=[]
    for ax in range(3):
        for index,artificial in ((0,lo[ax]>0),(-1,hi[ax]<image.shape[ax])):
            if artificial and np.any(np.take(sub,index,axis=ax)>0): touched.append([ax,index])
    if geometry.get("artificial_boundary_touches")!=touched:
        raise ValueError("independently recomputed ROI boundary flags differ")
    return {"roi_fraction":fraction,"artificial_boundary_touches":touched}
