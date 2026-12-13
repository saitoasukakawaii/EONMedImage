"""Reference-based image and flow validation. No clinical performance claim."""
import numpy as np
from scipy.ndimage import binary_erosion,distance_transform_edt


def _union_bounds(a,b):
    """Exact half-open bounds containing ALL foreground of both masks."""
    axes=[]
    for i in range(3):
        reduce=tuple(j for j in range(3) if j!=i)
        ix=np.flatnonzero(a.any(axis=reduce)|b.any(axis=reduce))
        if not len(ix): raise ValueError("empty mask union")
        axes.append(slice(int(ix[0]),int(ix[-1])+1))
    return tuple(axes)


def segmentation_metrics(pred,ref):
    if pred.kind!='mask' or ref.kind!='mask' or pred.shape!=ref.shape or not pred.spatial.same(ref.spatial): raise ValueError('aligned masks required')
    a,b=pred.data.astype(bool,copy=False),ref.data.astype(bool,copy=False)
    if not a.any() or not b.any(): raise ValueError('nonempty masks required for surface distances')
    # This is an evaluation-only exact computational reduction, not an
    # inference crop. The union includes every false positive and negative.
    # Outside the bounds both masks are zero, so zero-border erosion and
    # nearest distances to every surface voxel are unchanged. The order of
    # selected surface samples is also unchanged (C-order). Avoid full-CTA
    # float64 EDT temporaries when the two masks occupy a small region.
    bounds=_union_bounds(a,b)
    a,b=a[bounds],b[bounds]
    inter=(a&b).sum(); union=(a|b).sum(); ar=a&~binary_erosion(a); br=b&~binary_erosion(b)
    ab=distance_transform_edt(~br,sampling=ref.spatial.spacing)[ar]; ba=distance_transform_edt(~ar,sampling=ref.spatial.spacing)[br]
    return {'dice':float(2*inter/(a.sum()+b.sum())),'iou':float(inter/union),'hd95_mm':float(max(np.percentile(ab,95),np.percentile(ba,95))),'assd_mm':float((ab.sum()+ba.sum())/(len(ab)+len(ba))),'volume_relative_error':float((int(a.sum())-int(b.sum()))/b.sum())}
