"""Reference-based image and flow validation. No clinical performance claim."""
import numpy as np
from scipy.ndimage import binary_erosion,distance_transform_edt


def segmentation_metrics(pred,ref):
    if pred.kind!='mask' or ref.kind!='mask' or pred.shape!=ref.shape or not pred.spatial.same(ref.spatial): raise ValueError('aligned masks required')
    a,b=pred.data.astype(bool),ref.data.astype(bool)
    if not a.any() or not b.any(): raise ValueError('nonempty masks required for surface distances')
    inter=(a&b).sum(); union=(a|b).sum(); ar=a&~binary_erosion(a); br=b&~binary_erosion(b)
    ab=distance_transform_edt(~br,sampling=ref.spatial.spacing)[ar]; ba=distance_transform_edt(~ar,sampling=ref.spatial.spacing)[br]
    return {'dice':float(2*inter/(a.sum()+b.sum())),'iou':float(inter/union),'hd95_mm':float(max(np.percentile(ab,95),np.percentile(ba,95))),'assd_mm':float((ab.sum()+ba.sum())/(len(ab)+len(ba))),'volume_relative_error':float((int(a.sum())-int(b.sum()))/b.sum())}
