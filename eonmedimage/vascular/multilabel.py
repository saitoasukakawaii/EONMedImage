"""Seed-constrained TL/FL/thrombus proposals. No diagnostic classification."""
import numpy as np
from skimage.graph import MCP_Geometric
from ..core.image import ImageVolume

ANATOMY_IDS=(1,2,5)  # TL, FL, thrombus; background/undecided is zero


def seeded_anatomy(ct,envelope,seeds,*,intensity_scale_hu=30.,intensity_weight=4.,ambiguity=.03,max_voxels=2_000_000):
    """Compete physical geodesic costs in a reviewed envelope.

    Each semantic class must have explicit seed voxels. Unreachable or
    low-margin voxels remain zero (unknown), not silently called thrombus.
    CT intensity is used as a cost, not a universal diagnostic HU threshold.
    """
    if ct.kind!='intensity' or envelope.kind!='mask' or seeds.kind!='label' or any(v.shape!=ct.shape or not v.spatial.same(ct.spatial) for v in (envelope,seeds)):
        raise ValueError('aligned CTA, envelope and semantic seed labels required')
    if ct.data.size>max_voxels or not np.isfinite([intensity_scale_hu,intensity_weight,ambiguity]).all() or intensity_scale_hu<=0 or intensity_weight<0 or not 0<=ambiguity<1:
        raise ValueError('invalid segmentation controls or ROI exceeds budget')
    inside=envelope.data.astype(bool); marked=seeds.data
    if not inside.any() or not set(np.unique(marked))<=set((0,*ANATOMY_IDS)) or np.any((marked>0)&~inside):
        raise ValueError('unknown or out-of-envelope seed')
    labels=[k for k in ANATOMY_IDS if np.any(marked==k)]
    if not {1,2}<=set(labels): raise ValueError('explicit true and false lumen seeds required')
    costs=[]
    for k in labels:
        samples=ct.data[marked==k]
        med=float(np.median(samples))
        scale=max(float(intensity_scale_hu),1.4826*float(np.median(abs(samples-med))))
        cost=1+intensity_weight*np.minimum(((ct.data.astype(float)-med)/scale)**2,100.)
        cost[~inside|( (marked!=0)&(marked!=k) )]=np.inf
        starts=[tuple(x) for x in np.argwhere(marked==k)]
        distance,_=MCP_Geometric(cost,fully_connected=False,sampling=tuple(ct.spatial.spacing)).find_costs(starts)
        costs.append(distance)
    stack=np.stack(costs); order=np.argsort(stack,axis=0); best=np.take_along_axis(stack,order[:1],axis=0)[0]; second=np.take_along_axis(stack,order[1:2],axis=0)[0]
    confident=inside&np.isfinite(best)&(~np.isfinite(second))
    both=inside&np.isfinite(best)&np.isfinite(second)
    confident[both]=(second[both]-best[both])>ambiguity*np.maximum(second[both],1e-12)
    out=np.zeros(ct.shape,np.uint16); out[confident]=np.array(labels,np.uint16)[order[0][confident]]
    out[marked>0]=marked[marked>0]
    return ImageVolume(out,ct.spatial,'label'),{'method':'seeded_physical_geodesic_competition','review_required':True,
             'counts':{str(k):int((out==k).sum()) for k in labels},'unknown_inside':int(np.count_nonzero(inside&(out==0))),
             'thrombus_seeded':5 in labels}


def semantic_prediction(prediction,channel_map):
    """Map explicitly documented local model class IDs into anatomical IDs.

    Unmapped predictions fail closed. This is independent of trained weights.
    """
    if prediction.kind!='label' or not isinstance(channel_map,dict) or not channel_map:
        raise ValueError('integer model labels and explicit map required')
    if any(type(k)!=int or k<0 or type(v)!=int or v not in (0,*ANATOMY_IDS) for k,v in channel_map.items()):
        raise ValueError('invalid model-to-anatomy map')
    if not {1,2}<=set(channel_map.values()) or not set(np.unique(prediction.data))<=set(channel_map):
        raise ValueError('model map lacks required classes or unknown prediction labels')
    out=np.zeros(prediction.shape,np.uint16)
    for k,v in channel_map.items(): out[prediction.data==k]=v
    return ImageVolume(out,prediction.spatial,'label')
