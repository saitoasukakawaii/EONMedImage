"""Review queue from raw, unreviewed model disagreement only."""
import json
from pathlib import Path
import numpy as np
from .contracts import aligned,fingerprint,numeric_image_fingerprint
from .dataset import load_manifest

def rank_pool(manifest,candidates,*,labels,budget,roi_min_voxels=1):
    """Candidates: case, group, image, predictions, ROI (predeclared, not GT).
    Refuses known development/held-out patient IDs or duplicate image content.
    Scores are review priority, not calibrated error probability.
    """
    if type(budget)is not int or budget<1 or type(roi_min_voxels)is not int or roi_min_voxels<1:
        raise ValueError("positive review budget required")
    ids=tuple(labels)
    if not ids or len(set(ids))!=len(ids) or any(type(k)is not int or k<=0 for k in ids): raise ValueError("explicit label vocabulary required")
    known=load_manifest(manifest,verify=False); known_groups={c.group for c in known}; known_ids={c.id for c in known}
    known_hashes=set()
    for c in known:
        image,_=c.load(); known_hashes.add(numeric_image_fingerprint(image))
    seen=set(); seen_groups=set(); results=[]
    for c in candidates:
        if set(c)!={"case","group","image","predictions","roi"}: raise ValueError("explicit unlabeled pool entry required")
        case,group=c["case"],c["group"]; im=c["image"]; roi=c["roi"]
        if not all(isinstance(x,str) and x for x in (case,group)) or case in known_ids|seen or group in known_groups|seen_groups:
            raise ValueError("pool/known split overlap or duplicate group")
        seen.add(case); seen_groups.add(group)
        key=numeric_image_fingerprint(im)
        if key in known_hashes: raise ValueError("duplicate pool or held-out image")
        known_hashes.add(key)
        if roi.kind!="mask" or roi.shape!=im.shape or not roi.spatial.same(im.spatial) or roi.data.sum()<roi_min_voxels:
            raise ValueError("explicit adequate aligned review ROI required")
        pred=[aligned(im,p) for p in c["predictions"]]
        if len(pred)<2 or any(not set(map(int,np.unique(p.data)))<={0,*ids} for p in pred):
            raise ValueError("two or more mapped predictions required")
        mask=roi.data.astype(bool); best=np.zeros(int(mask.sum()),np.int32); entropy=np.zeros(len(best),float)
        roi_predictions=[p.data[mask] for p in pred]
        for k in (0,*ids):
            count=sum((a==k).astype(np.int32) for a in roi_predictions)
            best=np.maximum(best,count); frac=count/len(pred); positive=frac>0
            entropy[positive]-=frac[positive]*np.log(frac[positive])
        disagreement=1-best/len(pred)
        results.append({"case":case,"group":group,"image_sha256":fingerprint(im),"roi_sha256":fingerprint(roi),
            "prediction_sha256":[fingerprint(p) for p in pred],"mean_vote_disagreement":float(disagreement.mean()),
            "mean_normalized_entropy":float(entropy.mean()/np.log(len(ids)+1))})
    results.sort(key=lambda r:(-r["mean_vote_disagreement"],-r["mean_normalized_entropy"],r["case"]))
    return {"selected":results[:budget],"pool_size":len(results),"scope":"unlabeled development pool prioritization, not error ground truth"}
