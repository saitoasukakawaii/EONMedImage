"""Model-independent label auditing and explicit, fingerprint-bound review."""
import math
import numpy as np
from scipy import ndimage as ndi
from ..validation import segmentation_metrics
from .contracts import aligned, fingerprint

def audit(reference, prediction, spec, *, ground_truth=None, min_dice=None, max_components=None):
    pred = aligned(reference,prediction)
    observed = set(map(int,np.unique(pred.data))) - {0}
    unknown = sorted(observed-set(spec.labels))
    missing = sorted(set(spec.required)-observed)
    if min_dice is not None and (ground_truth is None or not 0 <= min_dice <= 1):
        raise ValueError("Dice gate requires ground truth and a threshold in [0,1]")
    if max_components is not None:
        if not set(max_components) <= set(spec.labels) or any(type(v) is not int or v<1 for v in max_components.values()):
            raise ValueError("invalid component limits")
    gt = aligned(reference,ground_truth) if ground_truth is not None else None
    if gt is not None and not set(map(int,np.unique(gt.data))) <= {0,*spec.labels}:
        raise ValueError("unknown ground truth labels")
    issues = []
    if unknown: issues.append("unknown_labels")
    if missing: issues.append("missing_required_labels")
    if not observed: issues.append("empty_foreground")
    metrics = {}
    voxel = float(np.prod(reference.spatial.spacing))
    for label in spec.labels:
        a = pred.data == label
        components = int(ndi.label(a,ndi.generate_binary_structure(3,1))[1])
        m = {"voxels":int(a.sum()),"volume_mm3":float(a.sum()*voxel),"components":components}
        if max_components and label in max_components and components > max_components[label]:
            issues.append(f"components:{label}")
        if gt is not None:
            b = gt.data == label
            if a.any() and b.any():
                m.update(segmentation_metrics(pred.with_data(a,"mask"),gt.with_data(b,"mask")))
            elif a.any() or b.any():
                m.update({"dice":0.0,"iou":0.0,"hd95_mm":None,"assd_mm":None})
            else:
                m.update({"dice":None,"iou":None,"hd95_mm":None,"assd_mm":None})
            if min_dice is not None and (m["dice"] is None and label in spec.required or m["dice"] is not None and m["dice"] < min_dice):
                issues.append(f"dice:{label}")
        metrics[str(label)] = m
    return {"schema":"eonmedimage.ai.audit.v1","passed":not issues,"issues":issues,
            "input_sha256":fingerprint(reference),"prediction_sha256":fingerprint(pred),
            "ground_truth_sha256":fingerprint(gt) if gt is not None else None,
            "unknown_labels":unknown,"missing_required_labels":missing,"metrics":metrics,
            "validation_scope":"reference_comparison" if gt is not None else "structural_only",
            "policy":{"min_dice":min_dice,"max_components":{str(k):v for k,v in (max_components or {}).items()}}}

def edit_labels(prediction, edits, allowed):
    """Explicit voxel edits, with stale-label checks and no overlapping edits.

    Each edit is (old_label, new_label, aligned binary mask).
    """
    if prediction.kind != "label":
        raise ValueError("label prediction required")
    allowed = set(allowed)|{0}
    data = prediction.data.astype(np.uint32,copy=True)
    touched = np.zeros(data.shape,bool)
    counts = []
    for old,new,mask in edits:
        if type(old) is not int or type(new) is not int or old not in allowed or new not in allowed or old == new:
            raise ValueError("explicit distinct source and destination labels required")
        if mask.kind!="mask" or mask.shape!=prediction.shape or not mask.spatial.same(prediction.spatial):
            raise ValueError("edit mask grid mismatch")
        m=mask.data.astype(bool)
        if not m.any() or np.any(touched&m) or np.any(data[m]!=old):
            raise ValueError("empty, overlapping or stale edit")
        data[m]=new
        touched |= m
        counts.append({"from":old,"to":new,"voxels":int(m.sum()),"mask_sha256":fingerprint(mask)})
    corrected=prediction.with_data(data,"label")
    return corrected,{"before":fingerprint(prediction),"after":fingerprint(corrected),"edits":counts}

def review(reference,prediction,spec,*,approved,ground_truth=None,min_dice=None,max_components=None):
    """An explicit operator acknowledgement, not a digital signature or clinical approval."""
    if approved is not True:
        raise ValueError("explicit anatomy review required")
    report=audit(reference,prediction,spec,ground_truth=ground_truth,min_dice=min_dice,max_components=max_components)
    if not report["passed"]:
        raise ValueError("segmentation failed engineering gates")
    return {"schema":"eonmedimage.ai.review.v1","approved":True,"model":spec.to_dict(),
            "input_sha256":report["input_sha256"],"prediction_sha256":report["prediction_sha256"],
            "audit":report}

def require_review(reference,prediction,spec,receipt,*,ground_truth=None):
    if not isinstance(receipt,dict) or receipt.get("schema")!="eonmedimage.ai.review.v1" or receipt.get("approved") is not True or receipt.get("model")!=spec.to_dict():
        raise ValueError("matching explicit review required")
    policy=receipt["audit"]["policy"]
    result=audit(reference,prediction,spec,ground_truth=ground_truth,min_dice=policy["min_dice"],
                 max_components={int(k):v for k,v in policy["max_components"].items()})
    if not result["passed"] or result!=receipt["audit"] or receipt.get("input_sha256")!=result["input_sha256"] or receipt.get("prediction_sha256")!=result["prediction_sha256"]:
        raise ValueError("stale or invalid review receipt")
    return result

def compare(reference,predictions,labels):
    """Pairwise metrics across predictions already mapped to the same vocabulary."""
    if len(predictions)<2:
        raise ValueError("at least two predictions required")
    pred=[aligned(reference,p) for p in predictions]
    labels=tuple(labels)
    if not labels or len(set(labels))!=len(labels) or any(type(x)is not int or x<=0 for x in labels):
        raise ValueError("unique positive comparison labels required")
    if any(not set(map(int,np.unique(p.data))) <= {0,*labels} for p in pred):
        raise ValueError("model labels must be harmonized first")
    out=[]
    for i,a in enumerate(pred):
        for j in range(i+1,len(pred)):
            b=pred[j]
            scores={}
            for label in labels:
                x,y=a.data==label,b.data==label
                denom=int(x.sum()+y.sum())
                scores[str(label)]=float(2*np.count_nonzero(x&y)/denom) if denom else None
            out.append({"a":i,"b":j,"dice":scores,"voxel_agreement":float(np.mean(a.data==b.data))})
    return out

def consensus(reference,predictions,labels):
    """Vote only; ties abstain to 0 and require review; entropy is not calibrated."""
    labels=tuple(labels)
    pairs=compare(reference,predictions,labels)
    ids=(0,*labels)
    # Streaming per-class counts avoids storing a class-by-volume probability tensor.
    best=np.zeros(reference.shape,np.int32)
    winner=np.zeros(reference.shape,np.uint32)
    ties=np.zeros(reference.shape,bool)
    entropy=np.zeros(reference.shape,float)
    n=len(predictions)
    for label in ids:
        votes=sum((p.data==label).astype(np.int32) for p in predictions)
        p=votes/n
        positive=p>0
        entropy[positive]-=p[positive]*np.log(p[positive])
        greater=votes>best
        ties=(ties & ~greater)|((votes==best)&(votes>0))
        winner[greater]=label
        best[greater]=votes[greater]
    winner[ties]=0
    return (reference.with_data(winner,"label"),reference.with_data(entropy/math.log(len(ids)),"intensity"),
            reference.with_data(ties,"mask"),{"pairwise":pairs,"tie_voxels":int(ties.sum()),
            "mean_vote_entropy":float(np.mean(entropy/math.log(len(ids)))),"scope":"uncalibrated_model_disagreement"})
