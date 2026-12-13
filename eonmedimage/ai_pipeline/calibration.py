"""Calibrate ensemble vote confidence on a separate labelled validation ROI.

This calibrates empirical top-label correctness, not model probabilities
or clinical uncertainty. Restrict ROI explicitly before looking at labels.
"""
import numpy as np
from .contracts import aligned,fingerprint
from .quality import consensus

def vote_confidence(image,predictions,labels):
    labels=tuple(labels); predictions=list(predictions)
    winner,entropy,ties,report=consensus(image,predictions,labels)
    best=np.zeros(image.shape,np.int32)
    for k in (0,*labels):
        votes=sum((p.data==k).astype(np.int32) for p in predictions)
        best=np.maximum(best,votes)
    return winner,image.with_data(np.where(ties.data,0.,best.astype(float)/len(predictions)),"intensity"),ties,report

def _rows(cases):
    """(case_id, group_id, reference, winner, confidence, ROI) tuples."""
    seen=set(); groups=set(); out=[]
    for case,group,ref,pred,conf,roi in cases:
        if not isinstance(case,str) or not case or case in seen or not isinstance(group,str) or not group:
            raise ValueError("unique case and explicit patient group required")
        seen.add(case); groups.add(group)
        if ref.kind!="label" or conf.kind!="intensity" or roi.kind!="mask" or not roi.data.any():
            raise ValueError("label reference, confidence and explicit nonempty ROI required")
        aligned(ref,pred)
        for v in (conf,roi):
            if v.shape!=ref.shape or not v.spatial.same(ref.spatial): raise ValueError("calibration grid mismatch")
        c=conf.data[roi.data.astype(bool)]
        if np.any((c<0)|(c>1)): raise ValueError("confidence outside [0,1]")
        correct=(pred.data==ref.data)[roi.data.astype(bool)]
        out.append((case,c,correct,fingerprint(ref),fingerprint(roi)))
    if not out: raise ValueError("empty calibration cohort")
    return out,groups

def fit_vote_calibration(cases,*,ensemble_id,bins=10,min_bin_voxels=100):
    if not isinstance(ensemble_id,str) or len(ensemble_id)!=64 or any(ch not in "0123456789abcdef" for ch in ensemble_id):
        raise ValueError("explicit ensemble contract SHA256 required")
    if type(bins)is not int or not 2<=bins<=100 or type(min_bin_voxels)is not int or min_bin_voxels<1:
        raise ValueError("valid bin policy required")
    rows,groups=_rows(cases)
    counts=np.zeros(bins,np.int64); successes=np.zeros(bins,np.int64)
    for _,c,y,_,_ in rows:
        y=y[c>0]; c=c[c>0]  # ties are abstentions, not background predictions
        idx=np.minimum((c*bins).astype(int),bins-1)
        counts+=np.bincount(idx,minlength=bins)
        successes+=np.bincount(idx,weights=y.astype(float),minlength=bins).astype(np.int64)
    rates=[float(s/n) if n>=min_bin_voxels else None for s,n in zip(successes,counts)]
    if not any(r is not None for r in rates): raise ValueError("insufficient calibration coverage")
    return {"schema":"eonmedimage.ai.vote-calibration.v1","bins":bins,"min_bin_voxels":min_bin_voxels,
            "counts":counts.tolist(),"rates":rates,"groups":sorted(groups),"ensemble_id":ensemble_id,
            "reference_hashes":[r[3] for r in rows],"scope":"empirical top-label correctness; voxel-weighted; not clinical confidence"}

def evaluate_vote_calibration(cases,calibration,*,ensemble_id):
    rows,groups=_rows(cases)
    if calibration.get("schema")!="eonmedimage.ai.vote-calibration.v1" or calibration.get("ensemble_id")!=ensemble_id or groups&set(calibration["groups"]) or {r[3] for r in rows}&set(calibration["reference_hashes"]):
        raise ValueError("calibration/test leakage or invalid contract")
    bins=calibration["bins"]; rates=calibration["rates"]
    if type(bins)is not int or not 2<=bins<=100 or len(rates)!=bins or any(r is not None and (not np.isfinite(r) or not 0<=r<=1) for r in rates):
        raise ValueError("invalid calibration bins")
    n=0; supported=0; raw=0.; calibrated=0.; raw_all=0.; voted=0
    for _,c,y,_,_ in rows:
        idx=np.minimum((c*bins).astype(int),bins-1)
        p=np.array([np.nan if r is None else r for r in rates])[idx]
        ok=np.isfinite(p)&(c>0); n+=len(c); supported+=int(ok.sum()); voted+=int(np.count_nonzero(c>0))
        raw+=float(np.sum((c[ok]-y[ok])**2)); calibrated+=float(np.sum((p[ok]-y[ok])**2))
        raw_all+=float(np.sum((c[c>0]-y[c>0])**2))
    return {"coverage":supported/n,"supported_voxels":supported,"total_voxels":n,
            "raw_brier_supported":raw/supported if supported else None,
            "calibrated_brier_supported":calibrated/supported if supported else None,
            "raw_brier_nonabstained":raw_all/voted if voted else None,"vote_coverage":voted/n,"scope":"held-out voxel correctness; unsupported bins abstain"}
