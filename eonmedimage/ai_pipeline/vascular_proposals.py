"""Review-only proposals from explicit anatomical constraints.

Never label a gap as a clinical flap/tear automatically. The output is a
candidate mask or an edit proposal; preserve original segmentation evidence.
"""
import numpy as np
from scipy import ndimage as ndi
from ..vascular.paths import VesselPath
from ..vascular.tear_candidates import contact_candidates
from .contracts import fingerprint

def _check(labels,envelope,tl_id,fl_id,max_voxels):
    if labels.kind!="label" or envelope.kind!="mask" or labels.shape!=envelope.shape or not labels.spatial.same(envelope.spatial):
        raise ValueError("aligned label map and reviewed envelope required")
    if type(max_voxels)is not int or max_voxels<1 or labels.data.size>max_voxels:
        raise ValueError("proposal ROI exceeds voxel budget")
    if any(type(i)is not int or i<=0 for i in (tl_id,fl_id)) or tl_id==fl_id:
        raise ValueError("explicit distinct TL and FL IDs required")
    tl=labels.data==tl_id; fl=labels.data==fl_id
    if not tl.any() or not fl.any() or np.any((tl|fl)&~envelope.data.astype(bool)):
        raise ValueError("nonempty lumina must be inside the reviewed envelope")
    return tl,fl

def thin_flap_candidates(labels,envelope,*,tl_id=1,fl_id=2,max_gap_mm,balance_mm,max_voxels=8_000_000):
    """Find currently unlabelled voxels close to both lumina in physical mm.

    Distances are voxel-center distances; this is not histological thickness.
    Known labels are never changed. A separate reviewed envelope is required.
    """
    tl,fl=_check(labels,envelope,tl_id,fl_id,max_voxels)
    if not np.isfinite([max_gap_mm,balance_mm]).all() or max_gap_mm<=0 or balance_mm<0:
        raise ValueError("positive gap and nonnegative balance thresholds required")
    d1=ndi.distance_transform_edt(~tl,sampling=labels.spatial.spacing)
    d2=ndi.distance_transform_edt(~fl,sampling=labels.spatial.spacing)
    mask=(labels.data==0)&envelope.data.astype(bool)&(d1+d2<=max_gap_mm)&(abs(d1-d2)<=balance_mm)
    return labels.with_data(mask,"mask"),{
        "scope":"UNREVIEWED_THIN_GAP_NOT_PROVEN_FLAP","voxel_count":int(mask.sum()),
        "source_sha256":fingerprint(labels),"envelope_sha256":fingerprint(envelope),
        "max_gap_mm":max_gap_mm,"balance_mm":balance_mm}

def tear_proposals(labels,envelope,*,tl_id=1,fl_id=2,path=None,max_voxels=8_000_000):
    """Reuse direct-contact patch topology with explicit lumen semantics."""
    tl,fl=_check(labels,envelope,tl_id,fl_id,max_voxels)
    result=contact_candidates(labels.with_data(tl,"mask"),labels.with_data(fl,"mask"),
                              path=path,max_voxels=max_voxels)
    result["source_sha256"]=fingerprint(labels)
    return result

def _project(points,path):
    """Exact point-to-polyline projection; bounded by caller's chunk size."""
    best=np.full(len(points),np.inf); arc=np.zeros(len(points))
    radius=np.zeros(len(points)); s=path.arc_length
    for i,(a,b) in enumerate(zip(path.points[:-1],path.points[1:])):
        v=b-a; frac=np.clip(((points-a)@v)/float(v@v),0,1)
        distance=np.linalg.norm(points-(a+frac[:,None]*v),axis=1)
        take=distance<best
        best[take]=distance[take]; arc[take]=s[i]+frac[take]*(s[i+1]-s[i])
        radius[take]=path.radii[i]+frac[take]*(path.radii[i+1]-path.radii[i])
    return best,arc,radius

def centerline_repair(labels,envelope,paths,*,tl_id=1,fl_id=2,margin=0.2,
                      support_mm=3.,radius_factor=1.,max_voxels=2_000_000,max_work=100_000_000):
    """Propose assignment only to unknown voxels near reviewed lumen paths.

    A path's radius is an explicit input; local arclength support must exist
    in the original same-class segmentation. Competing near-ties abstain.
    """
    tl,fl=_check(labels,envelope,tl_id,fl_id,max_voxels)
    if set(paths)!={tl_id,fl_id} or any(not isinstance(p,VesselPath) or p.radii is None for p in paths.values()):
        raise ValueError("reviewed TL and FL centerlines with radii required")
    if not np.isfinite([margin,support_mm,radius_factor]).all() or not 0<=margin<1 or support_mm<=0 or not 0<radius_factor<=1:
        raise ValueError("invalid repair policy")
    unknown=np.argwhere((labels.data==0)&envelope.data.astype(bool))
    if type(max_work)is not int or max_work<1 or (len(unknown)+int(tl.sum())+int(fl.sum()))*sum(len(p.points) for p in paths.values())>max_work:
        raise ValueError("centerline projection exceeds work budget; crop ROI")
    scores=[]
    for k,mask in ((tl_id,tl),(fl_id,fl)):
        p=paths[k]
        if np.any(p.radii<=0): raise ValueError("invalid reviewed radii")
        known=np.argwhere(mask)
        chunks=[]
        for start in range(0,len(known),16384):
            d,s,r=_project(labels.spatial.world(known[start:start+16384]),p)
            chunks.append(s[d<=r*radius_factor])
        support=np.sort(np.concatenate(chunks))
        score=np.full(len(unknown),np.inf)
        for start in range(0,len(unknown),16384):
            stop=min(start+16384,len(unknown))
            d,s,r=_project(labels.spatial.world(unknown[start:stop]),p)
            if len(support):
                ix=np.searchsorted(support,s)
                nearest=np.minimum(abs(s-support[np.clip(ix,0,len(support)-1)]),
                                   abs(s-support[np.clip(ix-1,0,len(support)-1)]))
                valid=(d<=r*radius_factor)&(nearest<=support_mm)
                score[start:stop]=np.where(valid,d/r,np.inf)
        scores.append(score)
    a,b=scores; choice=np.zeros(len(unknown),np.uint32)
    only_a=np.isfinite(a)&~np.isfinite(b); only_b=np.isfinite(b)&~np.isfinite(a)
    both=np.isfinite(a)&np.isfinite(b)
    choice[only_a]=tl_id; choice[only_b]=fl_id
    idx=np.flatnonzero(both)
    choice[idx[a[idx]+margin<b[idx]]]=tl_id
    choice[idx[b[idx]+margin<a[idx]]]=fl_id
    proposal=np.zeros(labels.shape,np.uint32)
    proposal[tuple(unknown.T)]=choice
    return labels.with_data(proposal,"label"),{"scope":"UNREVIEWED_ADDITION_PROPOSAL_ONLY",
        "source_sha256":fingerprint(labels),"envelope_sha256":fingerprint(envelope),
        "proposed":{str(k):int(np.count_nonzero(choice==k)) for k in (tl_id,fl_id)},
        "abstained":int(np.count_nonzero(choice==0))}
