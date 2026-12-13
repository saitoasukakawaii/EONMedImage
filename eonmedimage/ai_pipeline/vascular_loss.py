"""Differentiable 3D topology-aware research losses, not topology guarantees."""
import math

def soft_skeleton(x,iterations):
    """Soft morphological skeleton on voxel grid (not physical isotropic space)."""
    import torch
    import torch.nn.functional as F
    if type(iterations)is not int or iterations<1 or x.ndim!=5:
        raise ValueError("positive iterations and NCDHW tensor required")
    def erode(y):
        # Pad with background rather than max_pool implicit -infinity.
        return torch.minimum(torch.minimum(
            -F.max_pool3d(-F.pad(y,(0,0,0,0,1,1)),(3,1,1),1),
            -F.max_pool3d(-F.pad(y,(0,0,1,1,0,0)),(1,3,1),1)),
            -F.max_pool3d(-F.pad(y,(1,1,0,0,0,0)),(1,1,3),1))
    def opened(y): return F.max_pool3d(erode(y),3,1,1)
    skel=F.relu(x-opened(x))
    for _ in range(iterations):
        x=erode(x)
        delta=F.relu(x-opened(x))
        skel=skel+F.relu(delta-skel*delta)
    return skel

def vascular_loss(logits,target,*,vessel_ids=(1,2),thin_ids=(),dice_weight=1.,
                  topology_weight=.3,thin_weight=2.,iterations=5):
    """CE + class Dice + soft-clDice + optional thin-class CE weighting.

    Only explicitly labelled thin structures may receive thin weighting.
    Missing reference classes are excluded from Dice/clDice, not treated
    as perfect agreement; CE still penalizes false foreground. Isotropic
    resampling or a separately validated anisotropy policy is required.
    """
    import torch
    import torch.nn.functional as F
    if logits.ndim!=5 or target.shape!=(logits.shape[0],*logits.shape[2:]) or target.dtype!=torch.long or logits.shape[1]<2:
        raise ValueError("multiclass 3D logits and integer targets required")
    if not torch.isfinite(logits).all() or torch.any(target<0) or torch.any(target>=logits.shape[1]):
        raise ValueError("nonfinite logits or invalid target labels")
    if any(not math.isfinite(w) or w<0 for w in (dice_weight,topology_weight,thin_weight)):
        raise ValueError("nonnegative finite loss weights required")
    vessel_ids,thin_ids=tuple(vessel_ids),tuple(thin_ids)
    for seq in (vessel_ids,thin_ids):
        if len(set(seq))!=len(seq) or any(type(k)is not int or not 0<k<logits.shape[1] for k in seq):
            raise ValueError("explicit valid foreground class IDs required")
    ce=F.cross_entropy(logits,target,reduction="none")
    weights=torch.ones_like(ce)
    for k in thin_ids: weights=weights+thin_weight*(target==k)
    total=(ce*weights).sum()/weights.sum()
    pred=logits.softmax(1)
    truth=F.one_hot(target,num_classes=logits.shape[1]).movedim(-1,1).to(pred.dtype)
    eps=1e-6; d=[]; t=[]
    for k in range(1,logits.shape[1]):
        a,b=pred[:,k:k+1],truth[:,k:k+1]
        present=b.flatten(1).sum(1)>0
        if not present.any(): continue
        a,b=a[present],b[present]
        d.append((1-(2*(a*b).flatten(1).sum(1)+eps)/(a.flatten(1).sum(1)+b.flatten(1).sum(1)+eps)).mean())
        if topology_weight and k in vessel_ids:
            sa,sb=soft_skeleton(a,iterations),soft_skeleton(b,iterations)
            # Standard soft-clDice, per sample. Empty soft skeletons are
            # not evidence of preserved connectivity.
            prec=(sa*b).flatten(1).sum(1)/(sa.flatten(1).sum(1)+eps)
            sens=(sb*a).flatten(1).sum(1)/(sb.flatten(1).sum(1)+eps)
            t.append((1-2*prec*sens/(prec+sens+eps)).mean())
    if d: total=total+dice_weight*torch.stack(d).mean()
    if t: total=total+topology_weight*torch.stack(t).mean()
    return total
