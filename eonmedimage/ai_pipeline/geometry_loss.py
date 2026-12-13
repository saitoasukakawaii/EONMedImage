"""Differentiable physical voxel geometry proxies for exhaustive classes.

This is not a differentiable marching-cubes/mesh or native CFD/FSI objective.
No clinical shape or topology guarantee follows from matched global metrics.
"""
import math


def geometry_terms(logits,target,exhaustive,spacing_mm):
    """Per-class soft volume and internal voxel-face variation discrepancy."""
    import torch
    import torch.nn.functional as F
    if (logits.ndim!=5 or not logits.is_floating_point() or logits.shape[1]<2
            or target.shape!=(logits.shape[0],*logits.shape[2:]) or target.dtype!=torch.long
            or exhaustive.dtype!=torch.bool or exhaustive.shape!=logits.shape[:2]
            or target.device!=logits.device or exhaustive.device!=logits.device
            or not exhaustive[:,0].all() or not torch.isfinite(logits).all()
            or (target<0).any() or (target>=logits.shape[1]).any()):
        raise ValueError("valid aligned multiclass logits and exhaustive flags required")
    p=logits.float().softmax(1)
    spacing=torch.as_tensor(spacing_mm,dtype=p.dtype,device=p.device)
    if (spacing.shape!=(p.shape[0],3) or not torch.isfinite(spacing).all()
            or (spacing<=0).any()):
        raise ValueError("explicit positive physical xyz spacing per sample required")
    vol=spacing.prod(1)
    faces=torch.stack([spacing[:,1]*spacing[:,2],spacing[:,0]*spacing[:,2],
                       spacing[:,0]*spacing[:,1]],1)
    vterms=[]; aterms=[]; n=0
    for k in range(1,p.shape[1]):
        ok=exhaustive[:,k]
        if not ok.any():
            continue
        x=p[ok,k]; y=(target[ok]==k).to(x.dtype)
        unit=vol[ok]; areas=faces[ok]
        vref=y.flatten(1).sum(1)*unit
        vpred=x.flatten(1).sum(1)*unit
        # Internal adjacent voxel faces only; no artificially padded ROI boundary.
        ar=torch.zeros_like(unit); ap=torch.zeros_like(unit)
        for j in range(3):
            ap=ap+x.diff(dim=j+1).abs().flatten(1).sum(1)*areas[:,j]
            ar=ar+y.diff(dim=j+1).abs().flatten(1).sum(1)*areas[:,j]
        dv=(vpred-vref)/torch.maximum(vref,unit)
        da=(ap-ar)/torch.maximum(ar,areas.min(1).values)
        vterms.append(F.smooth_l1_loss(dv,torch.zeros_like(dv),reduction="sum"))
        aterms.append(F.smooth_l1_loss(da,torch.zeros_like(da),reduction="sum"))
        n+=int(ok.sum())
    zero=logits.float().sum()*0.
    volume=sum(vterms,zero)/n if n else zero
    interface=sum(aterms,zero)/n if n else zero
    if not torch.isfinite(volume+interface):
        raise ValueError("nonfinite geometry proxy loss")
    return volume,interface,n


def geometry_partial_loss(logits,target,exhaustive,spacing_mm,*,volume_weight,interface_weight,
                          dice_weight=1.,thin_weight=2.):
    from .partial_training import partial_loss
    if any(type(v) not in (int,float) or not math.isfinite(v) or v<0
           for v in (volume_weight,interface_weight)):
        raise ValueError("explicit nonnegative geometry weights required")
    ce=partial_loss(logits,target,exhaustive,dice_weight=dice_weight,thin_weight=thin_weight,
                    thin_ids=tuple(k for k in (3,4) if k<logits.shape[1]))
    volume,interface,n=geometry_terms(logits,target,exhaustive,spacing_mm)
    total=ce+volume_weight*volume+interface_weight*interface
    return total,{"partial_loss":float(ce.detach()),"volume_proxy_loss":float(volume.detach()),
                  "internal_face_proxy_loss":float(interface.detach()),
                  "exhaustive_sample_class_pairs":n,
                  "scope":"physical voxel proxies only; not reconstructed-surface or solver optimization"}
