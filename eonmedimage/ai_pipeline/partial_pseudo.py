"""Partial-label-aware teacher/student pseudo-supervision for aligned 3D patches."""
import math


def pseudo_loss(student_logits, teacher_logits, target, exhaustive, *, thresholds,
                min_margin, consistency_weight, dice_weight=1., thin_weight=2.):
    """Only pseudo-label unknown foreground on zero-labelled voxels.

    Exact observed positives, confirmed-negative/exhaustive classes,
    teacher background and ambiguous/low-confidence predictions are
    excluded. Teacher scores are detached and never called calibrated.
    """
    import torch
    import torch.nn.functional as F
    from .partial_training import partial_loss
    if (student_logits.ndim != 5 or student_logits.shape != teacher_logits.shape
            or teacher_logits.device != student_logits.device
            or not teacher_logits.is_floating_point() or not torch.isfinite(teacher_logits).all()
            or not isinstance(thresholds, (list,tuple)) or len(thresholds) != student_logits.shape[1]-1
            or any(type(v) not in (int,float) or not math.isfinite(v) or not .5 < v <= 1 for v in thresholds)
            or any(type(v) not in (int,float) or not math.isfinite(v) for v in (min_margin, consistency_weight))
            or not 0 <= min_margin <= 1 or consistency_weight < 0):
        raise ValueError("aligned logits and explicit conservative class thresholds required")
    classes = student_logits.shape[1]
    supervised = partial_loss(student_logits, target, exhaustive, dice_weight=dice_weight,
                              thin_weight=thin_weight, thin_ids=tuple(k for k in (3,4) if k<classes))
    with torch.no_grad():
        prob = teacher_logits.detach().float().softmax(1)
        top = prob.topk(2,dim=1)
        winner = top.indices[:,0]
        confidence = top.values[:,0]
        margin = confidence-top.values[:,1]
        available = (~exhaustive).gather(1,winner.flatten(1)).reshape_as(winner)
        limits = torch.tensor([1.,*thresholds], device=winner.device, dtype=confidence.dtype)
        eligible = (target==0)&(winner>0)&available
        accepted = eligible&(confidence>=limits[winner])&(margin>=min_margin)&(margin>0)
    per_voxel = F.cross_entropy(student_logits.float(), winner, reduction="none")
    consistency = per_voxel[accepted].mean() if accepted.any() else student_logits.float().sum()*0.
    total = supervised+consistency_weight*consistency
    if not torch.isfinite(total):
        raise ValueError("nonfinite partial pseudo loss")
    return total, {"supervised_loss": float(supervised.detach()),
                   "consistency_loss": float(consistency.detach()),
                   "eligible_voxels": int(eligible.sum()), "accepted_voxels": int(accepted.sum()),
                   "accepted_by_class": {str(k): int((accepted&(winner==k)).sum()) for k in range(1,classes)},
                   "scope": "aligned partial-label training primitive; pseudo-labels not verified annotations"}
