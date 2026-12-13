"""Teacher/student consistency training primitive; no pseudo-label approval."""
import math

def consistency_step(student,teacher,optimizer,labeled_x,labeled_y,unlabeled_weak,unlabeled_strong,
                     *,threshold,weight,ema,classes):
    """Aligned weak/strong views (intensity perturbations only unless mapped).
    The caller must exclude held-out patients from the unlabeled pool.
    Teacher is evaluated without gradients and updated after student step.
    """
    import torch
    import torch.nn.functional as F
    if not all(math.isfinite(v) for v in (threshold,weight,ema)) or not 0.5<threshold<=1 or weight<0 or not 0<=ema<1 or type(classes)is not int or classes<2:
        raise ValueError("explicit confidence, consistency weight and EMA required")
    if student is teacher or unlabeled_weak.shape!=unlabeled_strong.shape or unlabeled_weak.ndim!=5 or labeled_x.ndim!=5 or labeled_y.shape!=(labeled_x.shape[0],*labeled_x.shape[2:]) or labeled_y.dtype!=torch.long:
        raise ValueError("distinct networks and aligned 3D inputs required")
    a=dict(student.named_parameters()); b=dict(teacher.named_parameters())
    ab=dict(student.named_buffers()); bb=dict(teacher.named_buffers())
    if set(a)!=set(b) or set(ab)!=set(bb) or any(a[k].shape!=b[k].shape or a[k].data_ptr()==b[k].data_ptr() for k in a):
        raise ValueError("independent matching teacher network required")
    teacher.eval(); student.train(); optimizer.zero_grad(set_to_none=True)
    def valid(x,y):
        if y.shape!=(x.shape[0],classes,*x.shape[2:]) or not torch.isfinite(y).all(): raise ValueError("invalid logits")
        return y.float()
    with torch.no_grad():
        prob=valid(unlabeled_weak,teacher(unlabeled_weak)).softmax(1)
        confidence,pseudo=prob.max(1); accepted=confidence>=threshold
    supervised=F.cross_entropy(valid(labeled_x,student(labeled_x)),labeled_y)
    unsup=F.cross_entropy(valid(unlabeled_strong,student(unlabeled_strong)),pseudo,reduction="none")
    consistency=unsup[accepted].mean() if accepted.any() else unsup.sum()*0.
    loss=supervised+weight*consistency
    if not torch.isfinite(loss): raise ValueError("nonfinite consistency loss")
    loss.backward()
    if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in student.parameters()): raise ValueError("nonfinite gradient")
    optimizer.step()
    with torch.no_grad():
        for k in a: b[k].mul_(ema).add_(a[k],alpha=1-ema)
        for k in ab: bb[k].copy_(ab[k])
    return {"supervised_loss":float(supervised.detach().cpu()),"consistency_loss":float(consistency.detach().cpu()),
            "accepted_fraction":float(accepted.float().mean().cpu()),"scope":"pseudo-label consistency, not annotation or clinical validation"}
