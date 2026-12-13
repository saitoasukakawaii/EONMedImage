"""Explicit local supervised baseline; not a pretrained model or automatic clinical training."""
from pathlib import Path
import os
import tempfile
import numpy as np
from .contracts import aligned, fingerprint, resolve_device
from ..exchange.bundle import digest

def fit_supervised(model,train,validation,destination,*,classes,epochs,learning_rate,mean,std,device="cpu",seed=0,loss_fn=None):
    """Train a caller-supplied trusted torch module on same-grid 3D patches.

    Inputs are preselected (ImageVolume, label ImageVolume) pairs, with
    contiguous class IDs 0..classes-1. No patient-level split can be inferred.
    The operator must independently establish patient-level separation.
    """
    import torch
    train=list(train); validation=list(validation)
    if not train or not validation or type(classes)is not int or classes<2 or type(epochs)is not int or epochs<1 or not np.isfinite([learning_rate,mean,std]).all() or learning_rate<=0 or std<=0:
        raise ValueError("explicit nonempty splits, classes and training parameters required")
    hashes=[]
    for split in (train,validation):
        ids=[]
        for image,labels in split:
            if image.kind!="intensity": raise ValueError("intensity required")
            labels=aligned(image,labels)
            if labels.data.max()>=classes: raise ValueError("out-of-range class")
            ids.append(fingerprint(image))
        if len(set(ids))!=len(ids): raise ValueError("duplicate image in split")
        hashes.append(ids)
    if set(hashes[0])&set(hashes[1]): raise ValueError("train/validation image leakage")
    device=resolve_device(device)
    dest=Path(destination).absolute()
    if dest.exists() or dest.is_symlink(): raise FileExistsError(dest)
    dest.parent.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed)
    model=model.to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=learning_rate)
    if loss_fn is not None and not callable(loss_fn): raise ValueError("loss_fn must be callable")
    criterion=torch.nn.CrossEntropyLoss() if loss_fn is None else loss_fn
    def loss(pair):
        image,labels=pair
        x=torch.from_numpy(((image.data.astype(np.float32)-mean)/std)[None,None]).to(device)
        y=torch.from_numpy(labels.data.astype(np.int64)[None]).to(device)
        logits=model(x)
        if not isinstance(logits,torch.Tensor) or tuple(logits.shape)!=(1,classes,*image.shape) or not torch.isfinite(logits).all():
            raise ValueError("invalid training logits")
        value=criterion(logits,y)
        if not isinstance(value,torch.Tensor) or value.ndim!=0 or not torch.isfinite(value): raise ValueError("expected finite scalar training loss")
        return value
    history=[]; best=float("inf"); state=None
    for epoch in range(epochs):
        model.train(); tr=[]
        for pair in train:
            opt.zero_grad(set_to_none=True)
            l=loss(pair)
            if not torch.isfinite(l): raise ValueError("nonfinite training loss")
            l.backward(); opt.step(); tr.append(float(l.detach()))
        model.eval()
        with torch.inference_mode(): va=[float(loss(pair)) for pair in validation]
        v=float(np.mean(va))
        if not np.isfinite(v): raise ValueError("nonfinite validation loss")
        history.append({"epoch":epoch+1,"train_loss":float(np.mean(tr)),"validation_loss":v})
        if v<best:
            best=v; state={k:t.detach().cpu().clone() for k,t in model.state_dict().items()}
    fd,tmp=tempfile.mkstemp(prefix=".eon-ai-",dir=dest.parent); os.close(fd)
    try:
        with open(tmp,"wb") as stream:
            torch.save(state,stream)
            stream.flush()
            os.fsync(stream.fileno())
        if dest.exists() or dest.is_symlink(): raise FileExistsError(dest)
        os.replace(tmp,dest)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)
    return {"checkpoint_sha256":digest(dest),"history":history,"best_validation_loss":best,
            "train_image_sha256":hashes[0],"validation_image_sha256":hashes[1],"seed":seed,
            "scope":"exact-image split check only; patient-level disjointness and external validation required"}
