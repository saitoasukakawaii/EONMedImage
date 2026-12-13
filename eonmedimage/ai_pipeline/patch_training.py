"""Bounded, epoch-resumable local patch training (research only).

Checkpoint identity binds the data manifest, exact code, model configuration,
device and runtime. Validation patches are fixed; held-out inference is separate.
"""
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import numpy as np
from ..exchange.bundle import digest,dump_json
from .contracts import resolve_device
from .dataset import load_manifest

def _model(spec):
    import torch
    from .multiscale import VascularMultiScaleNet
    if set(spec)-{"kind","classes","channels","dilations","thin_head","depth"}:
        raise ValueError("unknown architecture fields")
    kind=spec["kind"]; classes=spec["classes"]; channels=spec.get("channels",16)
    if type(classes)is not int or classes<2 or type(channels)is not int or channels<4:
        raise ValueError("invalid class/channel count")
    if kind=="baseline":
        if set(spec)-{"kind","classes","channels"}: raise ValueError("baseline model fields")
        return torch.nn.Sequential(torch.nn.Conv3d(1,channels,3,padding=1),torch.nn.GroupNorm(1,channels),
                                   torch.nn.GELU(),torch.nn.Conv3d(channels,classes,1))
    if kind=="unet":
        if set(spec)-{"kind","classes","channels","depth"}: raise ValueError("unknown U-Net fields")
        from .unet import PatchUNet3D
        return PatchUNet3D(classes,channels=channels,depth=spec.get("depth",2))
    if kind=="multiscale":
        if "depth" in spec: raise ValueError("depth is only supported for U-Net")
        return VascularMultiScaleNet(classes,channels=channels,dilations=tuple(spec.get("dilations",(1,2,4))),
                                     thin_head=spec.get("thin_head",False))
    raise ValueError("unsupported architecture")

def _code_identity():
    root=Path(__file__).parent
    return {k:digest(root/k) for k in ("patch_training.py","multiscale.py","vascular_loss.py","dataset.py","contracts.py","annotations.py","volume_cache.py","unet.py")}

def _validate(policy,model):
    required={"patch_size","patches_per_case","epochs","learning_rate","mean","std","seed","foreground_fraction","loss","amp"}
    if not isinstance(policy,dict) or not required<=set(policy) or set(policy)-required-{"foreground_sampling"}:
        raise ValueError("explicit complete patch training policy required")
    if policy.get("foreground_sampling","voxel") not in ("voxel","class"):
        raise ValueError("foreground_sampling must be voxel or class")
    patch=policy["patch_size"]
    if not isinstance(patch,list) or len(patch)!=3 or any(type(n)is not int or n<2 for n in patch) or np.prod(patch,dtype=np.int64)>16_000_000:
        raise ValueError("invalid patch size or exceeds patch budget")
    if any(type(policy[k])is not int or policy[k]<1 for k in ("patches_per_case","epochs")) or type(policy["seed"])is not int or not 0<=policy["seed"]<2**32:
        raise ValueError("invalid epoch/patch/seed count")
    if not np.isfinite([policy[k] for k in ("learning_rate","mean","std","foreground_fraction")]).all() or policy["learning_rate"]<=0 or policy["std"]<=0 or not 0<=policy["foreground_fraction"]<=1 or type(policy["amp"])is not bool:
        raise ValueError("invalid preprocessing or optimization policy")
    loss=policy["loss"]
    if not isinstance(loss,dict) or loss.get("kind") not in ("ce","vascular"):
        raise ValueError("explicit loss required")
    if loss["kind"]=="ce" and set(loss)!={"kind"}: raise ValueError("unexpected CE parameters")
    if set(loss)-{"kind","vessel_ids","thin_ids","dice_weight","topology_weight","thin_weight","iterations"}:
        raise ValueError("unexpected loss parameters")
    for k in ("vessel_ids","thin_ids"):
        if k in loss and (not isinstance(loss[k],list) or len(set(loss[k]))!=len(loss[k]) or any(type(i)is not int or not 0<i<model["classes"] for i in loss[k])):
            raise ValueError("loss IDs must be explicit valid foreground classes")
    if loss["kind"]=="vascular":
        if model["classes"]==2 and "vessel_ids" not in loss: raise ValueError("binary vascular loss requires explicit vessel_ids")
        for k,default in (("dice_weight",1.),("topology_weight",.3),("thin_weight",2.)):
            v=loss.get(k,default)
            if not np.isfinite(v) or v<0: raise ValueError("invalid loss weights")
        n=loss.get("iterations",5)
        if type(n)is not int or n<1: raise ValueError("invalid skeleton iterations")

def _patches(image,labels,policy,rng,*,validation):
    shape=np.asarray(image.shape); size=np.asarray(policy["patch_size"])
    if np.any(size>shape): raise ValueError("case is smaller than requested patch; explicitly preprocess")
    # For topology loss, near-isotropic physical spacing is required.
    if policy["loss"]["kind"]=="vascular" and policy["loss"].get("topology_weight",.3)>0:
        spacing=image.spatial.spacing
        if max(spacing)/min(spacing)>1.2: raise ValueError("topology loss requires near-isotropic training patches")
    foreground=None; classes=None
    if not validation and policy["foreground_fraction"]>0:
        if policy.get("foreground_sampling","voxel")=="class":
            classes=[int(k) for k in np.unique(labels.data) if k>0]
        else: foreground=np.flatnonzero(labels.data)
    for _ in range(policy["patches_per_case"]):
        available=(classes is not None and len(classes)>0) or (foreground is not None and len(foreground)>0)
        if available and rng.random()<policy["foreground_fraction"]:
            if classes is not None:
                selected=int(rng.choice(classes)); candidates=np.flatnonzero(labels.data==selected)
            else: candidates=foreground
            center=np.array(np.unravel_index(int(rng.choice(candidates)),image.shape))
            start=np.clip(center-size//2,0,shape-size)
        else:
            start=np.array([rng.integers(0,n-m+1) for n,m in zip(shape,size)])
        sl=tuple(slice(int(a),int(a+b)) for a,b in zip(start,size))
        x=(image.data[sl].astype(np.float32)-policy["mean"])/policy["std"]
        y=labels.data[sl].astype(np.int64)
        yield np.ascontiguousarray(x[None,None]),np.ascontiguousarray(y[None])

def _read_epochs(root,contract,torch):
    epochs=[]
    for p in root.iterdir():
        if p.name.startswith("epoch-"):
            if not re.fullmatch(r"epoch-[0-9]{6}",p.name) or not p.is_dir() or p.is_symlink():
                raise ValueError("invalid checkpoint directory")
            epochs.append(p)
    epochs.sort()
    history=[]; latest=None
    for i,p in enumerate(epochs,1):
        if p.name!=f"epoch-{i:06d}" or set(x.name for x in p.iterdir())!={"checkpoint.pt","receipt.json"} or any(x.is_symlink() for x in p.iterdir()):
            raise ValueError("incomplete or discontinuous checkpoint chain")
        r=json.loads((p/"receipt.json").read_text())
        if r.get("epoch")!=i or r.get("contract_sha256")!=contract or r.get("checkpoint_sha256")!=digest(p/"checkpoint.pt") or r.get("parent_receipt_sha256")!=(digest(epochs[i-2]/"receipt.json") if i>1 else None):
            raise ValueError("checkpoint receipt mismatch")
        if not np.isfinite([r["train_loss"],r["validation_loss"]]).all(): raise ValueError("invalid loss receipt")
        history.append({"epoch":i,"train_loss":r["train_loss"],"validation_loss":r["validation_loss"]})
    if epochs:
        latest=torch.load(epochs[-1]/"checkpoint.pt",map_location="cpu",weights_only=True)
        if latest["epoch"]!=len(epochs) or latest["contract_sha256"]!=contract or latest["history"]!=history:
            raise ValueError("checkpoint contents do not match history")
    return epochs,history,latest

def train_patches(manifest,configuration,destination,*,device="cpu",resume=False,max_epochs_this_run=None):
    import torch
    from .vascular_loss import vascular_loss
    doc=json.loads(Path(configuration).read_text(encoding="utf-8"))
    if not {"model","policy"}<=set(doc) or set(doc)-{"model","policy","annotation_spec","cache_dir","development_only"}: raise ValueError("model and policy required")
    development_only=doc.get("development_only",False)
    if type(development_only)is not bool: raise ValueError("development_only must be boolean")
    model_spec,policy=doc["model"],doc["policy"]
    if not isinstance(model_spec,dict) or "classes" not in model_spec: raise ValueError("explicit model specification required")
    _validate(policy,model_spec)
    device=resolve_device(device)
    if policy["amp"] and not device.startswith("cuda:"): raise ValueError("AMP policy requires CUDA; no fallback")
    if max_epochs_this_run is not None and (type(max_epochs_this_run)is not int or max_epochs_this_run<1):
        raise ValueError("positive bounded epoch count required")
    annotation_hash=None
    if policy["loss"].get("thin_ids"):
        from .annotations import audit_annotation_coverage
        if "annotation_spec" not in doc: raise ValueError("thin supervision requires exhaustive reviewed annotations")
        annotation=Path(doc["annotation_spec"]).resolve(strict=True)
        coverage=audit_annotation_coverage(manifest,annotation,thin_ids=policy["loss"]["thin_ids"])
        if not coverage["passed"]: raise ValueError("insufficient thin structure annotation coverage")
        annotation_hash=digest(annotation)
    cached={}; inventories={}; cache_hash=None
    cases=load_manifest(manifest,verify="cache_dir" not in doc)
    if "cache_dir" in doc:
        if policy.get("foreground_sampling","voxel")!="voxel":
            raise ValueError("class-balanced sampling is not yet supported by the mmap trainer; use uncached development data")
        from .volume_cache import CachedCase
        cache_root=Path(doc["cache_dir"]).resolve(strict=True)
        cache_hash=digest(cache_root/"manifest.json")
        hashes=set()
        for c in cases:
            item=CachedCase(cache_root,manifest,c.id)
            if item.numeric_sha256 in hashes: raise ValueError("duplicate cached case")
            hashes.add(item.numeric_sha256)
            if c.split!="test":
                cached[c.id]=item; inventories[c.id]=item.label_inventory()
    train=[c for c in cases if c.split=="train"]; val=[c for c in cases if c.split=="validation"]
    has_test=any(c.split=="test" for c in cases)
    if not train or not val or (has_test if development_only else not has_test):
        raise ValueError("development-only mode requires train/validation only; default mode also requires test groups")
    # Every requested foreground class must be present in training data; no fake thin supervision.
    present=set()
    for c in train:
        if c.id in cached: present|=inventories[c.id][0]
        else:
            im,ref=c.load(); present|=set(map(int,np.unique(ref.data)))
    if not set(range(1,model_spec["classes"]))<=present or not present<=set(range(model_spec["classes"])):
        raise ValueError("training label coverage or vocabulary mismatch")
    root=Path(destination).absolute()
    contract={"schema":"eonmedimage.ai.patch-training.v1","dataset_sha256":digest(manifest),
        "configuration":doc,"annotation_sha256":annotation_hash,"cache_sha256":cache_hash,"code":_code_identity(),"device":device,"torch":str(torch.__version__),
        "numpy":np.__version__,"cuda_build":torch.version.cuda,
        "device_name":torch.cuda.get_device_name(device) if device.startswith("cuda:") else "CPU"}
    if root.is_symlink(): raise ValueError("symlink training directory")
    if root.exists():
        if not resume or any(p.is_symlink() for p in root.iterdir()) or json.loads((root/"contract.json").read_text())!=contract:
            raise ValueError("training contract changed; use new output or explicit resume")
    else:
        root.mkdir(parents=True); dump_json(root/"contract.json",contract)
    contract_hash=digest(root/"contract.json")
    lock=root/"RUNNING.lock"
    # Exclusive lock survives a killed process. Operator must establish no live
    # job before explicitly removing a stale lock; never steal it automatically.
    with lock.open("x") as stream: stream.write(str(os.getpid())+"\n")
    old_det=torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(policy["seed"])
        model=_model(model_spec).to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=policy["learning_rate"])
        scaler=torch.amp.GradScaler("cuda",enabled=policy["amp"]) if hasattr(torch.amp,"GradScaler") else torch.cuda.amp.GradScaler(enabled=policy["amp"])
        epochs,history,saved=_read_epochs(root,contract_hash,torch)
        best=float("inf"); best_state=None
        if saved:
            model.load_state_dict(saved["model"]); opt.load_state_dict(saved["optimizer"])
            scaler.load_state_dict(saved["scaler"])
            best=saved["best_validation_loss"]; best_state=saved["best_model"]
        def run_split(split,epoch,training):
            model.train(training); losses=[]
            # fixed validation patches; exact epoch seed for training replay.
            rng=np.random.default_rng(np.random.SeedSequence([policy["seed"],epoch if training else 0,int(training)]))
            indices=rng.permutation(len(split)) if training else range(len(split))
            for idx in indices:
                case=split[int(idx)]
                if case.id in cached:
                    if max(inventories[case.id][0])>=model_spec["classes"]: raise ValueError("out-of-range cached label")
                    patches=cached[case.id].patches(policy,rng,validation=not training,inventory=inventories[case.id])
                else:
                    image,labels=case.load()
                    if int(labels.data.max())>=model_spec["classes"]: raise ValueError("out-of-range reference label")
                    patches=_patches(image,labels,policy,rng,validation=not training)
                for x,y in patches:
                    x=torch.from_numpy(x).to(device); y=torch.from_numpy(y).to(device)
                    if training: opt.zero_grad(set_to_none=True)
                    with torch.set_grad_enabled(training):
                        with torch.autocast(device_type="cuda" if device.startswith("cuda:") else "cpu",enabled=policy["amp"]):
                            logits=model(x)
                        if tuple(logits.shape)!=(1,model_spec["classes"],*policy["patch_size"]) or not torch.isfinite(logits).all():
                            raise ValueError("invalid patch logits")
                        lp=policy["loss"]; loss=torch.nn.functional.cross_entropy(logits.float(),y) if lp["kind"]=="ce" else vascular_loss(logits.float(),y,**{k:v for k,v in lp.items() if k!="kind"})
                        if not torch.isfinite(loss): raise ValueError("nonfinite loss")
                        if training:
                            scaler.scale(loss).backward()
                            scaler.unscale_(opt)
                            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                                raise ValueError("nonfinite gradients; investigate AMP scale")
                            scaler.step(opt); scaler.update()
                    losses.append(float(loss.detach().cpu()))
            return float(np.mean(losses))
        end=policy["epochs"] if max_epochs_this_run is None else min(policy["epochs"],len(epochs)+max_epochs_this_run)
        if len(epochs)>policy["epochs"]: raise ValueError("checkpoint beyond requested epochs")
        for epoch in range(len(epochs)+1,end+1):
            torch.manual_seed((policy["seed"]+epoch)%2**32)
            if device.startswith("cuda:"): torch.cuda.manual_seed_all((policy["seed"]+epoch)%2**32)
            tr=run_split(train,epoch,True); va=run_split(val,epoch,False)
            row={"epoch":epoch,"train_loss":tr,"validation_loss":va}; history.append(row)
            if va<best:
                best=va; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            stage=Path(tempfile.mkdtemp(prefix=".epoch-",dir=root))
            try:
                with (stage/"checkpoint.pt").open("xb") as f:
                    torch.save({"epoch":epoch,"contract_sha256":contract_hash,"model":model.state_dict(),"optimizer":opt.state_dict(),
                        "scaler":scaler.state_dict(),"history":history,"best_validation_loss":best,"best_model":best_state},f)
                    f.flush(); os.fsync(f.fileno())
                dump_json(stage/"receipt.json",{**row,"contract_sha256":contract_hash,"checkpoint_sha256":digest(stage/"checkpoint.pt"),
                    "parent_receipt_sha256":digest(epochs[-1]/"receipt.json") if epochs else None})
                dest=root/f"epoch-{epoch:06d}"
                if dest.exists() or dest.is_symlink(): raise FileExistsError(dest)
                os.rename(stage,dest); epochs.append(dest)
            finally:
                if stage.exists(): shutil.rmtree(stage)
        summary={"state":"TRAINED_NOT_HELD_OUT_QUALIFIED" if len(epochs)==policy["epochs"] else "CHECKPOINTED",
            "completed_epochs":len(epochs),"target_epochs":policy["epochs"],"best_validation_loss":best,
            "contract_sha256":contract_hash,"last_receipt_sha256":digest(epochs[-1]/"receipt.json"),
            "history":history,"scope":"fixed validation patches; not held-out whole-volume accuracy"}
        tmp=root/".summary.tmp"
        if tmp.is_symlink(): raise ValueError("unsafe summary")
        dump_json(tmp,summary); tmp.replace(root/"summary.json")
        return summary
    finally:
        torch.use_deterministic_algorithms(old_det)
        lock.unlink(missing_ok=True)

def export_patch_model(training_dir,destination):
    """Export a trusted best-model TorchScript for existing MONAI inference."""
    import torch
    root=Path(training_dir)
    if root.is_symlink() or (root/"RUNNING.lock").exists(): raise ValueError("training run is active or unsafe")
    contract=json.loads((root/"contract.json").read_text())
    if contract["code"]!=_code_identity(): raise ValueError("training implementation changed")
    epochs,_,state=_read_epochs(root,digest(root/"contract.json"),torch)
    if not state or len(epochs)!=contract["configuration"]["policy"]["epochs"]: raise ValueError("training not complete")
    model=_model(contract["configuration"]["model"]); model.load_state_dict(state["best_model"]); model.eval()
    shape=contract["configuration"]["policy"]["patch_size"]
    with torch.inference_mode(): traced=torch.jit.trace(model,torch.zeros(1,1,*shape))
    dst=Path(destination).absolute()
    if dst.exists() or dst.is_symlink(): raise FileExistsError(dst)
    dst.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".eon-model-",dir=dst.parent) as d:
        tmp=Path(d)/"model.pt"
        with tmp.open("xb") as stream: torch.jit.save(traced,stream)
        if dst.exists() or dst.is_symlink(): raise FileExistsError(dst)
        os.rename(tmp,dst)
    return {"model_sha256":digest(dst),"training_contract_sha256":digest(root/"contract.json"),
            "best_validation_loss":state["best_validation_loss"],"scope":"local model, not held-out qualified"}
