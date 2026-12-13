"""Source-supervised, image-only target-domain CORAL development adaptation.

Only an independently pinned, completed HPC source checkpoint is used.
Target cases are development inputs, never a final test cohort. Target
reference labels are neither accepted nor opened by this runner.
"""
import argparse
import json
import math
import os
from pathlib import Path
import re
import tempfile

import numpy as np
import torch

from ..exchange.bundle import digest,dump_json
from ..io.volume import read_volume
from . import partial_hpc as hpc
from . import partial_cache as cache
from .contracts import numeric_image_fingerprint,resolve_device
from .dataset import load_manifest
from .partial_training import DissectionNet,partial_loss

SCHEMA="eonmedimage.ai.coral-adaptation.v1"


def _read(p):
    p=Path(p)
    if p.is_symlink() or not p.is_file():
        raise ValueError("regular local JSON required")
    return json.loads(p.read_text(encoding="utf-8"))


def _features(model,x):
    s=model.encoder["stem"](x)
    return model.encoder["fuse"](torch.cat([s,*[m(s) for m in model.encoder["branches"]]],1))


def coral_loss(a,b,*,max_feature_voxels):
    """Covariance alignment plus mean discrepancy on bounded feature samples."""
    if (a.ndim!=5 or b.ndim!=5 or a.shape[1]!=b.shape[1] or a.device!=b.device
            or type(max_feature_voxels) is not int or max_feature_voxels<2
            or not torch.isfinite(a).all() or not torch.isfinite(b).all()):
        raise ValueError("finite compatible spatial feature maps required")
    def stats(x):
        x=x.float().movedim(1,-1).reshape(-1,x.shape[1])
        n=min(len(x),max_feature_voxels)
        if n<2:
            raise ValueError("at least two feature samples required")
        if len(x)>n:
            ids=torch.linspace(0,len(x)-1,n,device=x.device,dtype=torch.float64).long()
            x=x[ids]
        m=x.mean(0)
        y=x-m
        return m,(y.T@y)/(n-1)
    ma,ca=stats(a); mb,cb=stats(b)
    cov=(ca-cb).square().mean()/4.
    mean=(ma-mb).square().mean()
    return cov,mean


def _target_manifest(path,source_groups,source_images,budget,patch):
    path=Path(path).absolute()
    doc=_read(path)
    if (set(doc)!={"schema","cases"} or doc["schema"]!="eonmedimage.ai.target-images.v1"
            or not isinstance(doc["cases"],list) or not doc["cases"]):
        raise ValueError("explicit image-only target development manifest required")
    cases=[]; ids=set(); seen=set()
    for r in doc["cases"]:
        if (set(r)!={"id","group","image","image_sha256"}
                or any(not isinstance(r[k],str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}",r[k]) for k in ("id","group"))
                or r["id"] in ids or r["group"] in source_groups):
            raise ValueError("target IDs or source/target patient group leakage")
        relative=Path(r["image"])
        p=path.parent/relative
        if (relative.is_absolute() or ".." in relative.parts or not relative.parts
                or any(q.is_symlink() for q in (p,*p.parents) if q!=path.parent)
                or not p.resolve().is_relative_to(path.parent.resolve())
                or digest(p)!=r["image_sha256"]):
            raise ValueError("target image identity differs")
        image=read_volume(p)
        if math.prod(image.shape)>budget or any(n<m for n,m in zip(image.shape,patch)):
            raise ValueError("target image budget or patch shape differs")
        key=numeric_image_fingerprint(image)
        if key in source_images or key in seen:
            raise ValueError("numeric image leakage")
        seen.add(key); ids.add(r["id"])
        cases.append({**r,"path":str(p)})
    return cases


def _target_patch(image,patch,rng,mean,std,device):
    lo=[int(rng.integers(0,n-r+1)) for n,r in zip(image.shape,patch)]
    a=image.data[tuple(slice(k,k+r) for k,r in zip(lo,patch))]
    a=((a.astype(np.float64)-mean)/std).astype(np.float32)
    if not np.isfinite(a).all():
        raise ValueError("nonfinite target patch")
    return torch.from_numpy(a[None,None]).to(device)


def train(spec_path,destination):
    spec_sha=digest(spec_path)
    d=_read(spec_path)
    fields={"schema","source_run","source_contract_sha256","source_final_receipt_sha256",
            "target_manifest","source_domain","target_domain","device","epochs","patches_per_case",
            "learning_rate","covariance_weight","mean_weight","max_feature_voxels","seed"}
    if (set(d)!=fields or d["schema"]!=SCHEMA
            or any(not isinstance(d[k],str) or not d[k] for k in ("source_domain","target_domain"))
            or d["source_domain"]==d["target_domain"]
            or any(type(d[k]) is not int or not 1<=d[k]<=10000 for k in ("epochs","patches_per_case"))
            or type(d["max_feature_voxels"]) is not int or not 2<=d["max_feature_voxels"]<=100000
            or type(d["seed"]) is not int or not 0<=d["seed"]<2**32
            or any(type(d[k]) not in (int,float) or not math.isfinite(d[k]) or d[k]<0
                   for k in ("learning_rate","covariance_weight","mean_weight"))
            or d["learning_rate"]<=0 or not (d["covariance_weight"] or d["mean_weight"])):
        raise ValueError("explicit bounded domain adaptation policy required")
    root=Path(destination).absolute()
    if root.exists() or root.is_symlink():
        raise FileExistsError(root)
    source,c=hpc._contract(d["source_run"],d["source_contract_sha256"])
    receipt=hpc.verify_final(source,d["source_contract_sha256"])
    if digest(source/"final/receipt.json")!=d["source_final_receipt_sha256"]:
        raise ValueError("source model receipt identity differs")
    p=c["policy"]["training"]["base"]
    cache_root=Path(c["policy"]["cache"])
    cache_doc,cases=cache.check(cache_root,c["cache_sha256"],c["paths"]["dataset"],
                        c["paths"]["declaration"],max_case_voxels=p["max_case_voxels"])
    # Source includes development validation groups for leakage checks.
    source_groups={k.group for k in cases}
    source_images={numeric_image_fingerprint(read_volume(k.image)) for k in cases}
    target_sha=digest(d["target_manifest"])
    targets=_target_manifest(d["target_manifest"],source_groups,source_images,
                             p["max_case_voxels"],p["patch_size"])
    items={k:cache.Cached(cache_root,k,v) for k,v in cache_doc["cases"].items()}
    device=resolve_device(d["device"])
    model=DissectionNet(p["channels"])
    model.load_state_dict(torch.load(source/"final/model.pt",map_location="cpu",weights_only=True),strict=True)
    model.to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=d["learning_rate"])
    patch_policy={**p,"loss":{"kind":"ce"},"foreground_sampling":"class","patches_per_case":d["patches_per_case"]}
    history=[]; best=math.inf; best_state=None
    source_train=[k for k,v in cache_doc["cases"].items() if v["split"]=="train"]
    source_val=[k for k,v in cache_doc["cases"].items() if v["split"]=="validation"]
    torch.manual_seed(d["seed"])
    for epoch in range(1,d["epochs"]+1):
        rng=np.random.default_rng(np.random.SeedSequence([d["seed"],epoch]))
        # Pair cyclically shuffled target cases with source cases;
        # target labels do not exist in this manifest or sampler.
        order=rng.permutation(len(targets))
        values=[]; covariances=[]; means=[]
        model.train()
        for pos,key in enumerate(rng.permutation(source_train)):
            t=targets[int(order[pos%len(order)])]
            if digest(t["path"])!=t["image_sha256"]:
                raise ValueError("target source image changed")
            target=read_volume(t["path"])
            ex=torch.tensor([c["flags"][key]],dtype=torch.bool,device=device)
            for a,b in items[key].patches(patch_policy,rng,validation=False):
                if not b.any() and not ex[:,1:].any():
                    continue
                x,y=torch.from_numpy(a).to(device),torch.from_numpy(b).to(device)
                tx=_target_patch(target,p["patch_size"],rng,p["mean"],p["std"],device)
                opt.zero_grad(set_to_none=True)
                captured=[]
                handle=model.encoder["fuse"].register_forward_hook(lambda _m,_i,o:captured.append(o))
                try:
                    z=model(x)
                finally:
                    handle.remove()
                if len(captured)!=1:
                    raise ValueError("unexpected source encoder feature count")
                cv,mv=coral_loss(captured[0],_features(model,tx),max_feature_voxels=d["max_feature_voxels"])
                supervised=partial_loss(z,y,ex,dice_weight=p["dice_weight"],thin_weight=p["thin_weight"])
                loss=supervised+d["covariance_weight"]*cv+d["mean_weight"]*mv
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite adaptation objective")
                loss.backward()
                if any(v.grad is not None and not torch.isfinite(v.grad).all() for v in model.parameters()):
                    raise ValueError("nonfinite adaptation gradient")
                opt.step()
                if any(not torch.isfinite(v).all() for v in model.parameters()):
                    raise ValueError("nonfinite adapted weights")
                values.append(float(loss.detach())); covariances.append(float(cv.detach())); means.append(float(mv.detach()))
        model.eval(); scores=[]
        with torch.no_grad():
            for i,key in enumerate(source_val):
                rng_val=np.random.default_rng(np.random.SeedSequence([d["seed"],0,i]))
                ex=torch.tensor([c["flags"][key]],dtype=torch.bool,device=device)
                for a,b in items[key].patches(patch_policy,rng_val,validation=True):
                    if not b.any() and not ex[:,1:].any():
                        continue
                    x,y=torch.from_numpy(a).to(device),torch.from_numpy(b).to(device)
                    scores.append(float(partial_loss(model(x),y,ex,dice_weight=0.,thin_weight=0.)))
        if not values or not scores or not np.isfinite(scores).all():
            raise ValueError("no informative development patches")
        row={"epoch":epoch,"train_loss":float(np.mean(values)),
             "covariance_loss":float(np.mean(covariances)),"mean_loss":float(np.mean(means)),
             "source_validation_ce":float(np.mean(scores)),"optimizer_updates":len(values)}
        history.append(row)
        if row["source_validation_ce"]<best:
            best=row["source_validation_ce"]; best_state=hpc.v2._cpu_state(model)
    if (digest(spec_path)!=spec_sha or digest(d["target_manifest"])!=target_sha
            or digest(source/"final/receipt.json")!=d["source_final_receipt_sha256"]
            or digest(source/"final/model.pt")!=receipt["assets"]["model.pt"]):
        raise ValueError("adaptation inputs changed")
    model.load_state_dict(best_state); model.cpu().eval()
    root.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".coral-",dir=root.parent) as tmp:
        stage=Path(tmp)/"run"; stage.mkdir()
        torch.save(model.state_dict(),stage/"model.pt")
        torch.save(model.encoder.state_dict(),stage/"encoder.pt")
        result={"schema":SCHEMA+".receipt","state":"ADAPTED_DEVELOPMENT_NOT_TARGET_QUALIFIED",
                "spec_sha256":spec_sha,"source_contract_sha256":d["source_contract_sha256"],
                "source_final_receipt_sha256":d["source_final_receipt_sha256"],"target_manifest_sha256":target_sha,
                "source_domain_declared":d["source_domain"],"target_domain_declared":d["target_domain"],
                "target_groups":len({t["group"] for t in targets}),"source_model_policy":p,
                "history":history,"best_source_validation_ce":best,
                "assets":{k:digest(stage/k) for k in ("model.pt","encoder.pt")},
                "implementation_sha256":{k:digest(Path(__file__).parent/k) for k in (
                    "domain_coral.py","partial_hpc.py","partial_cache.py","partial_training.py")},
                "scope":"source-supervised image-only target development adaptation; target accuracy unqualified"}
        dump_json(stage/"receipt.json",result)
        if root.exists() or root.is_symlink():
            raise FileExistsError(root)
        os.rename(stage,root)
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("spec"); p.add_argument("output")
    a=p.parse_args(argv)
    print(json.dumps(train(a.spec,a.output),allow_nan=False))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
