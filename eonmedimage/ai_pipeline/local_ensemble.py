"""Disk-backed voting of existing unreviewed model predictions, no inference."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np

from ..exchange.bundle import digest,dump_json
from ..io.volume import read_volume,write_volume
from .contracts import ModelSpec,fingerprint,aligned
from .evidence import check_evidence,write_evidence

SCHEMA="eonmedimage.ai.local-ensemble.v1"


def _read(p):
    p=Path(p)
    if p.is_symlink() or not p.is_file(): raise ValueError("regular local JSON required")
    return json.loads(p.read_text(encoding="utf-8"))


def _policy(spec):
    sha=digest(spec); d=_read(spec)
    if (set(d)!={"schema","models","min_vote_fraction","max_voxels","slab_depth","scratch","max_disk_bytes"}
            or d["schema"]!=SCHEMA or not isinstance(d["models"],list) or not 2<=len(d["models"])<=16
            or type(d["min_vote_fraction"]) not in (int,float) or not .5<=d["min_vote_fraction"]<=1
            or any(type(d[k]) is not int or d[k]<1 for k in ("max_voxels","slab_depth","max_disk_bytes"))
            or not Path(d["scratch"]).is_absolute() or not Path(d["scratch"]).is_dir()
            or Path(d["scratch"]).is_symlink()):
        raise ValueError("explicit bounded ensemble policy required")
    for e in d["models"]:
        if set(e)!={"evidence","sha256"} or not Path(e["evidence"]).is_absolute() or digest(Path(e["evidence"])/"manifest.json")!=e["sha256"]:
            raise ValueError("pinned original model evidence required")
    if len({e["sha256"] for e in d["models"]})!=len(d["models"]): raise ValueError("duplicate evidence")
    return d,sha


def _vote(d):
    import shutil
    image=None; spec=None; models=[]; model_assets=set(); count=None
    with tempfile.TemporaryDirectory(prefix=".vote-",dir=d["scratch"]) as tmp:
        votes=None
        try:
            for entry in d["models"]:
                root=Path(entry["evidence"]); report=check_evidence(root); run=_read(root/"run.json")
                model=ModelSpec(**run["model"])
                if (run.get("parent_evidence_sha256") is not None or (root/"review.json").exists()
                        or report["ground_truth_sha256"] is not None or report["unknown_labels"]):
                    raise ValueError("original reference-free predictions with declared vocabulary required")
                if model.asset_sha256 in model_assets: raise ValueError("distinct model asset identities required")
                model_assets.add(model.asset_sha256); models.append(model.to_dict())
                if image is None:
                    image=read_volume(root/"input.npz"); spec=model
                    if math.prod(image.shape)>d["max_voxels"]: raise ValueError("ensemble source exceeds voxel budget")
                    ids=(0,*spec.labels)
                    if len(ids)>256: raise ValueError("bounded label vocabulary required")
                    disk=math.prod(image.shape)*len(ids)+8192
                    if disk>d["max_disk_bytes"] or disk>shutil.disk_usage(tmp).free:
                        raise ValueError("ensemble vote disk budget exceeded")
                    count=np.lib.format.open_memmap(Path(tmp)/"counts.npy",mode="w+",dtype=np.uint8,shape=(len(ids),*image.shape))
                    for i in range(0,image.shape[0],d["slab_depth"]): count[:,i:i+d["slab_depth"]]=0
                if (report["input_sha256"]!=fingerprint(image) or model.labels!=spec.labels
                        or model.modality!=spec.modality):
                    raise ValueError("source grid or label vocabulary differs")
                pred=aligned(image,read_volume(root/"prediction.npz","label"))
                if fingerprint(pred)!=report["prediction_sha256"]: raise ValueError("prediction changed")
                for i in range(0,image.shape[0],d["slab_depth"]):
                    sl=slice(i,i+d["slab_depth"])
                    for j,k in enumerate(ids): count[j,sl]+=(pred.data[sl]==k)
                del pred
                if digest(root/"manifest.json")!=entry["sha256"]: raise ValueError("model evidence changed")
            labels=np.zeros(image.shape,np.uint32); abstain=np.zeros(image.shape,bool); best_count=np.zeros(image.shape,np.uint8)
            n=len(models); threshold=math.ceil(d["min_vote_fraction"]*n)
            for i in range(0,image.shape[0],d["slab_depth"]):
                sl=slice(i,i+d["slab_depth"]); votes=count[:,sl]
                if not np.all(votes.sum(axis=0)==n): raise ValueError("incomplete vote coverage")
                best=votes.max(axis=0); tie=(votes==best[None]).sum(axis=0)>1
                no= tie|(best<threshold)
                labels[sl]=np.where(no,0,np.asarray(ids,np.uint32)[votes.argmax(axis=0)])
                abstain[sl]=no; best_count[sl]=best
            count.flush()
        finally:
            # A slab is a view of the memmap. Release it before closing the
            # mapping, including on validation failures. Windows cannot
            # unlink an open mapped file when TemporaryDirectory exits.
            votes=None
            if count is not None:
                count._mmap.close()
                count=None
    asset=hashlib.sha256(json.dumps(models,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    model=ModelSpec("disk-vote","local-ensemble","1",asset,spec.modality,spec.labels,())
    pred=image.with_data(labels,"label"); mask=image.with_data(abstain,"mask")
    votes=image.with_data(best_count,"intensity")
    info={"models":models,"model_evidence_sha256":[e["sha256"] for e in d["models"]],
          "minimum_votes":threshold,"abstained_voxels":int(abstain.sum()),
          "unanimous_voxels":int(np.count_nonzero(best_count==n)),
          "abstention_sha256":fingerprint(mask),"max_vote_count_sha256":fingerprint(votes),
          "scope":"uncalibrated voting; abstention zero is not confirmed background"}
    return image,pred,mask,votes,model,info


def run(spec,destination):
    d,sha=_policy(spec); root=Path(destination).absolute()
    if root.exists() or root.is_symlink(): raise FileExistsError(root)
    image,pred,mask,votes,model,info=_vote(d)
    root.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".ensemble-",dir=root.parent) as tmp:
        stage=Path(tmp)/"run"; stage.mkdir()
        write_evidence(stage/"evidence",image,pred,model,configuration={"spec_sha256":sha},auxiliary=info)
        write_volume(mask,stage/"abstention.npz"); write_volume(votes,stage/"max_votes.npz")
        result={"schema":SCHEMA+".receipt","spec_sha256":sha,"evidence_sha256":digest(stage/"evidence/manifest.json"),
                "assets":{k:digest(stage/k) for k in ("abstention.npz","max_votes.npz")},"diagnostics":info,
                "state":"UNREVIEWED_ENSEMBLE_CANDIDATE"}
        if _policy(spec)!=(d,sha): raise ValueError("ensemble inputs changed")
        dump_json(stage/"receipt.json",result)
        if root.exists() or root.is_symlink(): raise FileExistsError(root)
        os.rename(stage,root)
    return {"receipt_sha256":digest(root/"receipt.json"),**result}


def verify(spec,root,receipt_sha):
    d,sha=_policy(spec); root=Path(root)
    if root.is_symlink() or digest(root/"receipt.json")!=receipt_sha or any(p.is_symlink() for p in root.rglob("*")):
        raise ValueError("pinned ensemble receipt differs")
    r=_read(root/"receipt.json")
    image,pred,mask,votes,model,info=_vote(d)
    report=check_evidence(root/"evidence")
    if (r["schema"]!=SCHEMA+".receipt" or r["spec_sha256"]!=sha or r["diagnostics"]!=info
            or r["evidence_sha256"]!=digest(root/"evidence/manifest.json")
            or r["assets"]!={k:digest(root/k) for k in ("abstention.npz","max_votes.npz")}
            or report["prediction_sha256"]!=fingerprint(pred) or report["input_sha256"]!=fingerprint(image)
            or _read(root/"evidence/run.json")["model"]!=model.to_dict()
            or _read(root/"evidence/configuration.json")!={"spec_sha256":sha}
            or _read(root/"evidence/auxiliary.json")!=info
            or fingerprint(read_volume(root/"abstention.npz","mask"))!=fingerprint(mask)
            or fingerprint(read_volume(root/"max_votes.npz"))!=fingerprint(votes)):
        raise ValueError("independent vote replay differs")
    return {"receipt_sha256":receipt_sha,**r}


def main(argv=None):
    q=argparse.ArgumentParser(description=__doc__); sub=q.add_subparsers(dest="command",required=True)
    a=sub.add_parser("run"); a.add_argument("spec"); a.add_argument("output")
    a=sub.add_parser("verify"); a.add_argument("spec"); a.add_argument("output"); a.add_argument("sha256")
    a=q.parse_args(argv)
    r=run(a.spec,a.output) if a.command=="run" else verify(a.spec,a.output,a.sha256)
    print(json.dumps(r,allow_nan=False)); return 0


if __name__=="__main__":
    raise SystemExit(main())
