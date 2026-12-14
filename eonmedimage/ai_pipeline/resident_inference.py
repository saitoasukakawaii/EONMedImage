"""Bounded one-device resident Torch inference over frozen local requests.

Sequential execution with an LRU of verified model weights. No HTTP
listener, concurrent CUDA execution, model downloads, or implicit retries.
"""
import argparse
from collections import OrderedDict
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

from ..exchange.bundle import digest,dump_json
from . import local_inference as li
from .contracts import normalize_device,resolve_device
from .evidence import write_evidence
from .native_pair import archive_pair

SCHEMA="eonmedimage.ai.resident-inference.v1"
SETTINGS={"roi_size","precision","overlap","batch_windows","slab_depth","scratch",
          "max_disk_bytes","max_host_bytes","max_windows"}


def _model_key(entry):
    return hashlib.sha256(json.dumps(entry,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def _plan(spec):
    spec=Path(spec).absolute(); sha=digest(spec); d=li._read(spec)
    if (not isinstance(d,dict) or set(d)!={"schema","device","max_resident_models","max_resident_bytes","jobs"}
            or d["schema"]!=SCHEMA or normalize_device(d["device"])!=d["device"]
            or type(d["max_resident_models"]) is not int or not 1<=d["max_resident_models"]<=8
            or type(d["max_resident_bytes"]) is not int or d["max_resident_bytes"]<1
            or not isinstance(d["jobs"],list) or not 1<=len(d["jobs"])<=256):
        raise ValueError("explicit bounded resident batch required")
    rows=[]; seen=set()
    for entry in d["jobs"]:
        if (not isinstance(entry,dict) or set(entry)!={"id","request","request_sha256"}
                or not isinstance(entry["id"],str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}",entry["id"])
                or entry["id"] in seen or not Path(entry["request"]).is_absolute()
                or Path(entry["request"]).is_symlink() or digest(entry["request"])!=entry["request_sha256"]):
            raise ValueError("unique job and pinned absolute request required")
        seen.add(entry["id"])
        q=li._read(entry["request"])
        if (set(q)!={"schema","image","image_sha256","backend","device","model","settings"}
                or q["schema"]!=li.SCHEMA or q["backend"]!="torch-slab" or q["device"]!=d["device"]
                or set(q["settings"])!=SETTINGS or not Path(q["image"]).is_absolute()
                or Path(q["image"]).is_symlink() or digest(q["image"])!=q["image_sha256"]):
            raise ValueError("only pinned Torch slab jobs on the declared device are supported")
        m=q["model"]
        if (set(m)!={"name","run","receipt_sha256","development_manifest"}
                or not Path(m["run"]).is_absolute() or not Path(m["development_manifest"]).is_absolute()):
            raise ValueError("absolute frozen model entry required")
        r=Path(m["run"])
        if r.is_symlink() or (r/"receipt.json").is_symlink() or digest(r/"receipt.json")!=m["receipt_sha256"]:
            raise ValueError("training receipt identity differs")
        rows.append({**entry,"model_key":_model_key(m)})
    if digest(spec)!=sha:
        raise ValueError("batch specification changed")
    return {"schema":SCHEMA+".contract","spec":str(spec),"spec_sha256":sha,"policy":d,"jobs":rows,
            "code_sha256":{k:digest(Path(__file__).parent/k) for k in (
                "resident_inference.py","local_inference.py","slab_inference.py","dissection_ensemble.py")}}


def create(spec,destination):
    c=_plan(spec); root=Path(destination).absolute()
    if root.exists() or root.is_symlink(): raise FileExistsError(root)
    root.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".resident-plan-",dir=root.parent) as tmp:
        stage=Path(tmp)/"run"; stage.mkdir()
        sha=archive_pair(stage/"contract.json",c)
        if root.exists() or root.is_symlink(): raise FileExistsError(root)
        os.rename(stage,root)
    return {"state":"FROZEN_NOT_EXECUTED","contract_sha256":sha,"jobs":len(c["jobs"])}


def _contract(root,sha):
    root=Path(root).absolute()
    if root.is_symlink() or digest(root/"contract.json")!=sha:
        raise ValueError("batch contract identity differs")
    c=li._read(root/"contract.json")
    if c!=_plan(c["spec"]): raise ValueError("frozen requests or implementation changed")
    return root,c


class ResidentPool:
    def __init__(self,device,*,max_models,max_bytes):
        self.device=resolve_device(device)
        self.max_models=max_models; self.max_bytes=max_bytes
        self.cache=OrderedDict()
        self.bytes=0; self.peak=0; self.loads=0; self.hits=0; self.evictions=0

    @staticmethod
    def _pin(entry,model):
        root=Path(entry["run"])
        if (root.is_symlink() or (root/"receipt.json").is_symlink() or (root/"model.pt").is_symlink()
                or digest(root/"receipt.json")!=entry["receipt_sha256"]
                or digest(root/"model.pt")!=model.asset_sha256):
            raise ValueError("resident model receipt or checkpoint changed")

    def get(self,entry):
        import torch
        from .dissection_ensemble import _model
        from .partial_training import DissectionNet
        key=_model_key(entry)
        if key in self.cache:
            value=self.cache.pop(key)
            self._pin(entry,value["model"])
            self.cache[key]=value; self.hits+=1
            return value
        training,model=_model(entry)
        self._pin(entry,model)
        net=DissectionNet(training["policy"]["channels"])
        net.load_state_dict(torch.load(Path(entry["run"])/"model.pt",map_location="cpu",weights_only=True),strict=True)
        size=sum(t.numel()*t.element_size() for t in (*net.parameters(),*net.buffers()))
        if size>self.max_bytes:
            raise ValueError("single resident weight set exceeds budget")
        while self.cache and (len(self.cache)>=self.max_models or self.bytes+size>self.max_bytes):
            _,old=self.cache.popitem(last=False)
            self.bytes-=old["bytes"]; self.evictions+=1
            del old
        net=net.to(self.device).eval()
        self._pin(entry,model)
        value={"network":net,"model":model,"training":training,"bytes":size}
        self.cache[key]=value; self.loads+=1; self.bytes+=size
        self.peak=max(self.peak,self.bytes)
        return value

    def stats(self):
        return {"weight_loads":self.loads,"cache_hits":self.hits,"evictions":self.evictions,
                "peak_resident_tensor_bytes":self.peak,
                "scope":"live parameter/buffer budget only, not allocator or activation peak"}

    def close(self):
        self.cache.clear(); self.bytes=0


def _result(root,job,sha):
    p=root/job["id"]; failure=root/(job["id"]+".failure.json")
    if p.is_symlink() or failure.is_symlink():
        raise ValueError("unsafe job path")
    if failure.exists():
        if p.exists(): raise ValueError("ambiguous failed and published job")
        r=li._read(failure)
        if set(r)!={"contract_sha256","request_sha256","error_type"} or r["contract_sha256"]!=sha or r["request_sha256"]!=job["request_sha256"]:
            raise ValueError("failure receipt identity differs")
        return {"id":job["id"],"state":"FAILED_NO_RETRY","error_type":r["error_type"]}
    if not p.exists(): return {"id":job["id"],"state":"MISSING"}
    r=li._read(p/"receipt.json")
    if (set(r)!={"contract_sha256","request_sha256","result"}
            or r["contract_sha256"]!=sha or r["request_sha256"]!=job["request_sha256"]):
        raise ValueError("job receipt identity differs")
    actual=li.check(job["request"],p/"evidence",r["result"]["evidence_sha256"])
    if actual!=r["result"]: raise ValueError("independent candidate check differs")
    return {"id":job["id"],"state":"COMPLETE" if actual["structural_gate_passed"] else "GATE_FAILED",
            "receipt_sha256":digest(p/"receipt.json"),"result":actual}


def _status(root,c,sha):
    return {"contract_sha256":sha,"jobs":[_result(root,j,sha) for j in c["jobs"]],
            "scope":"reference-free candidate states; not medical or clinical qualification"}


def status(root,sha):
    root,c=_contract(root,sha)
    if (root/"RUNNING.lock").exists() or (root/"RUNNING.lock").is_symlink():
        return {"state":"LOCKED_INSPECT_LOCAL_PROCESS"}
    r=_status(root,c,sha)
    return {"state":"COMPLETE" if all(x["state"]=="COMPLETE" for x in r["jobs"]) else "PARTIAL_OR_FAILED",**r}


def _execute(pool,job,root,sha):
    from .slab_inference import infer
    d,image,request_sha=li._request(job["request"])
    if request_sha!=job["request_sha256"] or _model_key(d["model"])!=job["model_key"]:
        raise ValueError("request changed")
    entry=pool.get(d["model"])
    model=entry["model"]; p=entry["training"]["policy"]
    pred,info=infer(image,entry["network"],classes=7,mean=p["mean"],std=p["std"],
                    device=pool.device,**d["settings"])
    pool._pin(d["model"],model)
    if digest(job["request"])!=request_sha or digest(d["image"])!=d["image_sha256"]:
        raise ValueError("request or image changed")
    out=root/job["id"]
    with tempfile.TemporaryDirectory(prefix=".resident-case-",dir=root) as tmp:
        stage=Path(tmp)/"case"; stage.mkdir()
        write_evidence(stage/"evidence",image,pred,model,device=d["device"],
                       configuration={"request_sha256":request_sha,"request":d},auxiliary=info)
        result=li.check(job["request"],stage/"evidence",digest(stage/"evidence/manifest.json"))
        dump_json(stage/"receipt.json",{"contract_sha256":sha,"request_sha256":request_sha,"result":result})
        if out.exists() or out.is_symlink(): raise FileExistsError(out)
        os.rename(stage,out)


def run(root,sha,*,max_jobs):
    if type(max_jobs) is not int or max_jobs<1:
        raise ValueError("positive invocation job budget required")
    root,c=_contract(root,sha); lock=root/"RUNNING.lock"
    with lock.open("x") as f: f.write(str(os.getpid()))
    pool=None
    try:
        before=_status(root,c,sha)
        missing=[j for j,r in zip(c["jobs"],before["jobs"]) if r["state"]=="MISSING"]
        # Completed jobs need no CUDA context or model reload.
        if not missing:
            return {"state":"NO_MISSING_JOBS","jobs":before["jobs"],"invocation":{"weight_loads":0,"cache_hits":0,"evictions":0,"peak_resident_tensor_bytes":0}}
        p=c["policy"]
        pool=ResidentPool(p["device"],max_models=p["max_resident_models"],max_bytes=p["max_resident_bytes"])
        for job in missing[:max_jobs]:
            try:
                _execute(pool,job,root,sha)
            except Exception as exc:
                if (root/job["id"]).exists(): raise
                archive_pair(root/(job["id"]+".failure.json"),{
                    "contract_sha256":sha,"request_sha256":job["request_sha256"],"error_type":type(exc).__name__})
                # Stop on first failure to avoid reusing a possibly
                # unhealthy CUDA context for the remaining jobs.
                break
        r=_status(root,c,sha)
        return {"state":"COMPLETE" if all(x["state"]=="COMPLETE" for x in r["jobs"]) else "PARTIAL_OR_FAILED",
                "jobs":r["jobs"],"invocation":pool.stats()}
    finally:
        if pool is not None: pool.close()
        lock.unlink(missing_ok=True)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="command",required=True)
    a=sub.add_parser("init"); a.add_argument("spec"); a.add_argument("output")
    for k in ("run","status"):
        a=sub.add_parser(k); a.add_argument("root"); a.add_argument("sha256")
        if k=="run": a.add_argument("--max-jobs",type=int,required=True)
    a=p.parse_args(argv)
    r=create(a.spec,a.output) if a.command=="init" else run(a.root,a.sha256,max_jobs=a.max_jobs) if a.command=="run" else status(a.root,a.sha256)
    print(json.dumps(r,allow_nan=False))
    return 2 if any(x["state"] in ("GATE_FAILED","FAILED_NO_RETRY") for x in r.get("jobs",[]) if isinstance(x,dict)) else 0


if __name__=="__main__": raise SystemExit(main())
