"""Frozen local research task DAG. No implicit scheduler submission or retry."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile

from ..exchange.bundle import digest,dump_json
from .native_pair import archive_pair

SCHEMA="eonmedimage.ai.local-study-jobs.v1"


def _read(p):
    p=Path(p)
    if p.is_symlink() or not p.is_file():
        raise ValueError("regular local JSON required")
    return json.loads(p.read_text(encoding="utf-8"))


def _pinned(p,sha):
    if not isinstance(p,str) or not Path(p).is_absolute() or not isinstance(sha,str) or not re.fullmatch(r"[0-9a-f]{64}",sha):
        raise ValueError("absolute local path and pinned SHA256 required")
    if Path(p).is_symlink() or digest(p)!=sha:
        raise ValueError("frozen input identity differs")


def _resources(r):
    if (not isinstance(r,dict) or set(r)!={"partition","cpus_per_rank","memory_gib","gpus","walltime_minutes"}
            or not isinstance(r["partition"],str) or not re.fullmatch(r"[A-Za-z0-9_.-]+",r["partition"])
            or any(type(r[k]) is not int or r[k]<1 for k in ("cpus_per_rank","memory_gib","walltime_minutes"))
            or type(r["gpus"]) is not int or not 0<=r["gpus"]<=32):
        raise ValueError("explicit single-node Slurm resources required")


def _task(t):
    if (not isinstance(t,dict) or set(t)!={"kind","depends","resources","inputs","output"}
            or t["kind"] not in ("hpc2","inference","fsi")
            or not isinstance(t["depends"],list) or any(not isinstance(x,str) for x in t["depends"])
            or len(set(t["depends"]))!=len(t["depends"])
            or not isinstance(t["output"],str) or not Path(t["output"]).is_absolute()):
        raise ValueError("explicit whitelisted task required")
    _resources(t["resources"])
    i=t["inputs"]; r=t["resources"]
    if t["kind"]=="hpc2":
        if set(i)!={"contract_sha256","max_epochs"} or type(i["max_epochs"]) is not int or i["max_epochs"]<1:
            raise ValueError("existing frozen HPC v2 workspace and epoch budget required")
        _pinned(str(Path(t["output"])/"contract.json"),i["contract_sha256"])
        c=_read(Path(t["output"])/"contract.json")
        e=c["policy"]["execution"]
        if (c["schema"]!="eonmedimage.ai.partial-hpc.v2" or e["nodes"]!=1
                or r["gpus"]!=(e["world_size"] if e["device"]=="cuda" else 0)):
            raise ValueError("job resources differ from single-node HPC v2 contract")
    elif t["kind"]=="inference":
        if set(i)!={"request","request_sha256"}:
            raise ValueError("explicit frozen inference request required")
        _pinned(i["request"],i["request_sha256"])
        d=_read(i["request"])
        if d["device"] not in ("cpu","cuda:0") or r["gpus"]!=int(d["device"]=="cuda:0"):
            raise ValueError("inference device differs from requested resources")
    else:
        if set(i)!={"evidence","evidence_sha256","handoff","handoff_sha256","executable","solver_sha256","gates","timeout_s"}:
            raise ValueError("explicit reviewed FSI handoff and executable required")
        for p,h in ((str(Path(i["evidence"])/"manifest.json"),i["evidence_sha256"]),
                    (str(Path(i["handoff"])/"ai_handoff.json"),i["handoff_sha256"]),
                    (i["executable"],i["solver_sha256"])):
            _pinned(p,h)
        if (r["gpus"]!=0 or set(i["gates"])!={"max_mass_m3_s","max_inlet_error_m3_s","max_residual"}
                or any(type(v) not in (int,float) or not math.isfinite(v) or v<=0 for v in i["gates"].values())
                or type(i["timeout_s"]) is not int or not 1<=i["timeout_s"]<=86400):
            raise ValueError("explicit CPU solver gates and timeout required")


def _order(tasks):
    remaining=set(tasks); order=[]
    while remaining:
        ready=sorted(k for k in remaining if set(tasks[k]["depends"])<=set(order))
        if not ready:
            raise ValueError("unknown or cyclic task dependency")
        order.extend(ready); remaining-=set(ready)
    return order


def _freeze(spec):
    spec=Path(spec).absolute(); sha=digest(spec); d=_read(spec)
    if (set(d)!={"schema","tasks"} or d["schema"]!=SCHEMA or not isinstance(d["tasks"],dict)
            or not 1<=len(d["tasks"])<=128 or any(not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,48}",k) for k in d["tasks"])):
        raise ValueError("explicit named local task DAG required")
    tasks=d["tasks"]
    for t in tasks.values():
        _task(t)
    order=_order(tasks)
    outputs=[Path(t["output"]).resolve() for t in tasks.values()]
    if any(a==b or a.is_relative_to(b) or b.is_relative_to(a)
           for i,a in enumerate(outputs) for b in outputs[i+1:]):
        raise ValueError("task output directories overlap")
    if digest(spec)!=sha:
        raise ValueError("task specification changed")
    return {"schema":SCHEMA+".plan","spec":str(spec),"spec_sha256":sha,"tasks":tasks,"order":order,
            "python":sys.executable,"python_sha256":digest(sys.executable),
            "implementation_sha256":digest(Path(__file__))}


def _script(root,sha,plan,name):
    t=plan["tasks"][name]; r=t["resources"]
    cpus=r["cpus_per_rank"]
    if t["kind"]=="hpc2":
        cpus*= _read(Path(t["output"])/"contract.json")["policy"]["execution"]["world_size"]
    hours,mins=divmod(r["walltime_minutes"],60)
    cmd=shlex.join([plan["python"],"-m","eonmedimage.ai_pipeline.local_study_jobs","run",str(root),sha,name])
    lines=["#!/bin/bash","#SBATCH --nodes=1",f"#SBATCH --job-name=eon-{name}",
           f"#SBATCH --partition={r['partition']}",f"#SBATCH --cpus-per-task={cpus}",
           f"#SBATCH --mem={r['memory_gib']}G",f"#SBATCH --time={hours:02d}:{mins:02d}:00"]
    if r["gpus"]:
        lines.append(f"#SBATCH --gres=gpu:{r['gpus']}")
    lines+=["set -euo pipefail","umask 077",f"export OMP_NUM_THREADS={r['cpus_per_rank']} MKL_NUM_THREADS={r['cpus_per_rank']}",
            "export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8",
            "exec "+cmd,""]
    return "\n".join(lines).encode("utf-8")


def create(spec,destination):
    p=_freeze(spec); root=Path(destination).absolute()
    if root.exists() or root.is_symlink():
        raise FileExistsError(root)
    if any(root.resolve()==Path(t["output"]).resolve() or root.resolve().is_relative_to(Path(t["output"]).resolve())
           or Path(t["output"]).resolve().is_relative_to(root.resolve()) for t in p["tasks"].values()):
        raise ValueError("job ledger must be separate from task workspaces")
    root.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".local-jobs-",dir=root.parent) as tmp:
        stage=Path(tmp)/"plan"; stage.mkdir()
        sha=archive_pair(stage/"plan.json",p)
        for name in p["order"]:
            (stage/(name+".sh")).write_bytes(_script(root,sha,p,name))
        os.rename(stage,root)
    return {"state":"FROZEN_NOT_SUBMITTED","plan_sha256":sha,"order":p["order"]}


def _plan(root,sha):
    root=Path(root).absolute()
    if root.is_symlink() or digest(root/"plan.json")!=sha:
        raise ValueError("plan identity differs")
    p=_read(root/"plan.json")
    if p!=_freeze(p["spec"]):
        raise ValueError("task plan, source or runtime changed")
    for name in p["order"]:
        f=root/(name+".sh")
        if f.is_symlink() or f.read_bytes()!=_script(root,sha,p,name):
            raise ValueError("job script differs")
    return root,p


def _artifact(t):
    i=t["inputs"]; out=Path(t["output"])
    if out.is_symlink():
        raise ValueError("unsafe task output")
    if t["kind"]=="hpc2":
        from .partial_hpc_pipeline import status
        r=status(out,i["contract_sha256"])
        return {"state":"COMPLETE" if r["state"]=="DEVELOPMENT_EXPORT_CHECKED" else
                "LOCKED" if r["state"]=="LOCKED_INSPECT_LOCAL_PROCESS" else "READY_OR_PARTIAL",
                "epochs_completed":r["epochs_completed"],
                "receipt_sha256":digest(out/"final/receipt.json") if r["state"]=="DEVELOPMENT_EXPORT_CHECKED" else None}
    if not out.exists():
        return {"state":"READY"}
    if t["kind"]=="inference":
        from .local_inference import check
        r=check(i["request"],out,digest(out/"manifest.json"))
        return {"state":"COMPLETE" if r["structural_gate_passed"] else "GATE_FAILED",
                "receipt_sha256":r["evidence_sha256"],"scope":"unreviewed candidate only"}
    from .fsi_sensitivity import _read_case
    r=_read_case({"evidence":i["evidence"],"handoff":i["handoff"],"execution":str(out)},i["gates"])
    if r["solver"]!=i["solver_sha256"]:
        raise ValueError("executed solver differs")
    return {"state":"COMPLETE","history_sha256":r["history_sha256"],
            "receipt_sha256":digest(out/"qualification.json")}


def _status(root,p):
    rows={}
    for name in p["order"]:
        t=p["tasks"][name]
        if (root/(name+".lock")).exists():
            rows[name]={"state":"LOCKED"}; continue
        if (root/(name+".failure.json")).exists():
            rows[name]={"state":"FAILED_NO_IMPLICIT_RETRY"}; continue
        if any(rows[k]["state"]!="COMPLETE" for k in t["depends"]):
            rows[name]={"state":"BLOCKED_DEPENDENCY"}; continue
        try:
            rows[name]=_artifact(t)
            saved=root/(name+".complete.json")
            if saved.exists() and _read(saved)!=rows[name]:
                raise ValueError("completed task receipt differs")
        except Exception as exc:
            rows[name]={"state":"INVALID_OR_FAILED_ARTIFACT","error_type":type(exc).__name__}
    return rows


def status(root,sha):
    root,p=_plan(root,sha); rows=_status(root,p)
    return {"tasks":rows,"all_complete":all(v["state"]=="COMPLETE" for v in rows.values()),
            "scope":"local artifacts only, not live scheduler status or clinical acceptance"}


def run(root,sha,name):
    root,p=_plan(root,sha)
    if name not in p["tasks"]:
        raise ValueError("unknown task")
    t=p["tasks"][name]; i=t["inputs"]; out=Path(t["output"])
    before=_status(root,p)[name]
    if before["state"] not in ("READY","READY_OR_PARTIAL","COMPLETE"):
        raise ValueError("task blocked or failed; inspect existing artifacts")
    lock=root/(name+".lock")
    with lock.open("x") as f:
        f.write(str(os.getpid()))
    try:
        if before["state"]!="COMPLETE":
            if t["kind"]=="hpc2":
                c=_read(out/"contract.json"); n=c["policy"]["execution"]["world_size"]
                argv=[sys.executable,"-m","torch.distributed.run","--standalone",f"--nproc-per-node={n}",
                      "-m","eonmedimage.ai_pipeline.partial_hpc_pipeline","run",str(out),i["contract_sha256"],
                      "--max-epochs",str(i["max_epochs"])]
                subprocess.run(argv,check=True,timeout=t["resources"]["walltime_minutes"]*60)
            elif t["kind"]=="inference":
                from .local_inference import run as infer
                infer(i["request"],out)
            else:
                from .solver_qualification import qualify_fsi
                qualify_fsi(i["evidence"],i["handoff"],i["executable"],out,solver_sha256=i["solver_sha256"],
                            timeout_s=i["timeout_s"],**i["gates"])
        result=_artifact(t)
        if result["state"]=="COMPLETE":
            saved=root/(name+".complete.json")
            if saved.exists():
                if _read(saved)!=result:
                    raise ValueError("completed task changed")
            else:
                archive_pair(saved,result)
        return result
    except Exception as exc:
        archive_pair(root/(name+".failure.json"),{"plan_sha256":sha,"task":name,"error_type":type(exc).__name__})
        raise
    finally:
        lock.unlink(missing_ok=True)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="command",required=True)
    a=sub.add_parser("plan"); a.add_argument("spec"); a.add_argument("output")
    for k in ("run","status"):
        a=sub.add_parser(k); a.add_argument("root"); a.add_argument("sha256")
        if k=="run": a.add_argument("task")
    a=p.parse_args(argv)
    r=create(a.spec,a.output) if a.command=="plan" else run(a.root,a.sha256,a.task) if a.command=="run" else status(a.root,a.sha256)
    print(json.dumps(r,allow_nan=False))
    return 2 if r.get("state")=="GATE_FAILED" else 0


if __name__=="__main__":
    raise SystemExit(main())
