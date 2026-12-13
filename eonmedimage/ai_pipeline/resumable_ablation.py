"""Frozen, bounded v2 ablations with optional operator-submitted Slurm scripts."""
import argparse
import copy
import json
import os
from pathlib import Path
import re
import shlex
import sys
import tempfile

from ..exchange.bundle import digest, dump_json
from . import partial_resume as trainer
from .dataset import load_manifest
from .native_pair import archive_pair

SCHEMA = "eonmedimage.ai.resumable-ablation.v2"


def _read(path):
    p=Path(path)
    if p.is_symlink() or not p.is_file():
        raise ValueError("regular local JSON required")
    return json.loads(p.read_text(encoding="utf-8"))


def _absolute(value):
    if not isinstance(value,str) or not Path(value).is_absolute():
        raise ValueError("absolute local input paths required")
    return value


def _freeze(spec):
    spec=Path(spec).absolute()
    spec_sha=digest(spec)
    doc=_read(spec)
    if (set(doc)!={"schema","contrast","dataset","declaration","device","policies","resources"}
            or doc["schema"]!=SCHEMA or doc["contrast"] not in ("transfer","loss","geometry","ema","augmentation")
            or doc["device"] not in ("cpu","cuda:0")
            or not isinstance(doc["policies"],dict) or "baseline" not in doc["policies"]
            or not 2<=len(doc["policies"])<=8
            or any(not isinstance(k,str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,48}",k)
                   for k in doc["policies"])):
        raise ValueError("explicit frozen matched v2 ablation required")
    res=doc["resources"]
    if (not isinstance(res,dict) or set(res)!={"partition","cpus","memory_gib","walltime_minutes","max_epochs_per_job"}
            or not isinstance(res["partition"],str) or not re.fullmatch(r"[A-Za-z0-9_.-]+",res["partition"])
            or any(type(res[k]) is not int or res[k]<1 for k in ("cpus","memory_gib","walltime_minutes","max_epochs_per_job"))):
        raise ValueError("explicit approved Slurm resource and epoch budget required")
    ds,dec=_absolute(doc["dataset"]),_absolute(doc["declaration"])
    cases=load_manifest(ds,verify=False)
    if {c.split for c in cases}!={"train","validation"}:
        raise ValueError("development-only manifest required")
    policies={}
    for k,v in doc["policies"].items():
        path=_absolute(v)
        p=_read(path)
        trainer._policy(p)
        policies[k]={"path":path,"sha256":digest(path),"policy":p}
    base=policies["baseline"]["policy"]
    contrast=doc["contrast"]
    def fixed(p):
        q=copy.deepcopy(p)
        if contrast=="transfer":
            q["base"].pop("transfer")
        elif contrast=="loss":
            for k in ("dice_weight","thin_weight"):
                q["base"].pop(k)
        else:
            q.pop(contrast)
        return q
    for k,r in policies.items():
        p=r["policy"]
        if fixed(p)!=fixed(base) or k!="baseline" and p==base:
            raise ValueError("unmatched or unchanged ablation arm")
    if contrast=="transfer":
        bt=base["base"]["transfer"]
        modes=[r["policy"]["base"]["transfer"]["mode"] for r in policies.values()]
        if bt["mode"]!="full" or "lora" not in modes or len(set(modes))!=len(modes):
            raise ValueError("full baseline and distinct LoRA/frozen arms required")
        for r in policies.values():
            t=r["policy"]["base"]["transfer"]
            if t["mode"] not in ("full","frozen","lora") or t["encoder_sha256"]!=bt["encoder_sha256"]:
                raise ValueError("same compatible encoder checkpoint required")
    elif contrast=="loss":
        if base["base"]["dice_weight"] or base["base"]["thin_weight"]:
            raise ValueError("marginal CE baseline required")
    elif contrast=="geometry":
        if any(base["geometry"].values()):
            raise ValueError("zero geometry weights in baseline required")
    elif contrast=="ema":
        if base["ema"] is not None or any(r["policy"]["ema"] is None for k,r in policies.items() if k!="baseline"):
            raise ValueError("no-EMA baseline and explicit teacher variants required")
    elif any(base["augmentation"].values()):
        raise ValueError("zero intensity perturbation baseline required")
    if digest(spec)!=spec_sha:
        raise ValueError("ablation spec changed")
    return {"schema":SCHEMA+".plan","spec":str(spec),"spec_sha256":spec_sha,
            "dataset":ds,"declaration":dec,"dataset_sha256":digest(ds),"declaration_sha256":digest(dec),
            "device":doc["device"],"contrast":contrast,"policies":policies,"resources":res,
            "python":sys.executable,"python_sha256":digest(sys.executable),
            "training_code":trainer._code(),"runner_sha256":digest(Path(__file__))}


def _script(root,sha,plan,arm):
    r=plan["resources"]
    hours,minutes=divmod(r["walltime_minutes"],60)
    command=shlex.join([plan["python"],"-m","eonmedimage.ai_pipeline.resumable_ablation",
                        "run",str(root),sha,arm])
    lines=["#!/bin/bash",f"#SBATCH --job-name=ai-{arm}",f"#SBATCH --partition={r['partition']}",
           f"#SBATCH --cpus-per-task={r['cpus']}",f"#SBATCH --mem={r['memory_gib']}G",
           f"#SBATCH --time={hours:02d}:{minutes:02d}:00"]
    if plan["device"]=="cuda:0":
        lines.append("#SBATCH --gres=gpu:1")
    lines += ["set -euo pipefail","umask 077",
              f"export OMP_NUM_THREADS={r['cpus']} MKL_NUM_THREADS={r['cpus']}",
              "export CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1",
              "exec "+command,""]
    return "\n".join(lines).encode("utf-8")


def create(spec,destination):
    plan=_freeze(spec)
    root=Path(destination).absolute()
    if root.exists() or root.is_symlink():
        raise FileExistsError(root)
    root.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".ablation-v2-",dir=root.parent) as tmp:
        stage=Path(tmp)/"run"
        stage.mkdir()
        (stage/"arms").mkdir()
        sha=archive_pair(stage/"plan.json",plan)
        for arm in plan["policies"]:
            (stage/(arm+".sh")).write_bytes(_script(root,sha,plan,arm))
        if root.exists() or root.is_symlink():
            raise FileExistsError(root)
        os.rename(stage,root)
    return {"state":"FROZEN_NOT_SUBMITTED","plan_sha256":sha,
            "arms":list(plan["policies"]),"max_epochs_per_job":plan["resources"]["max_epochs_per_job"]}


def _plan(root,sha):
    root=Path(root).absolute()
    if root.is_symlink() or not root.is_dir() or digest(root/"plan.json")!=sha or (root/"arms").is_symlink():
        raise ValueError("plan identity differs")
    plan=_read(root/"plan.json")
    if plan!=_freeze(plan["spec"]):
        raise ValueError("frozen ablation inputs or implementation differ")
    for arm in plan["policies"]:
        script=root/(arm+".sh")
        if script.is_symlink() or script.read_bytes()!=_script(root,sha,plan,arm):
            raise ValueError("frozen Slurm script differs")
    return root,plan


def _identity(root,plan,arm):
    out=root/"arms"/arm
    init=_read(root/(arm+".init.json"))
    if set(init)!={"contract_sha256"}:
        raise ValueError("missing frozen arm initialization identity")
    sha=init["contract_sha256"]
    _,c=trainer._contract(out,sha)
    policy=plan["policies"][arm]
    if (c["input_sha256"]!={"dataset":plan["dataset_sha256"],"declaration":plan["declaration_sha256"],
                           "policy":policy["sha256"]}
            or c["policy"]!=policy["policy"] or c["runtime"]["device"]!=plan["device"]):
        raise ValueError("arm contract differs from plan")
    return out,sha


def run_arm(root,sha,arm):
    root,plan=_plan(root,sha)
    if arm not in plan["policies"]:
        raise ValueError("unknown arm")
    lock=root/(arm+".lock")
    with lock.open("x") as stream:
        stream.write(str(os.getpid()))
    try:
        out=root/"arms"/arm
        init=root/(arm+".init.json")
        if not out.exists() and not out.is_symlink():
            if init.exists() or init.is_symlink():
                raise ValueError("existing arm initialization without workspace")
            result=trainer.create_run(plan["dataset"],plan["declaration"],plan["policies"][arm]["path"],
                                      out,device=plan["device"])
            archive_pair(init,{"contract_sha256":result["contract_sha256"]})
        # An interrupted initialization with no pinned receipt is not adopted silently.
        out,arm_sha=_identity(root,plan,arm)
        return trainer.run_epochs(out,arm_sha,max_epochs=plan["resources"]["max_epochs_per_job"])
    finally:
        lock.unlink(missing_ok=True)


def status(root,sha):
    root,plan=_plan(root,sha)
    arms={}
    for arm in plan["policies"]:
        out=root/"arms"/arm
        init=root/(arm+".init.json")
        lock=root/(arm+".lock")
        if lock.exists() or lock.is_symlink():
            arms[arm]={"state":"LOCKED_INSPECT_LOCAL_PROCESS"}
        elif not out.exists() and not out.is_symlink() and not init.exists() and not init.is_symlink():
            arms[arm]={"state":"NOT_INITIALIZED"}
        else:
            try:
                out,arm_sha=_identity(root,plan,arm)
                r=trainer.status(out,arm_sha)
                rows=r["history"]
                arms[arm]={**r,"optimizer_updates":sum(v["optimizer_updates"] for v in rows),
                           "best_common_validation_ce":min(v["validation_loss"] for v in rows) if rows else None}
            except Exception as exc:
                arms[arm]={"state":"INVALID_OR_PARTIAL","error_type":type(exc).__name__}
    done=all(r["state"]=="DEVELOPMENT_EXPORT_CHECKED" for r in arms.values())
    return {"plan_sha256":sha,"contrast":plan["contrast"],"arms":arms,
            "all_assets_checked":done,
            "matched_optimizer_updates":done and len({r["optimizer_updates"] for r in arms.values()})==1,
            "scope":"local matched development receipts, not live scheduler or held-out qualification"}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    a=sub.add_parser("plan"); a.add_argument("spec"); a.add_argument("output")
    for k in ("run","status"):
        a=sub.add_parser(k); a.add_argument("root"); a.add_argument("sha256")
        if k=="run": a.add_argument("arm")
    a=p.parse_args(argv)
    r=(create(a.spec,a.output) if a.command=="plan" else
       run_arm(a.root,a.sha256,a.arm) if a.command=="run" else status(a.root,a.sha256))
    print(json.dumps(r,allow_nan=False))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
