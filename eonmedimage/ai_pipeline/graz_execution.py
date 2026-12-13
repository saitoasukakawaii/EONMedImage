"""Local full-study execution plan. No remote login or automatic sbatch.

A scheduler exit code is not a scientific pass. The stage runner validates
the frozen inputs and actual artifacts. Failed existing outputs remain
on disk. Only explicitly approved upstream checkpoints can be resumed.
"""
import json,os,re,shlex,sys,tempfile
from pathlib import Path
from ..exchange.bundle import digest,dump_json
from .contracts import inventory_digest
from .graz_study import _contract,_check_preprocessed,TRAINERS,prepare_data,run_trainer,evaluate_study
from .nnunet_checkpoint import check_final

STAGES=("data","baseline","topology","evaluate")
DEPENDENCIES={"data":[],"baseline":["data"],"topology":["data","baseline"],"evaluate":["data","baseline","topology"]}

def _code():
    folder=Path(__file__).parent
    return {k:digest(folder/k) for k in ("graz_execution.py","graz_study.py","nnunet_checkpoint.py",
           "nnunet_evaluation.py","cohort.py","experiments.py","adapters.py","evidence.py","dataset.py")}

def _check_data(root,c):
    path=root/"data-receipt.json"
    if not path.is_file() or path.is_symlink(): raise ValueError("missing prepared data receipt")
    r=json.loads(path.read_text())
    ds=f"Dataset{c['dataset_id']:03d}_{c['dataset_name']}"
    pre=root/"preprocessed"/ds
    if r.get("state")!="DATA_READY_NOT_TRAINED" or r["contract_sha256"]!=digest(root/"contract.json") or r["dataset_sha256"]!=digest(root/"graz"/"dataset.json") or r["fold_sha256"]!=digest(pre/"splits_final.json") or r["plan_sha256"]!=digest(pre/(c["plans_name"]+".json")):
        raise ValueError("prepared data identity differs")
    if r["export_sha256"]!=inventory_digest(root/"export"): raise ValueError("prepared export identity differs")
    _check_preprocessed(root,r)
    return digest(path)

def _check_trained(root,c,name,data_sha):
    path=root/f"{name}.json"
    if path.is_symlink() or not path.is_file():raise ValueError("missing trained model receipt")
    r=json.loads(path.read_text())
    expected=root/"results"/f"Dataset{c['dataset_id']:03d}_{c['dataset_name']}"/f"{name}__{c['plans_name']}__3d_fullres"
    if r.get("state")!="TRAINED_NOT_HELD_OUT_QUALIFIED" or r["trainer"]!=name or r["data_receipt_sha256"]!=data_sha or r["model_folder"]!=expected.relative_to(root).as_posix() or r["asset_sha256"]!=inventory_digest(expected):
        raise ValueError("trained model receipt differs")
    check_final(expected/"fold_0",r)
    return digest(root/f"{name}.json")

def _resources(spec):
    if not isinstance(spec,dict) or set(spec)!=set(STAGES): raise ValueError("explicit resources for all four stages required")
    for row in spec.values():
        if not isinstance(row,dict) or set(row)!={"partition","cpus","memory_gib","walltime_minutes"}:
            raise ValueError("explicit Slurm resource specification required")
        if not isinstance(row["partition"],str) or not re.fullmatch(r"[A-Za-z0-9_.-]+",row["partition"]):
            raise ValueError("invalid partition")
        if any(type(row[k])is not int or row[k]<1 for k in ("cpus","memory_gib","walltime_minutes")):
            raise ValueError("positive resource budgets required")
    return spec

def _script_text(plan,path,sha,name):
    r=plan["resources"][name]; hours,minutes=divmod(r["walltime_minutes"],60)
    cmd=shlex.join([plan["python"],"-m","eonmedimage.ai_pipeline.graz_execution","run",str(path),sha,name])
    return "\n".join(["#!/bin/bash",f"#SBATCH --job-name=eon-graz-{name}",
        f"#SBATCH --partition={r['partition']}",f"#SBATCH --cpus-per-task={r['cpus']}",
        f"#SBATCH --mem={r['memory_gib']}G",f"#SBATCH --time={hours:02d}:{minutes:02d}:00",
        "#SBATCH --gres=gpu:1","set -euo pipefail","umask 077",
        f"export OMP_NUM_THREADS={r['cpus']} MKL_NUM_THREADS={r['cpus']}",
        "export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8",
        "exec "+cmd,""])

def create_stage_plan(study,destination,resources,*,resume=None):
    """Generate four immutable job scripts; operator chooses actual sbatch IDs.

    The study has already been initialized in its GPU runtime. All stages
    request one GPU because the current full-study contract checks that
    runtime, even during data preparation. No job submission is performed.
    """
    root,c=_contract(study,probe=False); _resources(resources)
    resume={} if resume is None else resume
    if not isinstance(resume,dict) or set(resume)-{"baseline","topology"} or any(not isinstance(v,str) or not re.fullmatch("[0-9a-f]{64}",v) for v in resume.values()):
        raise ValueError("explicit approved resume SHA256 per trainer required")
    dest=Path(destination).absolute()
    if dest.exists() or dest.is_symlink():raise FileExistsError(dest)
    if dest==root or dest.is_relative_to(root): raise ValueError("store plan outside study workspace")
    dest.parent.mkdir(parents=True,exist_ok=True)
    plan={"schema":"eonmedimage.ai.graz-execution.v1","study":str(root),"study_sha256":digest(root/"contract.json"),
          "python":c["python"],"python_sha256":c["python_sha256"],"resources":resources,"resume":resume,
          "dependencies":DEPENDENCIES,"code":_code(),"scope":"local job plan; no sbatch or scientific qualification"}
    with tempfile.TemporaryDirectory(prefix=".study-plan-",dir=dest.parent) as d:
        stage=Path(d)/"plan";stage.mkdir()
        dump_json(stage/"plan.json",plan)
        sha=digest(stage/"plan.json")
        scripts={}
        for name in STAGES:
            (stage/f"{name}.sh").write_bytes(_script_text(plan,dest/"plan.json",sha,name).encode("utf-8"))
            scripts[name]=digest(stage/f"{name}.sh")
        dump_json(stage/"scripts.json",scripts)
        if dest.exists() or dest.is_symlink():raise FileExistsError(dest)
        os.rename(stage,dest)
    return {"plan":str(dest/"plan.json"),"plan_sha256":digest(dest/"plan.json"),"dependencies":DEPENDENCIES,
            "state":"SCRIPTS_CREATED_NOT_SUBMITTED"}

def _plan(path,expected_sha256):
    path=Path(path).absolute()
    if path.is_symlink() or path.parent.is_symlink() or digest(path)!=expected_sha256:raise ValueError("execution plan identity differs")
    p=json.loads(path.read_text())
    if p.get("schema")!="eonmedimage.ai.graz-execution.v1" or p["dependencies"]!=DEPENDENCIES or p["code"]!=_code():
        raise ValueError("execution plan code or dependency contract differs")
    _resources(p["resources"])
    root,c=_contract(p["study"],probe=False)
    if p["study_sha256"]!=digest(root/"contract.json") or p["python"]!=c["python"] or p["python_sha256"]!=digest(p["python"]):
        raise ValueError("study or interpreter changed")
    ledger=path.parent/"scripts.json"
    if ledger.is_symlink():raise ValueError("unsafe job script ledger")
    scripts=json.loads(ledger.read_text())
    if set(scripts)!=set(STAGES):raise ValueError("job script ledger differs")
    for name in STAGES:
        script=path.parent/f"{name}.sh"
        if script.is_symlink() or digest(script)!=scripts[name] or script.read_bytes()!=_script_text(p,path,expected_sha256,name).encode("utf-8"):
            raise ValueError("job script identity differs")
    return p,root,c

def stage_status(plan,expected_sha256):
    """Read-only artifact status; no GPU probe, training or inference."""
    p,root,c=_plan(plan,expected_sha256)
    rows={}
    try:
        data_sha=_check_data(root,c)
        rows["data"]={"state":"ARTIFACTS_CHECKED","receipt_sha256":data_sha}
    except Exception as exc:
        rows["data"]={"state":"MISSING_OR_INVALID","error_type":type(exc).__name__}
        data_sha=None
    for stage,name in zip(("baseline","topology"),TRAINERS):
        if data_sha is None:rows[stage]={"state":"BLOCKED_DATA"};continue
        try:
            rows[stage]={"state":"ARTIFACTS_CHECKED","receipt_sha256":_check_trained(root,c,name,data_sha)}
        except Exception as exc:rows[stage]={"state":"MISSING_OR_INVALID","error_type":type(exc).__name__}
    if all(rows[k]["state"]=="ARTIFACTS_CHECKED" for k in ("baseline","topology")):
        result=root/"study-result.json"
        rows["evaluate"]={"state":"RESULT_PRESENT_REQUIRES_INDEPENDENT_AUDIT" if result.is_file() and not result.is_symlink() else "READY"}
    else:rows["evaluate"]={"state":"BLOCKED_TRAINING"}
    return {"stages":rows,"scope":"artifact status only; no accuracy or scheduler claim"}

def execute_stage(plan,expected_sha256,stage):
    """Execute exactly one frozen stage. Complete stages are verified/reused."""
    if stage not in STAGES:raise ValueError("unknown stage")
    p,root,c=_plan(plan,expected_sha256)
    if not Path(sys.executable).samefile(p["python"]):raise ValueError("run with frozen interpreter")
    lock=root/"ORCHESTRATION.lock"
    with lock.open("x") as stream:stream.write(str(os.getpid()))
    try:
        if any((root/k).exists() or (root/k).is_symlink() for k in ("DATA.lock","TRAIN.lock","EVAL.lock")):
            raise ValueError("study already active; do not steal a lock")
        if stage=="data":
            r=prepare_data(root,reuse=True)
            _check_data(root,c)
        else:
            data_sha=_check_data(root,c)
            if stage in ("topology","evaluate"):_check_trained(root,c,TRAINERS[0],data_sha)
            if stage=="evaluate":
                _check_trained(root,c,TRAINERS[1],data_sha)
                # A completed study result is not rerun, even when it
                # fails scientific gates. Recheck raw evidence instead.
                r=evaluate_study(root,reuse=True,verify_only=(root/"study-result.json").is_file())
            else:
                name=TRAINERS[0 if stage=="baseline" else 1]
                r=run_trainer(root,name,resume_checkpoint_sha256=p["resume"].get(stage))
                _check_trained(root,c,name,data_sha)
        return {"stage":stage,"result":r,"scope":"local stage execution; distinguish scientific gates from execution"}
    finally:lock.unlink(missing_ok=True)

def main():
    import argparse
    q=argparse.ArgumentParser();sub=q.add_subparsers(dest="command",required=True)
    p=sub.add_parser("plan");p.add_argument("study");p.add_argument("resources");p.add_argument("output");p.add_argument("--resume-json")
    for name in ("status","run"):
        a=sub.add_parser(name);a.add_argument("plan");a.add_argument("sha256")
        if name=="run":a.add_argument("stage",choices=STAGES)
    a=q.parse_args()
    if a.command=="plan":r=create_stage_plan(a.study,a.output,json.loads(Path(a.resources).read_text()),
        resume=json.loads(Path(a.resume_json).read_text()) if a.resume_json else None)
    elif a.command=="status":r=stage_status(a.plan,a.sha256)
    else:r=execute_stage(a.plan,a.sha256,a.stage)
    print(json.dumps(r,allow_nan=False))
    return 2 if a.command=="run" and a.stage=="evaluate" and not r["result"]["passed"] else 0
if __name__=="__main__":raise SystemExit(main())
