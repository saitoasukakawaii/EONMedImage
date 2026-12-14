"""Explicit homogeneous multi-node Slurm launcher for frozen trainers.

Generates scripts and launches only inside an operator-allocated job.
No sbatch, automatic requeue, guessed master port or hidden retries.
"""
import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile

from ..exchange.bundle import digest
from .native_pair import archive_pair

SCHEMA="eonmedimage.ai.multinode-job.v1"


def _read(p):
    p=Path(p)
    if p.is_symlink() or not p.is_file():
        raise ValueError("regular local JSON required")
    return json.loads(p.read_text(encoding="utf-8"))


def _freeze(spec):
    spec=Path(spec).absolute(); sha=digest(spec); d=_read(spec)
    fields={"schema","kind","workspace","contract_sha256","partition","cpus_per_rank",
            "memory_gib_per_node","walltime_minutes","master_port","max_epochs"}
    if (set(d)!=fields or d["schema"]!=SCHEMA or d["kind"] not in ("hpc2","fsdp")
            or not Path(d["workspace"]).is_absolute() or not re.fullmatch(r"[0-9a-f]{64}",d["contract_sha256"])
            or not re.fullmatch(r"[A-Za-z0-9_.-]+",d["partition"])
            or any(type(d[k]) is not int or d[k]<1 for k in (
                "cpus_per_rank","memory_gib_per_node","walltime_minutes","max_epochs"))
            or type(d["master_port"]) is not int or not 1024<=d["master_port"]<=65535):
        raise ValueError("explicit bounded multi-node allocation required")
    root=Path(d["workspace"])
    if root.is_symlink() or digest(root/"contract.json")!=d["contract_sha256"]:
        raise ValueError("frozen workspace identity differs")
    c=_read(root/"contract.json")
    if d["kind"]=="hpc2" and c["schema"]=="eonmedimage.ai.partial-hpc.v2":
        e=c["policy"]["execution"]
        module="eonmedimage.ai_pipeline.partial_hpc_pipeline"
    elif d["kind"]=="fsdp" and c["schema"]=="eonmedimage.ai.fsdp-development.v1.contract":
        e=c["source_contract"]["policy"]["execution"]
        module="eonmedimage.ai_pipeline.fsdp_development"
    else:
        raise ValueError("workspace schema and launcher kind differ")
    if (e["nodes"]<2 or e["nodes"]*e["ranks_per_node"]!=e["world_size"]
            or e["device"] not in ("cpu","cuda")):
        raise ValueError("explicit homogeneous multi-node trainer required")
    if digest(spec)!=sha:
        raise ValueError("job spec changed")
    return {"schema":SCHEMA+".plan","spec":str(spec),"spec_sha256":sha,"policy":d,
            "nodes":e["nodes"],"ranks_per_node":e["ranks_per_node"],"device":e["device"],"module":module,
            "python":sys.executable,"python_sha256":digest(sys.executable),"implementation_sha256":digest(Path(__file__))}


def _script(root,sha,p):
    d=p["policy"]; n=p["nodes"]; ranks=p["ranks_per_node"]
    cpus=ranks*d["cpus_per_rank"]; h,m=divmod(d["walltime_minutes"],60)
    lines=["#!/bin/bash",f"#SBATCH --nodes={n}",f"#SBATCH --ntasks={n}","#SBATCH --ntasks-per-node=1",
           f"#SBATCH --partition={d['partition']}",f"#SBATCH --cpus-per-task={cpus}",
           f"#SBATCH --mem={d['memory_gib_per_node']}G",f"#SBATCH --time={h:02d}:{m:02d}:00",
           "#SBATCH --no-requeue"]
    if p["device"]=="cuda":
        lines.append(f"#SBATCH --gres=gpu:{ranks}")
    lines+=["set -euo pipefail","umask 077",
            "exec "+shlex.join([p["python"],"-m","eonmedimage.ai_pipeline.multinode_job","launch",str(root),sha]),""]
    return "\n".join(lines).encode("utf-8")


def create(spec,destination):
    p=_freeze(spec); root=Path(destination).absolute()
    workspace=Path(p["policy"]["workspace"]).resolve()
    if root.exists() or root.is_symlink() or root.resolve().is_relative_to(workspace) or workspace.is_relative_to(root.resolve()):
        raise ValueError("separate new job ledger required")
    root.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".multi-job-",dir=root.parent) as tmp:
        stage=Path(tmp)/"plan"; stage.mkdir()
        sha=archive_pair(stage/"plan.json",p)
        (stage/"submit.sh").write_bytes(_script(root,sha,p))
        os.rename(stage,root)
    return {"state":"FROZEN_NOT_SUBMITTED","plan_sha256":sha,"nodes":p["nodes"],"ranks_per_node":p["ranks_per_node"]}


def _plan(root,sha):
    root=Path(root).absolute()
    if root.is_symlink() or digest(root/"plan.json")!=sha:
        raise ValueError("job plan identity differs")
    p=_read(root/"plan.json")
    if p!=_freeze(p["spec"]) or (root/"submit.sh").is_symlink() or (root/"submit.sh").read_bytes()!=_script(root,sha,p):
        raise ValueError("frozen job or script differs")
    return root,p


def _status(p):
    d=p["policy"]
    if d["kind"]=="hpc2":
        from .partial_hpc_pipeline import status
    else:
        from .fsdp_development import status
    return status(d["workspace"],d["contract_sha256"])


def _allocation(p):
    n=p["nodes"]; ranks=p["ranks_per_node"]; d=p["policy"]
    if (not re.fullmatch(r"[1-9][0-9]*",os.environ.get("SLURM_JOB_ID",""))
            or os.environ.get("SLURM_JOB_NUM_NODES")!=str(n)
            or int(os.environ.get("SLURM_CPUS_PER_TASK","0"))!=ranks*d["cpus_per_rank"]
            or not os.environ.get("SLURM_JOB_NODELIST")):
        raise ValueError("actual Slurm allocation differs from plan")
    hosts=subprocess.check_output(["scontrol","show","hostnames",os.environ["SLURM_JOB_NODELIST"]],
                                  text=True,timeout=30).split()
    if len(hosts)!=n or len(set(hosts))!=n or any(not re.fullmatch(r"[A-Za-z0-9_.-]+",h) for h in hosts):
        raise ValueError("allocation host list differs")
    return hosts[0]


def _node_command(p,master,node):
    d=p["policy"]
    if type(node) is not int or not 0<=node<p["nodes"] or not re.fullmatch(r"[A-Za-z0-9_.-]+",master):
        raise ValueError("explicit allocated master and node rank required")
    return [p["python"],"-m","torch.distributed.run","--nnodes",str(p["nodes"]),
            "--nproc-per-node",str(p["ranks_per_node"]),"--node-rank",str(node),
            "--master-addr",master,"--master-port",str(d["master_port"]),"--max-restarts","0",
            "-m",p["module"],"run",d["workspace"],d["contract_sha256"],"--max-epochs",str(d["max_epochs"])]


def launch(root,sha):
    root,p=_plan(root,sha)
    before=_status(p)
    if before["state"]=="DEVELOPMENT_EXPORT_CHECKED":
        return before
    if before["state"] not in ("PARTIAL_OR_FROZEN",):
        raise ValueError("workspace is locked or not ready")
    master=_allocation(p)
    lock=root/"LAUNCH.lock"
    with lock.open("x") as f:
        f.write(os.environ["SLURM_JOB_ID"])
    try:
        job=os.environ["SLURM_JOB_ID"]; d=p["policy"]
        receipt=root/("allocation-"+job+".json")
        if receipt.exists(): raise ValueError("allocation already launched; no implicit retry")
        archive_pair(receipt,{"plan_sha256":sha,"job_id":job,"state":"LAUNCHED_NOT_QUALIFIED"})
        cmd=["srun","--nodes",str(p["nodes"]),"--ntasks",str(p["nodes"]),"--ntasks-per-node","1",
             "--kill-on-bad-exit=1","--cpu-bind=cores",p["python"],"-m",
             "eonmedimage.ai_pipeline.multinode_job","node",str(root),sha,master]
        env={**os.environ,"OMP_NUM_THREADS":str(d["cpus_per_rank"]),"MKL_NUM_THREADS":str(d["cpus_per_rank"]),
             "HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","CUBLAS_WORKSPACE_CONFIG":":4096:8"}
        subprocess.run(cmd,check=True,env=env)
        return _status(p)
    finally:
        lock.unlink(missing_ok=True)


def node(root,sha,master):
    root,p=_plan(root,sha)
    if master!=_allocation(p) or not (root/"LAUNCH.lock").is_file() or (root/"LAUNCH.lock").read_text()!=os.environ["SLURM_JOB_ID"]:
        raise ValueError("node not bound to current allocation launcher")
    cmd=_node_command(p,master,int(os.environ["SLURM_NODEID"]))
    subprocess.run(cmd,check=True)


def main(argv=None):
    q=argparse.ArgumentParser(description=__doc__); sub=q.add_subparsers(dest="command",required=True)
    a=sub.add_parser("plan"); a.add_argument("spec"); a.add_argument("output")
    for k in ("launch","node"):
        a=sub.add_parser(k); a.add_argument("root"); a.add_argument("sha256")
        if k=="node": a.add_argument("master")
    a=q.parse_args(argv)
    if a.command=="node": node(a.root,a.sha256,a.master); return 0
    r=create(a.spec,a.output) if a.command=="plan" else launch(a.root,a.sha256)
    print(json.dumps(r,allow_nan=False)); return 0


if __name__=="__main__":
    raise SystemExit(main())
