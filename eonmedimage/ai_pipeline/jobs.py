"""Generate local Slurm submission scripts; no network or implicit submission."""
import json
import re
import shlex
from pathlib import Path
from ..exchange.bundle import digest,dump_json

def create_training_job(destination,*,python,manifest,configuration,run_dir,
                        cpus,memory_gib,gpus,walltime_minutes,partition,device="cuda:0",
                        kind="patches",max_epochs_this_run=None):
    if not all(type(x)is int and x>0 for x in (cpus,memory_gib,walltime_minutes)) or type(gpus)is not int or gpus not in (0,1):
        raise ValueError("explicit positive resources and zero/one GPU required")
    if not isinstance(partition,str) or not re.fullmatch(r"[A-Za-z0-9_.-]+",partition):
        raise ValueError("invalid Slurm partition")
    if kind not in ("patches","nnunet"): raise ValueError("unknown training job")
    if device not in ("cpu","cuda:0") or (device=="cpu")!=(gpus==0):
        raise ValueError("device must match requested resources")
    if kind=="nnunet" and max_epochs_this_run is not None: raise ValueError("upstream nnU-Net epochs managed by its trainer")
    if max_epochs_this_run is not None and (type(max_epochs_this_run)is not int or max_epochs_this_run<1):
        raise ValueError("positive maximum epochs required")
    py=Path(python).absolute(); manifest=Path(manifest).resolve(strict=True); config=Path(configuration).resolve(strict=True)
    if not py.is_file() or not manifest.is_file() or not config.is_file(): raise ValueError("local files required")
    root=Path(destination).absolute(); run=Path(run_dir).absolute()
    if root.exists() or root.is_symlink(): raise FileExistsError(root)
    root.mkdir(parents=True)
    record={"schema":"eonmedimage.ai.training-job.v1","kind":kind,"python":str(py),
        "python_sha256":digest(py),"manifest":str(manifest),"manifest_sha256":digest(manifest),
        "configuration":str(config),"configuration_sha256":digest(config),"run_dir":str(run),
        "device":device,"max_epochs_this_run":max_epochs_this_run}
    dump_json(root/"job.json",record)
    command=shlex.join([str(py),"-m","eonmedimage.ai_pipeline","execute-training-job",str(root/"job.json"),digest(root/"job.json")])
    hours,minutes=divmod(walltime_minutes,60)
    # Slurm directives have validated tokens; shell arguments are individually quoted.
    lines=["#!/bin/bash","#SBATCH --job-name=eon-ai","#SBATCH --partition="+partition,
        f"#SBATCH --cpus-per-task={cpus}",f"#SBATCH --mem={memory_gib}G",f"#SBATCH --time={hours:02d}:{minutes:02d}:00"]
    if gpus: lines.append("#SBATCH --gres=gpu:1")
    lines+=["set -euo pipefail",f"export OMP_NUM_THREADS={cpus}","export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1", "umask 077","exec "+command]
    (root/"submit.sh").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return root

def execute_training_job(job,expected_sha256):
    """Run a predeclared local job; never steal locks or rerun completed epochs."""
    path=Path(job)
    if digest(path)!=expected_sha256: raise ValueError("job specification changed")
    r=json.loads(path.read_text())
    if r.get("schema")!="eonmedimage.ai.training-job.v1" or r["kind"] not in ("patches","nnunet"):
        raise ValueError("unsupported job")
    for k in ("python","manifest","configuration"):
        if digest(r[k])!=r[k+"_sha256"]: raise ValueError("job input identity mismatch")
    if r["kind"]=="patches":
        from .patch_training import train_patches
        return train_patches(r["manifest"],r["configuration"],r["run_dir"],device=r["device"],
                             resume=True,max_epochs_this_run=r["max_epochs_this_run"])
    from .nnunet_training import train_nnunet
    config=json.loads(Path(r["configuration"]).read_text())
    requested="cuda" if r["device"].startswith("cuda:") else "cpu"
    if config.get("device",requested)!=requested: raise ValueError("nnU-Net device conflicts with job resources")
    config["device"]=requested
    return train_nnunet(r["manifest"],r["run_dir"],**config)
