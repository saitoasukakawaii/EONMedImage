"""Generate local Slurm submission scripts; no network or implicit submission."""
import json
import re
import shlex
import sys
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
    lines+=["set -euo pipefail",f"export OMP_NUM_THREADS={cpus}","export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8", "umask 077","exec "+command]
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
    if digest(sys.executable)!=r["python_sha256"]: raise ValueError("running interpreter differs from declared job")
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


def create_ablation_jobs(destination,*,manifest,python,common_config,variants,resources):
    """Freeze variants, hold data/split, epochs and sampling fixed.

    For nnU-Net variants specify only the trainer name. For local patch
    variants specify model and loss; the common policy holds other controls.
    """
    import copy
    from .dataset import load_manifest
    if not isinstance(variants,dict) or len(variants)<2 or "baseline" not in variants:
        raise ValueError("baseline and at least one named variant required")
    if any(not isinstance(n,str) or not re.fullmatch("[A-Za-z][A-Za-z0-9_-]{0,48}",n) for n in variants):
        raise ValueError("invalid variant name")
    common=json.loads(Path(common_config).read_text())
    cases=load_manifest(manifest,verify=False)
    if not all(any(c.split==s for c in cases) for s in ("train","validation","test")):
        raise ValueError("all three splits required")
    kind=resources.get("kind","patches")
    configs={}
    for name,v in variants.items():
        config=copy.deepcopy(common)
        if kind=="nnunet":
            if set(v)!={"trainer"} or v["trainer"] not in ("nnUNetTrainer","nnUNetTrainerEONTopology"):
                raise ValueError("only Trainer may vary in nnU-Net comparison")
            config["trainer"]=v["trainer"]
        else:
            if set(v)!={"model","loss"} or v["model"].get("classes")!=common["model"]["classes"]:
                raise ValueError("only architecture/loss may vary; class vocabulary fixed")
            config["model"]=v["model"]; config["policy"]["loss"]=v["loss"]
        configs[name]=config
    root=Path(destination).absolute()
    if root.exists() or root.is_symlink(): raise FileExistsError(root)
    root.mkdir(parents=True)
    rows={}
    for name,cfg in configs.items():
        p=root/f"{name}.json"; dump_json(p,cfg)
        job=create_training_job(root/f"{name}-job",python=python,manifest=manifest,
                                configuration=p,run_dir=root/f"{name}-run",**resources)
        rows[name]={"config_sha256":digest(p),"job_sha256":digest(job/"job.json")}
    dump_json(root/"study.json",{"schema":"eonmedimage.ai.ablation-plan.v1","dataset_sha256":digest(manifest),
        "common_config_sha256":digest(common_config),"variants":rows,
        "scope":"local predeclared jobs; not trained or submitted"})
    return root
