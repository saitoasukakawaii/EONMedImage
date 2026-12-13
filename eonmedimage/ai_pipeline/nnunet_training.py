"""Run an explicitly installed nnU-Net v2 3D training workflow locally."""
import json
import os
from pathlib import Path
import shutil
import subprocess
from ..exchange.bundle import digest,dump_json
from .contracts import inventory_digest
from .dataset import export_nnunet

def train_nnunet(manifest,destination,*,dataset_id,name,labels,channel_name,
                 preprocess_executable,train_executable,device="cuda",timeout_s=86400):
    """Use a dedicated run root, explicit group fold, no held-out labels in training.

    Training uses the upstream default 3d_fullres trainer. No unsupported
    custom trainer or pretrained weights are silently injected.
    """
    if device not in ("cpu","cuda","mps") or type(timeout_s)is not int or not 1<=timeout_s<=604800:
        raise ValueError("invalid training device or time budget")
    executables=[Path(x).resolve(strict=True) for x in (preprocess_executable,train_executable)]
    if any(not p.is_file() for p in executables): raise ValueError("local executables required")
    dest=Path(destination).absolute()
    if dest.exists() or dest.is_symlink(): raise FileExistsError(dest)
    dest.mkdir(parents=True)
    receipt=dest/"receipt.json"
    try:
        export=export_nnunet(manifest,dest/"export",dataset_id=dataset_id,name=name,labels=labels,channel_name=channel_name)
        pre=dest/"preprocessed"; results=dest/"results"; pre.mkdir(); results.mkdir()
        dataset=f"Dataset{dataset_id:03d}_{name}"
        env=os.environ.copy()
        env.update({"nnUNet_raw":str(export),"nnUNet_preprocessed":str(pre),"nnUNet_results":str(results)})
        commands=[[str(executables[0]),"-d",str(dataset_id),"--verify_dataset_integrity"],
                  [str(executables[1]),str(dataset_id),"3d_fullres","0","-device",device]]
        def execute(argv,log):
            with log.open("x",encoding="utf-8") as f:
                subprocess.run(argv,cwd=dest,env=env,stdout=f,stderr=subprocess.STDOUT,
                               check=True,timeout=timeout_s)
        execute(commands[0],dest/"preprocess.log")
        folder=pre/dataset
        if not folder.is_dir(): raise ValueError("preprocessing did not create expected dataset")
        folds=folder/"splits_final.json"
        if folds.is_symlink(): raise ValueError("unsafe fold file")
        shutil.copyfile(export/"splits_final.json",folds)
        expected=digest(folds)
        execute(commands[1],dest/"train.log")
        if digest(folds)!=expected: raise ValueError("training changed the declared fold")
        model=results/dataset/"nnUNetTrainer__nnUNetPlans__3d_fullres"
        checkpoint=model/"fold_0"/"checkpoint_final.pth"
        if not checkpoint.is_file(): raise ValueError("training did not produce final checkpoint")
        result={"schema":"eonmedimage.ai.nnunet-training.v1","state":"TRAINED_NOT_HELD_OUT_QUALIFIED",
                "dataset_sha256":digest(manifest),"fold_sha256":expected,
                "model_folder":model.relative_to(dest).as_posix(),"asset_sha256":inventory_digest(model),
                "checkpoint_sha256":digest(checkpoint),"executables_sha256":[digest(x) for x in executables],
                "scope":"upstream nnU-Net training only; independent test qualification required"}
        dump_json(receipt,result); return result
    except Exception as exc:
        dump_json(receipt,{"state":"FAILED","error_type":type(exc).__name__,"scope":"local training; inspect local logs"})
        raise
