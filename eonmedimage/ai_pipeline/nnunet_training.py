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
                 preprocess_executable,train_executable,device="cuda",timeout_s=86400,trainer="nnUNetTrainer"):
    """Use a dedicated run root, explicit group fold, no held-out labels in training.

    The default upstream trainer or the explicit EONTopology trainer is used.
    No pretrained weights are silently injected.
    """
    if device not in ("cpu","cuda","mps") or type(timeout_s)is not int or not 1<=timeout_s<=604800:
        raise ValueError("invalid training device or time budget")
    if trainer not in ("nnUNetTrainer","nnUNetTrainerEONTopology"):
        raise ValueError("unsupported trainer")
    if trainer=="nnUNetTrainerEONTopology" and labels!={"background":0,"true_lumen":1,"false_lumen":2}:
        raise ValueError("topology trainer requires explicit TL/FL labels")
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
        extension=None
        if trainer=="nnUNetTrainerEONTopology":
            from importlib.util import find_spec
            ext=Path(__file__).resolve().parents[1]/"nnunet_ext"
            extension=ext/"nnUNetTrainerEONTopology.py"
            if not extension.is_file(): raise ValueError("missing installed external trainer")
            # Upstream needs external trainer discovery. Use this dedicated
            # path, not arbitrary site-package changes or inherited extensions.
            env["nnUNet_extTrainer"]=str(ext)
            env["nnUNet_compile"]="false"
            commands[1]+=["-tr",trainer]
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
        model=results/dataset/f"{trainer}__nnUNetPlans__3d_fullres"
        checkpoint=model/"fold_0"/"checkpoint_final.pth"
        if not checkpoint.is_file(): raise ValueError("training did not produce final checkpoint")
        result={"schema":"eonmedimage.ai.nnunet-training.v1","state":"TRAINED_NOT_HELD_OUT_QUALIFIED",
                "dataset_sha256":digest(manifest),"fold_sha256":expected,
                "model_folder":model.relative_to(dest).as_posix(),"asset_sha256":inventory_digest(model),
                "trainer":trainer,"trainer_source_sha256":digest(extension) if extension else None,
                "checkpoint_sha256":digest(checkpoint),"executables_sha256":[digest(x) for x in executables],
                "scope":"upstream nnU-Net training only; independent test qualification required"}
        dump_json(receipt,result); return result
    except Exception as exc:
        dump_json(receipt,{"state":"FAILED","error_type":type(exc).__name__,"scope":"local training; inspect local logs"})
        raise
