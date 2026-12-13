"""Explicit checkpoint adoption and upstream nnU-Net continuation.

An interrupted upstream checkpoint is trusted only after the operator
confirms its local digest. Never restart from scratch on missing checkpoint.
"""
import json,os,subprocess
from pathlib import Path
from ..exchange.bundle import digest,dump_json
from .contracts import inventory_digest
from .dataset import load_manifest
from .nnunet_checkpoint import find_checkpoint,check_final,final_receipt,resume_candidate

def continue_nnunet(manifest,run_dir,*,dataset_id,name,trainer,train_executable,
                    checkpoint_sha256,preprocessed_sha256,fold_sha256,
                    trainer_source_sha256=None,device="cuda",timeout_s=86400,approved=False,python=None):
    if approved is not True or trainer not in ("nnUNetTrainer","nnUNetTrainerEONTopology") or device not in ("cpu","cuda","mps"):
        raise ValueError("explicit local continuation approval and supported trainer/device required")
    import re
    if type(dataset_id)is not int or not 1<=dataset_id<=999 or not isinstance(name,str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}",name):
        raise ValueError("invalid dataset name/id")
    if type(timeout_s)is not int or not 1<=timeout_s<=604800: raise ValueError("invalid timeout")
    root=Path(run_dir).absolute()
    if root.is_symlink() or not root.is_dir() or any(p.is_symlink() for p in root.rglob("*")):
        raise ValueError("unsafe local run")
    lock=root/"CONTINUE.lock"
    with lock.open("x") as f: f.write(str(os.getpid()))
    try:
        load_manifest(manifest)
        ds=f"Dataset{dataset_id:03d}_{name}"
        raw=root/"export"; prep=root/"preprocessed"/ds
        model=root/"results"/ds/f"{trainer}__nnUNetPlans__3d_fullres"
        fold=model/"fold_0"; final=find_checkpoint(fold,"checkpoint_final",required=False)
        exe=Path(train_executable).resolve(strict=True)
        if not exe.is_file(): raise ValueError("installed upstream executable required")
        original=json.loads((raw/"receipt.json").read_text())
        if original["dataset_manifest_sha256"]!=digest(manifest):
            raise ValueError("dataset manifest differs from export")
        if inventory_digest(prep)!=preprocessed_sha256 or digest(prep/"splits_final.json")!=fold_sha256 or digest(raw/"splits_final.json")!=fold_sha256:
            raise ValueError("preprocessing/fold identity mismatch")
        # Actual final checkpoint may be reused only with a matching verified receipt.
        if final is not None:
            r=json.loads((root/"receipt.json").read_text())
            if r.get("state")!="TRAINED_NOT_HELD_OUT_QUALIFIED" or r.get("checkpoint_sha256")!=digest(final) or r.get("asset_sha256")!=inventory_digest(model) or r.get("dataset_sha256")!=digest(manifest) or r.get("fold_sha256")!=fold_sha256 or r.get("trainer")!=trainer:
                raise ValueError("unqualified existing final checkpoint; do not restart")
            check_final(fold,r)
            return {**r,"reused":True}
        latest=resume_candidate(fold,checkpoint_sha256,python=python)
        env=os.environ.copy()
        env.update({"nnUNet_raw":str(raw),"nnUNet_preprocessed":str(root/"preprocessed"),"nnUNet_results":str(root/"results")})
        if trainer=="nnUNetTrainerEONTopology":
            ext=Path(__file__).resolve().parents[1]/"nnunet_ext"
            if digest(ext/"nnUNetTrainerEONTopology.py")!=trainer_source_sha256: raise ValueError("trainer source mismatch")
            env.update({"nnUNet_extTrainer":str(ext),"nnUNet_compile":"false"})
        attempts=root/"continuations"; attempts.mkdir(exist_ok=True)
        index=len(list(attempts.glob("attempt-*")))+1
        attempt=attempts/f"attempt-{index:06d}"; attempt.mkdir()
        receipt={"state":"STARTED","checkpoint_name":latest.name,"checkpoint_sha256":checkpoint_sha256,"dataset_sha256":digest(manifest),
                 "fold_sha256":fold_sha256,"preprocessed_sha256":preprocessed_sha256,"trainer":trainer,
                 "trainer_source_sha256":trainer_source_sha256,"train_executable_sha256":digest(exe)}
        dump_json(attempt/"receipt.json",receipt)
        try:
            with (attempt/"train.log").open("x") as f:
                subprocess.run([str(exe),str(dataset_id),"3d_fullres","0","-device",device,"-tr",trainer,"-c"],
                               cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=timeout_s)
            final=final_receipt(fold)
            if digest(prep/"splits_final.json")!=fold_sha256:
                raise ValueError("missing final checkpoint or changed fold")
            result={"schema":"eonmedimage.ai.nnunet-training.v1","state":"TRAINED_NOT_HELD_OUT_QUALIFIED",
                    "dataset_sha256":digest(manifest),"fold_sha256":fold_sha256,
                    "model_folder":model.relative_to(root).as_posix(),"asset_sha256":inventory_digest(model),
                    "trainer":trainer,"trainer_source_sha256":trainer_source_sha256,**final,
                    "parent_checkpoint_name":latest.name,"parent_checkpoint_sha256":checkpoint_sha256,"train_executable_sha256":digest(exe),
                    "scope":"operator-adopted upstream continuation; independent held-out qualification required"}
            dump_json(root/"receipt.json",result); dump_json(attempt/"receipt.json",result); return result
        except Exception as exc:
            dump_json(attempt/"receipt.json",{**receipt,"state":"FAILED","error_type":type(exc).__name__})
            raise
    finally: lock.unlink(missing_ok=True)
