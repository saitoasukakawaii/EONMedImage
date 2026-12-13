"""Prospective public Graz benchmark, with frozen patient groups and shared plans.

The full experiment is deliberately separate from a reduced CPU pilot.
No private data, trained weights or per-voxel predictions are published.
"""
import json,os,re,subprocess
from pathlib import Path
import numpy as np
from ..exchange.bundle import digest,dump_json
from .contracts import inventory_digest
from .dataset import load_manifest,export_nnunet
from .graz import REV
from .graz_cohort import import_full_graz
from .runtime import probe_runtime
from .nnunet_checkpoint import find_checkpoint,check_final,final_receipt,resume_candidate

# Freeze without inspecting outcome, anatomy, image quality, or model performance.
# Pilot is confined to development patients; final held-out cases are never
# scored by the pilot.
FULL_SPLIT={"train":[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24],
            "validation":[25,26,27,28,29,30,31,32],"test":[33,34,35,36,37,38,39,40]}
PILOT_SPLIT={"train":[2],"validation":[25],"test":[27,28]}
LABELS={"background":0,"true_lumen":1,"false_lumen":2}
TRAINERS=("nnUNetTrainer","nnUNetTrainerEONTopology")

def prepare_study(destination,*,python,preprocess_executable,train_executable,
                  spacing_mm=1.2,gpu_memory_gib=16,preprocess_workers=2,timeout_s=86400,
                  overlap_policy="reject",reuse=False,device="cuda:0",min_dice=0.8,
                  max_image_bytes=800_000_000,max_voxels=300_000_000):
    """Preflight and freeze full prospective study. No training is launched here."""
    if not np.isfinite([spacing_mm,gpu_memory_gib]).all() or spacing_mm<=0 or gpu_memory_gib<4:
        raise ValueError("positive explicit isotropic spacing and GPU budget required")
    if device!="cuda:0" or type(preprocess_workers)is not int or preprocess_workers<1 or type(timeout_s)is not int or not 1<=timeout_s<=604800:
        raise ValueError("explicit single visible CUDA device and resource policy required")
    if overlap_policy not in ("reject","true_lumen_wins"): raise ValueError("explicit mask overlap policy required")
    if not np.isfinite(min_dice) or not 0<=min_dice<=1: raise ValueError("explicit frozen Dice threshold required")
    if any(type(x)is not int or x<=0 for x in (max_image_bytes,max_voxels)): raise ValueError("positive import budgets required")
    py=Path(python).absolute(); executables=[Path(x).absolute() for x in (preprocess_executable,train_executable)]
    if not py.is_file() or any(not p.is_file() for p in executables): raise ValueError("installed runtime executables required")
    ext=Path(__file__).resolve().parents[1]/"nnunet_ext"/"nnUNetTrainerEONTopology.py"
    runtime=probe_runtime(py,device,packages=["nnunetv2","SimpleITK"])
    if runtime["hardware"]["memory_bytes"]<gpu_memory_gib*1024**3:
        raise ValueError("planned GPU memory exceeds visible device capacity")
    # Bind the executable/runtime identities and implementation, not an inferred GPU reservation.
    contract={"schema":"eonmedimage.ai.graz-study.v1","revision":REV,"split":FULL_SPLIT,
        "labels":LABELS,"trainers":list(TRAINERS),"plans_name":"EONIsoPlans","dataset_id":101,"dataset_name":"GrazTLFL",
        "spacing_mm":float(spacing_mm),"gpu_memory_gib":float(gpu_memory_gib),"preprocess_workers":preprocess_workers,
        "timeout_s":timeout_s,"overlap_policy":overlap_policy,"device":device,"runtime":runtime,
        "min_dice":float(min_dice),"max_image_bytes":max_image_bytes,"max_voxels":max_voxels,
        "python":str(py),"python_sha256":digest(py),"preprocess_executable":str(executables[0]),
        "preprocess_sha256":digest(executables[0]),"train_executable":str(executables[1]),
        "train_sha256":digest(executables[1]),"trainer_sha256":digest(ext),
        "loss_sha256":digest(Path(__file__).with_name("vascular_loss.py")),
        "implementation_sha256":digest(__file__),"checkpoint_implementation_sha256":digest(Path(__file__).with_name("nnunet_checkpoint.py")),
        "evaluation_implementation_sha256":digest(Path(__file__).with_name("nnunet_evaluation.py"))}
    root=Path(destination).absolute()
    if root.is_symlink(): raise ValueError("unsafe study directory")
    if root.exists():
        if not reuse or any(p.is_symlink() for p in root.iterdir()) or json.loads((root/"contract.json").read_text())!=contract:
            raise ValueError("study contract differs; use new root")
    else:
        root.mkdir(parents=True); dump_json(root/"contract.json",contract)
    return root

def _contract(root,*,probe=True):
    root=Path(root).absolute()
    if root.is_symlink() or any(p.is_symlink() for p in root.iterdir()): raise ValueError("unsafe study directory")
    c=json.loads((root/"contract.json").read_text())
    if c.get("schema")!="eonmedimage.ai.graz-study.v1" or c["split"]!=FULL_SPLIT or c["labels"]!=LABELS or c["trainers"]!=list(TRAINERS) or c["revision"]!=REV:
        raise ValueError("study identity mismatch")
    for path,key in ((c["python"],"python_sha256"),(c["preprocess_executable"],"preprocess_sha256"),(c["train_executable"],"train_sha256"),
                     (__file__,"implementation_sha256"),(Path(__file__).with_name("vascular_loss.py"),"loss_sha256"),
                     (Path(__file__).resolve().parents[1]/"nnunet_ext"/"nnUNetTrainerEONTopology.py","trainer_sha256")):
        if digest(path)!=c[key]: raise ValueError("study software changed")
    if c["checkpoint_implementation_sha256"]!=digest(Path(__file__).with_name("nnunet_checkpoint.py")):
        raise ValueError("checkpoint implementation changed")
    if c["evaluation_implementation_sha256"]!=digest(Path(__file__).with_name("nnunet_evaluation.py")):
        raise ValueError("evaluation implementation changed")
    if probe and probe_runtime(c["python"],c["device"],packages=["nnunetv2","SimpleITK"])!=c["runtime"]:
        raise ValueError("study runtime identity changed")
    return root,c

def _env(root):
    env=os.environ.copy()
    env.update({"nnUNet_raw":str(root/"export"),"nnUNet_preprocessed":str(root/"preprocessed"),
                "nnUNet_results":str(root/"results"),"nnUNet_extTrainer":str(Path(__file__).resolve().parents[1]/"nnunet_ext"),
                "nnUNet_compile":"false","HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1"})
    return env

def _same_split(manifest):
    actual={s:[] for s in FULL_SPLIT}
    for case in load_manifest(manifest):
        if not re.fullmatch(r"Graz_\d{2}",case.id) or case.group!=case.id: raise ValueError("expected one public case per patient")
        actual[case.split].append(int(case.id[-2:]))
    if {k:sorted(v) for k,v in actual.items()}!=FULL_SPLIT: raise ValueError("full prospective patient split changed")

def _execute(argv,root,log,c):
    with log.open("x",encoding="utf-8") as stream:
        subprocess.run(argv,cwd=root,env=_env(root),stdout=stream,stderr=subprocess.STDOUT,
                       timeout=c["timeout_s"],check=True)

def prepare_data(directory,*,reuse=False):
    """Download/verify 40 cases and create ONE common isotropic nnU-Net plan."""
    root,c=_contract(directory)
    lock=root/"DATA.lock"
    with lock.open("x") as f: f.write(str(os.getpid()))
    try:
        dataset=root/"graz"; receipt=root/"data-receipt.json"
        if receipt.exists():
            if not reuse: raise FileExistsError(receipt)
            r=json.loads(receipt.read_text())
            manifest=dataset/"dataset.json"; _same_split(manifest)
            if r["contract_sha256"]!=digest(root/"contract.json") or r["dataset_sha256"]!=digest(manifest) or r["export_sha256"]!=inventory_digest(root/"export"):
                raise ValueError("prepared data changed")
            _check_preprocessed(root,r)
            return {**r,"reused":True}
        outcome=import_full_graz(FULL_SPLIT,dataset,overlap_policy=c["overlap_policy"],reuse=reuse and dataset.exists(),max_image_bytes=c["max_image_bytes"],max_voxels=c["max_voxels"])
        if not outcome["passed"]: raise ValueError("full Graz import incomplete")
        manifest=dataset/"dataset.json"; _same_split(manifest)
        # Preserve a verified raw export if preprocessing was interrupted.
        # Never overwrite or trust partial native preprocessing products.
        export=root/"export"; export_receipt=root/"export-inventory.json"
        if export.exists() or export.is_symlink():
            if not reuse or export.is_symlink() or not export_receipt.is_file() or export_receipt.is_symlink():
                raise ValueError("existing export lacks an approved frozen inventory")
            saved=json.loads(export_receipt.read_text())
            if saved!={"dataset_sha256":digest(manifest),"export_sha256":inventory_digest(export)}:
                raise ValueError("existing export identity changed")
            if json.loads((export/"receipt.json").read_text())["dataset_manifest_sha256"]!=digest(manifest):
                raise ValueError("export source manifest differs")
        else:
            if export_receipt.exists() or export_receipt.is_symlink():
                raise ValueError("orphan export inventory; inspect locally")
            export_nnunet(manifest,export,dataset_id=c["dataset_id"],name=c["dataset_name"],labels=LABELS,channel_name="CT")
            dump_json(export_receipt,{"dataset_sha256":digest(manifest),"export_sha256":inventory_digest(export)})
        for directory in (root/"preprocessed",root/"results"):
            if directory.is_symlink() or (directory.exists() and (not directory.is_dir() or any(directory.iterdir()))):
                raise ValueError("partial native preprocessing/results: stop the old job, inspect and archive explicitly; verified export retained")
            directory.mkdir(exist_ok=True)
        argv=[c["preprocess_executable"],"-d",str(c["dataset_id"]),"--verify_dataset_integrity",
              "-overwrite_target_spacing",*[str(c["spacing_mm"])]*3,
              "-overwrite_plans_name",c["plans_name"],"-gpu_memory_target",str(c["gpu_memory_gib"]),
              "-c","3d_fullres","-np",str(c["preprocess_workers"]),"-npfp",str(c["preprocess_workers"])]
        attempt=1
        while (root/f"preprocess-attempt-{attempt:04d}.log").exists(): attempt+=1
        _execute(argv,root,root/f"preprocess-attempt-{attempt:04d}.log",c)
        ds=f"Dataset{c['dataset_id']:03d}_{c['dataset_name']}"
        pre=root/"preprocessed"/ds
        plans=json.loads((pre/(c["plans_name"]+".json")).read_text())
        spacing=np.asarray(plans["configurations"]["3d_fullres"]["spacing"],float)
        if spacing.shape!=(3,) or not np.allclose(spacing,c["spacing_mm"],rtol=0,atol=1e-6):
            raise ValueError("actual plan does not use shared isotropic spacing")
        fold=pre/"splits_final.json"
        if fold.exists() or fold.is_symlink(): raise ValueError("unexpected existing fold; do not overwrite")
        import shutil
        shutil.copyfile(root/"export"/"splits_final.json",fold)
        # Save an inventory of the original prepared files. Upstream can add
        # derived unpack/cache files; it may not modify the original inputs.
        original={p.relative_to(root/"preprocessed").as_posix():digest(p)
                  for p in sorted((root/"preprocessed").rglob("*")) if p.is_file()}
        dump_json(root/"preprocessed-inventory.json",original)
        r={"state":"DATA_READY_NOT_TRAINED","contract_sha256":digest(root/"contract.json"),
           "dataset_sha256":digest(manifest),"preprocessed_sha256":inventory_digest(root/"preprocessed"),
           "export_sha256":inventory_digest(root/"export"),"inventory_sha256":digest(root/"preprocessed-inventory.json"),"fold_sha256":digest(fold),
           "plan_sha256":digest(pre/(c["plans_name"]+".json")),"spacing_mm":spacing.tolist(),"cases":40}
        dump_json(receipt,r); return r
    finally: lock.unlink(missing_ok=True)

def _check_preprocessed(root,data):
    path=root/"preprocessed-inventory.json"
    if digest(path)!=data["inventory_sha256"]: raise ValueError("preprocessed inventory changed")
    inventory=json.loads(path.read_text())
    if not inventory: raise ValueError("empty preprocessed inventory")
    for name,sha in inventory.items():
        p=Path(name); target=root/"preprocessed"/p
        if p.is_absolute() or ".." in p.parts or not target.is_file() or target.is_symlink() or not target.resolve().is_relative_to((root/"preprocessed").resolve()) or digest(target)!=sha:
            raise ValueError("frozen preprocessed asset changed")

def run_trainer(directory,trainer,*,resume_checkpoint_sha256=None):
    """Execute one full upstream trainer on identical data and frozen plan.

    Explicit continuation only. Completed variants are checked and reused.
    A checkpoint present without a matching final receipt never counts as passed.
    """
    root,c=_contract(directory)
    if trainer not in TRAINERS: raise ValueError("unknown benchmark trainer")
    ds=f"Dataset{c['dataset_id']:03d}_{c['dataset_name']}"
    pre=root/"preprocessed"/ds
    data=json.loads((root/"data-receipt.json").read_text())
    manifest=root/"graz"/"dataset.json"
    if data["contract_sha256"]!=digest(root/"contract.json") or data["dataset_sha256"]!=digest(manifest) or data["fold_sha256"]!=digest(pre/"splits_final.json") or data["plan_sha256"]!=digest(pre/(c["plans_name"]+".json")):
        raise ValueError("shared preprocessing identity changed")
    _same_split(manifest)
    _check_preprocessed(root,data)
    model=root/"results"/ds/f"{trainer}__{c['plans_name']}__3d_fullres"
    receipt=root/f"{trainer}.json"
    lock=root/"TRAIN.lock"
    with lock.open("x") as f: f.write(str(os.getpid()))
    try:
        if receipt.exists():
            r=json.loads(receipt.read_text())
            if r.get("state")!="TRAINED_NOT_HELD_OUT_QUALIFIED" or r["data_receipt_sha256"]!=digest(root/"data-receipt.json") or r["asset_sha256"]!=inventory_digest(model):
                raise ValueError("trained variant receipt mismatch")
            check_final(model/"fold_0",r)
            return {**r,"reused":True}
        fold_dir=model/"fold_0"
        if find_checkpoint(fold_dir,"checkpoint_final",required=False) is not None: raise ValueError("unqualified final checkpoint; inspect locally")
        argv=[c["train_executable"],str(c["dataset_id"]),"3d_fullres","0","-device","cuda","-tr",trainer,"-p",c["plans_name"]]
        if model.exists():
            if not resume_checkpoint_sha256: raise ValueError("explicit verified resume checkpoint required; no cold restart")
            resume_candidate(fold_dir,resume_checkpoint_sha256,python=c["python"])
            argv.append("-c")
        elif resume_checkpoint_sha256: raise ValueError("no existing run to continue")
        attempt=1
        while (root/f"{trainer}-attempt-{attempt:04d}.log").exists(): attempt+=1
        _execute(argv,root,root/f"{trainer}-attempt-{attempt:04d}.log",c)
        final=final_receipt(fold_dir)
        if digest(pre/"splits_final.json")!=data["fold_sha256"] or digest(pre/(c["plans_name"]+".json"))!=data["plan_sha256"]:
            raise ValueError("final model/plan/fold gate failed")
        _check_preprocessed(root,data)
        r={"state":"TRAINED_NOT_HELD_OUT_QUALIFIED","trainer":trainer,"data_receipt_sha256":digest(root/"data-receipt.json"),
           **final,"asset_sha256":inventory_digest(model),"model_folder":model.relative_to(root).as_posix(),
           "scope":"actual upstream nnU-Net training; no independent accuracy claim"}
        dump_json(receipt,r); return r
    finally: lock.unlink(missing_ok=True)


def evaluate_study(directory,*,reuse=False,verify_only=False):
    """Only score the frozen final eight cases after BOTH training runs finish.

    The test gate is frozen before preprocessing, not selected by the results.
    All failures remain visible. There is no inference fallback or model selection.
    """
    from .contracts import ModelSpec
    from .cohort import run_cohort
    from .experiments import compare_studies
    from .nnunet_evaluation import RawNNUNetEvidenceBackend
    import sys
    root,c=_contract(directory,probe=not verify_only)
    if not verify_only and not Path(sys.executable).samefile(c["python"]):
        raise ValueError("evaluate with the frozen nnU-Net interpreter")
    data=json.loads((root/"data-receipt.json").read_text())
    manifest=root/"graz"/"dataset.json"
    if data["contract_sha256"]!=digest(root/"contract.json") or data["dataset_sha256"]!=digest(manifest):
        raise ValueError("study data identity changed")
    _same_split(manifest); _check_preprocessed(root,data)
    # Require both completed trained models before any final test inference.
    docs={}
    for name in TRAINERS:
        r=json.loads((root/f"{name}.json").read_text())
        if r.get("state")!="TRAINED_NOT_HELD_OUT_QUALIFIED" or r.get("trainer")!=name or r.get("data_receipt_sha256")!=digest(root/"data-receipt.json"):
            raise ValueError("both trained variant receipts required")
        model=(root/r["model_folder"]).resolve()
        if not model.is_relative_to((root/"results").resolve()) or inventory_digest(model)!=r["asset_sha256"] :
            raise ValueError("trained checkpoint changed")
        checkpoint=check_final(model/"fold_0",r)
        spec=ModelSpec("nnunet",name,c["plans_name"],r["asset_sha256"],"CT_BODY",(1,2),(1,2))
        docs[name]={"model":spec.to_dict(),"config":{"model_folder":str(model),"folds":[0],"checkpoint_name":checkpoint.name}}
    lock=root/"EVAL.lock"
    with lock.open("x") as f: f.write(str(os.getpid()))
    try:
        if not verify_only:
            os.environ.update({k:v for k,v in _env(root).items() if k.startswith("nnUNet") or k in ("HF_HUB_OFFLINE","TRANSFORMERS_OFFLINE")})
        reports={}
        for name,doc in docs.items():
            cfg=root/f"{name}-inference.json"
            if cfg.exists():
                if not (reuse or verify_only) or json.loads(cfg.read_text())!=doc: raise ValueError("inference configuration changed")
            elif verify_only: raise ValueError("missing frozen inference configuration")
            else: dump_json(cfg,doc)
            reports[name]=run_cohort(manifest,cfg,root/f"{name}-test",device=c["device"],
                                    min_dice=c["min_dice"],min_cases=8,min_reference_cases=8,reuse=reuse,verify_only=verify_only,
                                    registry=None if verify_only else RawNNUNetEvidenceBackend())
        paired=compare_studies(manifest,root/f"{TRAINERS[0]}-test",
                               {"topology":root/f"{TRAINERS[1]}-test"},bootstrap_samples=2000,seed=19)
        result={"schema":"eonmedimage.ai.graz-study.result.v1",
                "contract_sha256":digest(root/"contract.json"),"case_count":8,"frozen_min_dice":c["min_dice"],
                "variants":reports,"paired":paired,
                "passed":all(r["passed"] for r in reports.values()) and paired["passed"],
                "scope":"prespecified public TL/FL test comparison; not external or clinical qualification"}
        if not verify_only: dump_json(root/"study-result.json",result)
        return result
    finally: lock.unlink(missing_ok=True)
