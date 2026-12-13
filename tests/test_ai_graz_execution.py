"""Stage planning and recovery contracts, no remote Slurm or GPU claim."""
import json,sys
from pathlib import Path
import numpy as np
import pytest
from eonmedimage.ai_pipeline import graz_study as gs
from eonmedimage.ai_pipeline import graz_execution as ge
from eonmedimage.ai_pipeline.contracts import ModelSpec,inventory_digest
from eonmedimage.ai_pipeline.cohort import run_cohort
from eonmedimage.ai_pipeline.dataset import load_manifest
from eonmedimage.ai_pipeline.nnunet_checkpoint import final_receipt
from eonmedimage.exchange.bundle import dump_json,digest
from test_ai_box_cascade import _dataset

def _study(tmp_path,monkeypatch):
    prep=tmp_path/"prepare";train=tmp_path/"train"
    prep.write_text("fixture");train.write_text("fixture")
    monkeypatch.setattr(gs,"probe_runtime",lambda *a,**kw:{"hardware":{"memory_bytes":24*1024**3},"device":"cuda:0"})
    root=gs.prepare_study(tmp_path/"study",python=sys.executable,preprocess_executable=prep,train_executable=train)
    return root,json.loads((root/"contract.json").read_text())

def _resources():
    return {k:{"partition":"gpu","cpus":2,"memory_gib":8,"walltime_minutes":90} for k in ge.STAGES}

def _data_artifacts(root,c):
    source=root/"graz";source.mkdir(exist_ok=True);manifest=source/"dataset.json"
    dump_json(manifest,{"fixture":True})
    export=root/"export";export.mkdir(exist_ok=True);dump_json(export/"receipt.json",{"dataset_manifest_sha256":digest(manifest)})
    ds=f"Dataset{c['dataset_id']:03d}_{c['dataset_name']}"
    pre=root/"preprocessed"/ds;pre.mkdir(parents=True,exist_ok=True)
    fold=pre/"splits_final.json";dump_json(fold,[{"train":["Graz_01"],"val":["Graz_25"]}])
    plan=pre/(c["plans_name"]+".json");dump_json(plan,{"configurations":{"3d_fullres":{"spacing":[1.2]*3}}})
    inv=root/"preprocessed-inventory.json";dump_json(inv,{p.relative_to(root/"preprocessed").as_posix():digest(p) for p in (fold,plan)})
    r={"state":"DATA_READY_NOT_TRAINED","contract_sha256":digest(root/"contract.json"),"dataset_sha256":digest(manifest),
       "fold_sha256":digest(fold),"plan_sha256":digest(plan),"export_sha256":inventory_digest(export),"inventory_sha256":digest(inv)}
    dump_json(root/"data-receipt.json",r);return r

def _trained(root,c,name):
    model=root/"results"/f"Dataset{c['dataset_id']:03d}_{c['dataset_name']}"/f"{name}__{c['plans_name']}__3d_fullres"
    fold=model/"fold_0";fold.mkdir(parents=True)
    ck=fold/"checkpoint_final.safetensors";ck.write_bytes(b"test fixture only")
    r={"state":"TRAINED_NOT_HELD_OUT_QUALIFIED","trainer":name,"data_receipt_sha256":digest(root/"data-receipt.json"),
       "model_folder":model.relative_to(root).as_posix(),"asset_sha256":inventory_digest(model),**final_receipt(fold)}
    dump_json(root/f"{name}.json",r);return r

def test_plan_dependency_and_artifact_gates(tmp_path,monkeypatch):
    root,c=_study(tmp_path,monkeypatch)
    def no_gpu(*args,**kw):raise AssertionError("plan/status must not probe GPU")
    monkeypatch.setattr(gs,"probe_runtime",no_gpu)
    plan=ge.create_stage_plan(root,tmp_path/"jobs",_resources())
    path=Path(plan["plan"]);sha=plan["plan_sha256"]
    assert plan["state"]=="SCRIPTS_CREATED_NOT_SUBMITTED"
    assert plan["dependencies"]["evaluate"]==["data","baseline","topology"]
    assert "#SBATCH --gres=gpu:1" in (path.parent/"baseline.sh").read_text()
    assert ge.stage_status(path,sha)["stages"]["evaluate"]["state"]=="BLOCKED_TRAINING"
    with pytest.raises(ValueError,match="prepared data receipt"):ge.execute_stage(path,sha,"baseline")
    data=_data_artifacts(root,c)
    assert ge.stage_status(path,sha)["stages"]["data"]["state"]=="ARTIFACTS_CHECKED"
    calls=[]
    def train(workspace,trainer,**kw):
        calls.append(trainer);return _trained(workspace,c,trainer)
    monkeypatch.setattr(ge,"run_trainer",train)
    with pytest.raises(ValueError,match="missing trained"):ge.execute_stage(path,sha,"topology")
    ge.execute_stage(path,sha,"baseline");ge.execute_stage(path,sha,"topology")
    assert calls==list(ge.TRAINERS)
    assert ge.stage_status(path,sha)["stages"]["evaluate"]["state"]=="READY"
    evaluated=[]
    def evaluate(workspace,*,reuse,verify_only):
        evaluated.append(verify_only)
        if not verify_only:dump_json(workspace/"study-result.json",{"passed":False})
        return {"passed":False}
    monkeypatch.setattr(ge,"evaluate_study",evaluate)
    assert not ge.execute_stage(path,sha,"evaluate")["result"]["passed"]
    assert not ge.execute_stage(path,sha,"evaluate")["result"]["passed"]
    assert evaluated==[False,True]
    assert ge.stage_status(path,sha)["stages"]["evaluate"]["state"]=="RESULT_PRESENT_REQUIRES_INDEPENDENT_AUDIT"
    (root/"ORCHESTRATION.lock").write_text("active")
    with pytest.raises(FileExistsError):ge.execute_stage(path,sha,"evaluate")
    (root/"ORCHESTRATION.lock").unlink()
    # Script plus checksum ledger modification is not enough: reconstruct
    # the exact script from the externally pinned plan hash.
    script=path.parent/"baseline.sh";script.write_text("changed")
    checks=json.loads((path.parent/"scripts.json").read_text());checks["baseline"]=digest(script);dump_json(path.parent/"scripts.json",checks)
    with pytest.raises(ValueError,match="job script identity"):ge.stage_status(path,sha)

def test_preprocessing_retry_reuses_export(tmp_path,monkeypatch):
    root,c=_study(tmp_path,monkeypatch)
    imports=[];exports=[];runs=[]
    def imported(splits,destination,**kw):
        imports.append(1);destination.mkdir(exist_ok=True)
        dump_json(destination/"dataset.json",{"fixture":True});return {"passed":True}
    def exported(manifest,dest,**kw):
        exports.append(1);dest.mkdir()
        dump_json(dest/"receipt.json",{"dataset_manifest_sha256":digest(manifest)})
        dump_json(dest/"splits_final.json",[{"train":["Graz_01"],"val":["Graz_25"]}])
    def run(argv,workspace,log,contract):
        runs.append(log.name);log.write_text("fixture log")
        folder=workspace/"preprocessed"/"Dataset101_GrazTLFL";folder.mkdir()
        if len(runs)==1:
            (folder/"partial.bin").write_bytes(b"unfinished")
            raise RuntimeError("interrupted preprocessing")
        dump_json(folder/"EONIsoPlans.json",{"configurations":{"3d_fullres":{"spacing":[1.2]*3}}})
    monkeypatch.setattr(gs,"import_full_graz",imported);monkeypatch.setattr(gs,"_same_split",lambda p:None)
    monkeypatch.setattr(gs,"export_nnunet",exported);monkeypatch.setattr(gs,"_execute",run)
    with pytest.raises(RuntimeError,match="interrupted"):gs.prepare_data(root)
    assert len(exports)==1 and (root/"export-inventory.json").is_file()
    with pytest.raises(ValueError,match="partial native preprocessing"):gs.prepare_data(root,reuse=True)
    # Operator explicitly archives partial output after checking no job is active.
    (root/"preprocessed").rename(tmp_path/"archived-preprocessing")
    r=gs.prepare_data(root,reuse=True)
    assert len(exports)==1 and len(runs)==2 and r["state"]=="DATA_READY_NOT_TRAINED"
    assert (root/"preprocess-attempt-0001.log").is_file() and (root/"preprocess-attempt-0002.log").is_file()
    assert gs.prepare_data(root,reuse=True)["reused"] and len(runs)==2

def test_cohort_verify_only_does_not_infer_or_modify(tmp_path,monkeypatch):
    manifest=_dataset(tmp_path);cfg=tmp_path/"model.json"
    spec=ModelSpec("fixture","audit","1","a"*64,"CT_BODY",(1,2),(1,2))
    dump_json(cfg,{"model":spec.to_dict(),"config":{}})
    references={}
    from eonmedimage.ai_pipeline.contracts import fingerprint
    for a in load_manifest(manifest):
        if a.split=="test":
            im,ref=a.load();references[fingerprint(im)]=ref
    class Backend:
        def run(self,image,spec,**kw):return references[fingerprint(image)]
    root=tmp_path/"result"
    r=run_cohort(manifest,cfg,root,min_dice=.8,min_cases=2,min_reference_cases=2,registry=Backend())
    assert r["passed"]
    saved=digest(root/"summary.json")
    import eonmedimage.ai_pipeline.cohort as mod
    def forbidden(*args,**kw):raise AssertionError("verify-only may not construct model registry")
    monkeypatch.setattr(mod,"default_registry",forbidden)
    q=run_cohort(manifest,cfg,root,min_dice=.8,min_cases=2,min_reference_cases=2,verify_only=True)
    assert q["passed"] and all(a["reused"] for a in q["cases"]) and digest(root/"summary.json")==saved
    import shutil
    shutil.rmtree(root/"Case_3")
    q=run_cohort(manifest,cfg,root,min_dice=.8,min_cases=2,min_reference_cases=2,verify_only=True)
    assert not q["passed"] and not (root/"Case_3").exists() and digest(root/"summary.json")==saved

