"""Persistent expanded public development experiment; never use final cases 33–40.

No raw data, per-case IDs, weights or evidence hashes in the exported summary.
Local workspaces retain actual checkpoints and evidence for audit/reuse.
"""
import argparse,json,os
from pathlib import Path
import numpy as np
from eonmedimage.exchange.bundle import digest,dump_json
from eonmedimage.ai_pipeline.graz import REV
from eonmedimage.ai_pipeline.graz_subset import import_development_subset
from eonmedimage.ai_pipeline.median_locator import prepare_median_locator
from eonmedimage.ai_pipeline.box_cascade import train_box_cascade,evaluate_box_cascade
from eonmedimage.ai_pipeline.error_diagnostics import diagnose_cohort

SPLIT={"train":list(range(1,13)),"validation":[25,26,27,28],"test":[13,14]}
ROI={"margins_mm":[20.,30.,40.,50.,60.],"min_coverage":.95,"max_roi_fraction":.65}
# Larger physical receptive field, more patients, plain CE+Dice baseline.
# No clDice or hyperparameter claim; compare topology in a separate frozen study.
FINE={"strategy":"median","fine":{"model":{"kind":"unet","classes":3,"channels":8,"depth":2},
    "policy":{"patch_size":[32,32,32],"patches_per_case":12,"epochs":20,"learning_rate":.001,
         "mean":0.,"std":300.,"seed":61,"foreground_fraction":.5,"foreground_sampling":"class","amp":False,
         "loss":{"kind":"vascular","vessel_ids":[1,2],"topology_weight":0.,"iterations":2}}},
    "fine_spacing_mm":[2.,2.,2.],"min_development_coverage":.95,"min_test_dice":.8,
    "max_roi_voxels":100_000_000,"max_output_voxels":300_000_000,"max_host_bytes":2_000_000_000,
    "cache_max_bytes":2_000_000_000,"checkpoint_selection":{"candidate_epochs":[5,10,15,20],"include_patch_best":True}}

def _freeze(root,device,max_disk_bytes):
    import copy
    fine=copy.deepcopy(FINE)
    fine["fine"]["policy"]["amp"]=device.startswith("cuda")
    return {"schema":"eonmedimage.ai.expanded-fine-pilot.v1","revision":REV,"split":SPLIT,"roi":ROI,"fine":fine,
            "device":device,"max_disk_bytes":max_disk_bytes,"script_sha256":digest(__file__),
            "scope":"exploratory development-only pilot, not the final 40-case study"}

def _clean_selection(r):
    return {"passed":r["passed"],"selected_margin_mm":r["selected_margin_mm"],
            "candidates":[{**{k:v for k,v in a.items() if k!="cases"},
                            "cases":[{k:v for k,v in row.items() if k!="case"} for row in a["cases"]]} for a in r["candidates"]]}

def run(workspace,*,stage,device="cpu",reuse=False,max_epochs=None,max_disk_bytes=12_000_000_000):
    from eonmedimage.ai_pipeline.contracts import resolve_device,normalize_device
    if stage not in ("prepare","train","evaluate","all","verify"): raise ValueError("explicit stage required")
    if max_epochs is not None and (stage not in ("train","all") or type(max_epochs)is not int or max_epochs<1):
        raise ValueError("bounded epochs only for training stage")
    device=resolve_device(device) if stage!="verify" else normalize_device(device)
    root=Path(workspace).absolute()
    if root.is_symlink(): raise ValueError("unsafe workspace")
    if type(max_disk_bytes)is not int or max_disk_bytes<1: raise ValueError("positive disk budget required")
    cfg=_freeze(root,device,max_disk_bytes)
    if root.exists():
        if not reuse or any(p.is_symlink() for p in root.iterdir()) or json.loads((root/"study.json").read_text())!=cfg:
            raise ValueError("expanded study identity differs")
    else:
        if stage not in ("prepare","all"): raise ValueError("prepare workspace first")
        root.mkdir(parents=True);dump_json(root/"study.json",cfg);dump_json(root/"fine.json",cfg["fine"])
    if json.loads((root/"fine.json").read_text())!=cfg["fine"]: raise ValueError("fine configuration changed")
    lock=root/"STUDY.lock"
    with lock.open("x") as f:f.write(str(os.getpid()))
    try:
        data=root/"data"; manifest=data/"dataset.json"; loc=root/"locator"; fine_run=root/"run"
        if stage=="prepare" or (stage=="all" and (not manifest.is_file() or not (loc/"training.json").is_file())):
            manifest=import_development_subset(cfg["split"],data,overlap_policy="true_lumen_wins",
                 max_disk_bytes=max_disk_bytes,reuse=data.exists() and reuse)
            locator=prepare_median_locator(manifest,cfg["roi"],loc,reuse=loc.exists() and reuse)
        else:
            if not manifest.is_file() or not (loc/"training.json").is_file(): raise ValueError("prepare dataset and locator first")
            from eonmedimage.ai_pipeline.median_locator import check_median_locator
            _,_,locator,_,_=check_median_locator(manifest,loc,require_pass=False)
        data_receipt=json.loads((data/"summary.json").read_text())
        if data_receipt.get("state")!="DATA_READY" or data_receipt.get("dataset_sha256")!=digest(manifest) or data_receipt.get("contract_sha256")!=digest(data/"contract.json"):
            raise ValueError("prepared subset receipt differs")
        report={"revision":REV,"split_counts":{k:len(v) for k,v in SPLIT.items()},
                "roi_policy":cfg["roi"],"fine_policy":cfg["fine"],
                "localization":_clean_selection(locator["development_selection"]),
                "scope":cfg["scope"],"accuracy_qualified":False}
        if not locator["development_selection"]["passed"]:
            report["state"]="BLOCKED_DEVELOPMENT_LOCALIZATION";return report
        if stage=="prepare":
            report["state"]="DATA_READY";return report
        if stage in ("train","all"):
            progress=train_box_cascade(manifest,loc,root/"fine.json",fine_run,device=device,
                        reuse=fine_run.exists() and reuse,max_epochs_this_run=max_epochs)
            report["state"]=progress["state"]
            if progress["state"]=="CHECKPOINTED":
                report["completed_epochs"]=progress["completed_epochs"]
                report["target_epochs"]=progress["target_epochs"]
                return report
            if stage=="train":return report
        # Whole derived validation ROI candidates are frozen before native
        # grid inference. Verify reuses all existing raw predictions.
        out=evaluate_box_cascade(manifest,fine_run,reuse=(fine_run/"test").exists() and reuse,verify_only=stage=="verify")
        diag=diagnose_cohort(manifest,fine_run/"test",require_roi=True)
        rows=[]
        for r in out["cases"]:
            d=next((x for x in diag["cases"] if x["case"]==r["case"]),None)
            rows.append({**{k:v for k,v in r.items() if k in ("passed","coverage","roi_fraction","metrics","error_type","artificial_boundary_touches")},
                "diagnostics":None if not d or not d["scored"] else {k:v for k,v in d["diagnostics"].items() if k in ("confusion","classes","union","roi")}})
        selection=json.loads((fine_run/"fine-selection"/"selection.json").read_text())
        selected={k:selection[k] for k in ("selected_epoch","patch_best_epoch")}
        selected["candidates"]=[{k:v for k,v in a.items() if k in ("epoch","patch_validation_loss","groups","class_mean_dice","min_class_mean_dice","macro_dice")} for a in selection["candidates"]]
        report.update({"state":"EXECUTED" if diag["complete"] and all("error_type" not in r for r in out["cases"]) else "EVALUATION_ERROR",
                       "accuracy_qualified":bool(out["passed"] and diag["all_segmentation_gates_passed"]),
                       "cases":rows,"selection":selected,"diagnostic_summary":diag["summary"],
                       "training_history":json.loads((fine_run/"fine-run"/"summary.json").read_text())["history"]})
        return report
    finally:lock.unlink(missing_ok=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--workspace",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--stage",choices=["prepare","train","evaluate","all","verify"],default="all")
    p.add_argument("--device",default="cpu");p.add_argument("--reuse",action="store_true")
    p.add_argument("--max-epochs",type=int);p.add_argument("--max-disk-bytes",type=int,default=12000000000)
    a=p.parse_args()
    import torch
    torch.set_num_threads(2)
    if a.out.exists() or a.out.is_symlink():raise FileExistsError(a.out)
    r=run(a.workspace,stage=a.stage,device=a.device,reuse=a.reuse,max_epochs=a.max_epochs,max_disk_bytes=a.max_disk_bytes)
    dump_json(a.out,r);print(json.dumps(r,allow_nan=False),flush=True)
    return 2 if r["state"]=="EVALUATION_ERROR" else 0
if __name__=="__main__":raise SystemExit(main())
