"""Actual public CTA fine training after a statistical localization baseline.

Training 5–8 and validation 9–10 preserve the previous locator development
groups. New pilot scoring cases 11–12 were not scored in earlier pilots;
all belong to the full-study development pool, not final cases 33–40.
Previous locator artifacts contained numeric receipts only. Reconstruct
the statistical prior from pinned data, not a rerun of the CNN experiment.
"""
import argparse,json,tempfile
from pathlib import Path
from eonmedimage.ai_pipeline.graz import import_graz,REV
from eonmedimage.ai_pipeline.graz_study import FULL_SPLIT
from eonmedimage.ai_pipeline.median_locator import prepare_median_locator
from eonmedimage.ai_pipeline.box_cascade import train_box_cascade,evaluate_box_cascade
from eonmedimage.exchange.bundle import dump_json

SPLIT={"train":[5,6,7,8],"validation":[9,10],"test":[11,12]}
ROI={"margins_mm":[20.,30.,40.,50.],"min_coverage":.95,"max_roi_fraction":.65}
FINE={"strategy":"median","fine":{"model":{"kind":"unet","classes":3,"channels":8,"depth":2},
     "policy":{"patch_size":[24,24,24],"patches_per_case":16,"epochs":30,"learning_rate":.002,
         "mean":0.,"std":300.,"seed":53,"foreground_fraction":.5,"foreground_sampling":"class","amp":False,
         "loss":{"kind":"vascular","vessel_ids":[1,2],"topology_weight":.1,"iterations":2}}},
     "fine_spacing_mm":[2.,2.,2.],"min_development_coverage":.95,"min_test_dice":.8,
     "max_roi_voxels":64000000,"max_output_voxels":300000000,"max_host_bytes":2000000000}

def main():
    p=argparse.ArgumentParser(); p.add_argument("--out",type=Path,required=True); a=p.parse_args()
    import torch
    torch.set_num_threads(2)
    assert not set(sum(SPLIT.values(),[]))&set(FULL_SPLIT["test"])
    with tempfile.TemporaryDirectory(prefix="eon-graz-median-fine-") as d:
        root=Path(d)
        dataset=import_graz(SPLIT,root/"public-data",overlap_policy="true_lumen_wins",
                            max_image_bytes=800_000_000,max_voxels=300_000_000)
        manifest=dataset/"dataset.json"
        locator=root/"locator"
        r=prepare_median_locator(manifest,ROI,locator)
        selected=r["development_selection"]
        report={"revision":REV,"split_counts":{k:len(v) for k,v in SPLIT.items()},
                "roi_policy":ROI,"fine_policy":FINE,"localization":{"passed":selected["passed"],
                 "selected_margin_mm":selected["selected_margin_mm"],
                 "candidates":[{**{k:v for k,v in row.items() if k!="cases"},
                                "cases":[{k:v for k,v in item.items() if k!="case"} for item in row["cases"]]}
                               for row in selected["candidates"]]},
                "scope":"actual public development-only CTA fine training, original native-grid evaluation; not clinical qualification"}
        if not selected["passed"]:
            report.update({"state":"BLOCKED_DEVELOPMENT_LOCALIZATION","accuracy_qualified":False})
        else:
            cfg=root/"fine.json"; dump_json(cfg,FINE); run=root/"fine-run"
            train_box_cascade(manifest,locator,cfg,run)
            out=evaluate_box_cascade(manifest,run)
            rows=out["cases"]
            # Preserve explicit runtime/audit errors, not only scored cases.
            clean=[{k:v for k,v in row.items() if k in ("passed","coverage","roi_fraction","metrics","error_type","artificial_boundary_touches")} for row in rows]
            averages={}
            for k in ("1","2"):
                values=[row.get("metrics",{}).get(k,{}).get("dice") for row in rows]
                averages[k]=sum(values)/len(values) if values and all(v is not None for v in values) else None
            history=json.loads((run/"fine-run"/"summary.json").read_text())["history"]
            report.update({"state":"EXECUTED","accuracy_qualified":bool(out["passed"]),
                           "cases":clean,"mean_dice":averages,"training_history":history})
            # Errors in evaluation should not be mistaken for a scientifically
            # valid negative score. Persist the numeric receipt before failing.
            if any("error_type" in row for row in rows):
                report["state"]="EVALUATION_ERROR"
        dump_json(a.out,report); print(json.dumps(report,allow_nan=False),flush=True)
        if report["state"]=="EVALUATION_ERROR": raise RuntimeError("one or more native-grid evaluation cases did not execute")
if __name__=="__main__": main()
