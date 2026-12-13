"""Follow-up public development-only CTA experiment after the failed CE pilot.

New scoring cases 30/31 are not the final eight prospective holdout cases.
The model may fail the prespecified coarse localization gate. No threshold
is adjusted based on the score. No raw images/weights leave the runner.
"""
import argparse,json,tempfile,shutil
from pathlib import Path
from eonmedimage.ai_pipeline.graz import import_graz,REV
from eonmedimage.ai_pipeline.graz_study import FULL_SPLIT
from eonmedimage.ai_pipeline.dataset import load_manifest
from eonmedimage.ai_pipeline.cascade_study import train_cascade,evaluate_cascade
from eonmedimage.exchange.bundle import digest,dump_json
from eonmedimage.io.volume import write_volume
from ai_graz_pilot import reduced

SPLIT={"train":[3,4],"validation":[26],"test":[30,31]}

def main():
    p=argparse.ArgumentParser(); p.add_argument("--out",type=Path,required=True); a=p.parse_args()
    import torch
    torch.set_num_threads(2)
    assert not set(sum(SPLIT.values(),[]))&set(FULL_SPLIT["test"])
    with tempfile.TemporaryDirectory(prefix="eon-graz-cascade-pilot-") as d:
        root=Path(d); rows=[]
        for split,ids in SPLIT.items():
            for i in ids:
                stage=root/f"raw-{i}"
                import_graz({s:[i] if s==split else [] for s in SPLIT},stage,
                            overlap_policy="true_lumen_wins",max_image_bytes=800_000_000,max_voxels=300_000_000)
                case=load_manifest(stage/"dataset.json")[0]
                image,ref=case.load(); x,y=reduced(image,ref,spacing=3.)
                folder=root/case.id; folder.mkdir()
                im=folder/"image.npz"; la=folder/"label.npz"; write_volume(x,im); write_volume(y,la)
                rows.append({"id":case.id,"group":case.group,"split":split,"image":im.relative_to(root).as_posix(),
                    "reference":la.relative_to(root).as_posix(),"image_sha256":digest(im),"reference_sha256":digest(la)})
                del image,ref,x,y
                shutil.rmtree(stage)
        manifest=root/"dataset.json"; dump_json(manifest,{"schema":"eonmedimage.ai.dataset.v1","cases":rows})
        common={"patch_size":[24,24,24],"patches_per_case":12,"epochs":8,"learning_rate":.003,
                "mean":0.,"std":300.,"seed":31,"foreground_fraction":.5,"amp":False}
        cfg={"coarse":{"model":{"kind":"unet","classes":2,"channels":8,"depth":2},
                       "policy":{**common,"loss":{"kind":"vascular","vessel_ids":[1],"topology_weight":0.,"iterations":2}}},
             "fine":{"model":{"kind":"unet","classes":3,"channels":8,"depth":2},
                     "policy":{**common,"foreground_sampling":"class","loss":{"kind":"vascular","vessel_ids":[1,2],"topology_weight":.1,"iterations":2}}},
             "roi":{"coarse_spacing_mm":[6.,6.,6.],"fine_spacing_mm":[3.,3.,3.],"margin_mm":15.,"max_voxels":8_000_000,"max_roi_fraction":.65},
             "roi_candidates":[{},{"component_policy":{"min_volume_mm3":1000.,"max_components":1}},
                                {"component_policy":{"min_volume_mm3":1000.,"max_components":3}},
                                {"margin_mm":25.,"component_policy":{"min_volume_mm3":1000.,"max_components":1}},
                                {"margin_mm":25.,"component_policy":{"min_volume_mm3":1000.,"max_components":3}}],
             "min_development_coverage":.95,"min_test_dice":.8,"max_host_bytes":2_000_000_000}
        spec=root/"cascade.json"; dump_json(spec,cfg)
        run=root/"run"
        result={"scope":"actual public development-only reduced-grid U-Net cascade; not full-resolution nnU-Net or clinical accuracy",
                "revision":REV,"split_counts":{k:len(v) for k,v in SPLIT.items()},
                "coarse_spacing_mm":6.,"fine_spacing_mm":3.,"epochs_per_stage":8,
                "frozen_roi_fraction":.65,"frozen_coverage":.95,"frozen_dice":.8}
        try:
            train_cascade(manifest,spec,run)
        except ValueError as exc:
            message=str(exc)
            known=("coarse model produced no ROI","predicted ROI exceeds frozen field-of-view fraction",
                   "predicted development ROI fails coverage gate","fine grid lost a required reference class",
                   "no components satisfy frozen ROI policy","no validation ROI candidate passed frozen coverage and size gates")
            if not message.startswith(known): raise
            result.update({"state":"BLOCKED_COARSE_LOCALIZATION","accuracy_qualified":False,"reason":message})
        else:
            r=evaluate_cascade(manifest,run)
            result.update({"state":"EXECUTED","accuracy_qualified":r["passed"],
                           "cases":[{k:v for k,v in row.items() if k in ("passed","metrics","error_type","artificial_boundary_touches")} for row in r["cases"]]})
        selection=run/"roi-calibration"/"selection.json"
        if selection.exists():
            r=json.loads(selection.read_text())
            result["roi_selection"]={"passed":r["passed"],"selected_index":r["selected_index"],
                "selected_policy":r["selected_policy"],
                "candidates":[{"index":c["index"],"passed":c["passed"],"mean_roi_fraction":c["mean_roi_fraction"],
                    "validation":[{k:v for k,v in row.items() if k in ("passed","coverage","roi_fraction","reason","selection")} for row in c["cases"]]}
                    for c in r["candidates"]]}
        summary=run/"coarse-run"/"summary.json"
        if summary.exists(): result["coarse_training_history"]=json.loads(summary.read_text())["history"]
        dump_json(a.out,result); print(json.dumps(result,allow_nan=False),flush=True)
if __name__=="__main__": main()
