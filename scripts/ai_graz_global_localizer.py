"""Actual public CTA full-field localization experiment.

Train 5–8, validation 9–10, pilot test 29/32. These are development
patients relative to the frozen final 33–40 test set. No private data,
raw volumes, model weights or per-case hashes are uploaded.
"""
import argparse,json,tempfile
from pathlib import Path
from eonmedimage.ai_pipeline.graz import import_graz,REV
from eonmedimage.ai_pipeline.graz_study import FULL_SPLIT
from eonmedimage.ai_pipeline.global_localizer import train_localizer,evaluate_localizer
from eonmedimage.exchange.bundle import dump_json

SPLIT={"train":[5,6,7,8],"validation":[9,10],"test":[29,32]}

def main():
    p=argparse.ArgumentParser(); p.add_argument("--out",type=Path,required=True); a=p.parse_args()
    import torch
    torch.set_num_threads(2)
    assert not set(sum(SPLIT.values(),[]))&set(FULL_SPLIT["test"])
    with tempfile.TemporaryDirectory(prefix="eon-graz-global-") as d:
        root=Path(d)
        data=import_graz(SPLIT,root/"public-data",overlap_policy="true_lumen_wins",
                         max_image_bytes=800_000_000,max_voxels=300_000_000)
        manifest=data/"dataset.json"
        policy={"grid":[32,32,48],"channels":8,"epochs":25,"learning_rate":.001,"seed":41,
                "hu_window":[-200,600],"margins_mm":[10.,20.,30.,40.],
                "min_coverage":.95,"max_roi_fraction":.65,"undercoverage_weight":4.}
        spec=root/"localizer.json"; dump_json(spec,policy)
        receipt=train_localizer(manifest,spec,root/"run")
        result=evaluate_localizer(manifest,root/"run")
        def clean(row):
            return {k:v for k,v in row.items() if k!="case"}
        def vclean(val):
            return {"passed":val["passed"],"selected_margin_mm":val["selected_margin_mm"],
                    "candidates":[{**{k:v for k,v in row.items() if k!="cases"},"cases":[clean(x) for x in row["cases"]]} for row in val["candidates"]]}
        report={"state":result["state"],"revision":REV,"split_counts":{k:len(v) for k,v in SPLIT.items()},
                "policy":policy,"history":receipt["history"],"validation":{k:vclean(v) for k,v in receipt["validation"].items()},
                "pilot_test":{k:{"passed":v["passed"],"cases":[clean(row) for row in v["cases"]]} for k,v in result["models"].items()},
                "scope":"actual public CTA ROI coverage/volume on original grids; not segmentation or clinical accuracy"}
        dump_json(a.out,report); print(json.dumps(report,allow_nan=False),flush=True)
if __name__=="__main__": main()
