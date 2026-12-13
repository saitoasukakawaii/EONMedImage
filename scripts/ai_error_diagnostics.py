"""Audit already-computed local segmentation evidence; never launch a model."""
import argparse,json
from pathlib import Path
from eonmedimage.ai_pipeline.error_diagnostics import diagnose_cohort,diagnose_numeric_receipt
from eonmedimage.exchange.bundle import dump_json

def main():
    p=argparse.ArgumentParser();p.add_argument("dataset",nargs="?");p.add_argument("evidence_root",nargs="?");p.add_argument("output",nargs="?")
    p.add_argument("--numeric-receipt");p.add_argument("--numeric-output")
    p.add_argument("--split",choices=["validation","test"],default="test")
    p.add_argument("--slab-mm",type=float);p.add_argument("--require-roi",action="store_true")
    a=p.parse_args()
    if a.numeric_receipt:
        if not a.numeric_output or any((a.dataset,a.evidence_root,a.output,a.slab_mm,a.require_roi)):
            p.error("numeric mode requires only --numeric-receipt and --numeric-output")
        out=Path(a.numeric_output)
        if out.exists() or out.is_symlink():raise FileExistsError(out)
        r=diagnose_numeric_receipt(json.loads(Path(a.numeric_receipt).read_text()))
        dump_json(out,r);print(json.dumps({"complete":r["complete"],"cases":len(r["cases"])}))
        return 0 if r["complete"] else 2
    if not all((a.dataset,a.evidence_root,a.output)):p.error("dataset, evidence_root and output required")
    out=Path(a.output)
    if out.exists() or out.is_symlink():raise FileExistsError(out)
    r=diagnose_cohort(a.dataset,a.evidence_root,split=a.split,slab_mm=a.slab_mm,require_roi=a.require_roi)
    dump_json(out,r);print(json.dumps({"complete":r["complete"],"scored_cases":r["scored_cases"],
        "case_count":r["case_count"],"all_segmentation_gates_passed":r["all_segmentation_gates_passed"]}))
    return 0 if r["complete"] else 2
if __name__=="__main__":raise SystemExit(main())
