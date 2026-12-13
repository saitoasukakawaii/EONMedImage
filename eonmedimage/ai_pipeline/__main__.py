"""Headless AI commands; intentionally separate from existing CLI for compatibility."""
import argparse
import json
from pathlib import Path
from .adapters import default_registry
from .contracts import ModelSpec,inventory_digest
from .evidence import write_evidence,check_evidence
from .quality import review
from ..io.volume import read_volume

def main(argv=None):
    p=argparse.ArgumentParser(prog="python -m eonmedimage.ai_pipeline")
    sub=p.add_subparsers(dest="command",required=True)
    a=sub.add_parser("inventory"); a.add_argument("directory")
    a=sub.add_parser("predict"); a.add_argument("input"); a.add_argument("spec"); a.add_argument("output")
    a.add_argument("--device",default="cpu"); a.add_argument("--ground-truth"); a.add_argument("--min-dice",type=float)
    a=sub.add_parser("check"); a.add_argument("directory")
    a=sub.add_parser("review"); a.add_argument("input"); a.add_argument("prediction"); a.add_argument("spec"); a.add_argument("output")
    a.add_argument("--approve",action="store_true"); a.add_argument("--ground-truth"); a.add_argument("--min-dice",type=float)
    a=sub.add_parser("review-existing"); a.add_argument("evidence"); a.add_argument("corrected"); a.add_argument("output"); a.add_argument("--approve",action="store_true")
    for name in ("prepare-cfd","prepare-fsi"):
        a=sub.add_parser(name); a.add_argument("evidence"); a.add_argument("handoff_spec"); a.add_argument("output")
    a=sub.add_parser("export-labels"); a.add_argument("evidence"); a.add_argument("reference"); a.add_argument("output")
    a=sub.add_parser("check-review-chain"); a.add_argument("original"); a.add_argument("reviewed")
    a=sub.add_parser("cohort"); a.add_argument("dataset"); a.add_argument("model_config"); a.add_argument("output")
    a.add_argument("--device",default="cpu"); a.add_argument("--min-dice",required=True,type=float); a.add_argument("--min-cases",type=int,default=1); a.add_argument("--min-reference-cases",type=int,default=1); a.add_argument("--reuse",action="store_true")
    a=sub.add_parser("export-nnunet"); a.add_argument("dataset"); a.add_argument("spec"); a.add_argument("output")
    args=p.parse_args(argv)
    if args.command=="export-labels":
        from .qualification import export_labels
        print(json.dumps({"labels":export_labels(args.evidence,args.reference,args.output)})); return 0
    if args.command=="check-review-chain":
        from .qualification import check_review_chain
        print(json.dumps(check_review_chain(args.original,args.reviewed))); return 0
    if args.command=="cohort":
        from .cohort import run_cohort
        result=run_cohort(args.dataset,args.model_config,args.output,device=args.device,min_dice=args.min_dice,min_cases=args.min_cases,min_reference_cases=args.min_reference_cases,reuse=args.reuse)
        print(json.dumps({"passed":result["passed"],"cases":len(result["cases"]),"coverage_gaps":result["coverage_gaps"]}))
        return 0 if result["passed"] else 2
    if args.command=="export-nnunet":
        from .dataset import export_nnunet
        spec=json.loads(Path(args.spec).read_text(encoding="utf-8"))
        export_nnunet(args.dataset,args.output,**spec); return 0
    if args.command=="inventory": print(inventory_digest(args.directory)); return 0
    if args.command=="check":
        result=check_evidence(args.directory)
        print(json.dumps(result,allow_nan=False)); return 0 if result["passed"] else 2
    if args.command=="review-existing":
        from .evidence import review_existing
        path=review_existing(args.evidence,read_volume(args.corrected,"label"),args.output,approved=args.approve)
        print(json.dumps({"passed":check_evidence(path)["passed"],"reviewed":True})); return 0
    if args.command in ("prepare-cfd","prepare-fsi"):
        from .anatomy import prepare_reviewed_cfd,prepare_reviewed_fsi
        doc=json.loads(Path(args.handoff_spec).read_text(encoding="utf-8"))
        if args.command=="prepare-cfd":
            if set(doc)-{"mapping","geometry","connections"}: raise ValueError("unknown CFD handoff keys")
            prepare_reviewed_cfd(args.evidence,doc["mapping"],doc["geometry"],args.output,connections=doc.get("connections",()))
        else:
            if set(doc)-{"mapping","physics","allow_disconnected_false_lumen"}: raise ValueError("unknown FSI handoff keys")
            prepare_reviewed_fsi(args.evidence,doc["mapping"],doc["physics"],args.output,allow_disconnected_false_lumen=doc.get("allow_disconnected_false_lumen",False))
        print(json.dumps({"state":"PREPARED_NOT_SOLVED"})); return 0
    doc=json.loads(Path(args.spec).read_text(encoding="utf-8"))
    if set(doc)-{"model","config"}: raise ValueError("unknown model configuration keys")
    spec=ModelSpec(**doc["model"])
    src=read_volume(args.input)
    gt=read_volume(args.ground_truth,"label") if args.ground_truth else None
    if args.command=="predict":
        pred=default_registry().run(src,spec,device=args.device,**doc.get("config",{}))
        receipt=None
    else:
        pred=read_volume(args.prediction,"label")
        receipt=review(src,pred,spec,approved=args.approve,ground_truth=gt,min_dice=args.min_dice)
    path=write_evidence(args.output,src,pred,spec,ground_truth=gt,min_dice=args.min_dice,receipt=receipt,device=getattr(args,"device","not_recorded_review_only"),configuration=doc.get("config") if args.command=="predict" else None)
    result=check_evidence(path)
    print(json.dumps({"passed":result["passed"],"scope":result["validation_scope"],"reviewed":receipt is not None}))
    return 0 if result["passed"] else 2

if __name__=="__main__": raise SystemExit(main())
