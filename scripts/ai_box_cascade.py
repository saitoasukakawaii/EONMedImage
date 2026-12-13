"""Local fine segmentation after a validation-qualified whole-field locator."""
import argparse,json
from eonmedimage.ai_pipeline.box_cascade import train_box_cascade,evaluate_box_cascade,compare_box_cascades

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest="command",required=True)
    train=sub.add_parser("train"); train.add_argument("dataset"); train.add_argument("localizer")
    train.add_argument("spec"); train.add_argument("run"); train.add_argument("--device",default="cpu"); train.add_argument("--reuse",action="store_true"); train.add_argument("--max-epochs",type=int)
    ev=sub.add_parser("evaluate"); ev.add_argument("dataset"); ev.add_argument("run"); ev.add_argument("--reuse",action="store_true"); ev.add_argument("--verify-only",action="store_true")
    cmp=sub.add_parser("compare"); cmp.add_argument("dataset"); cmp.add_argument("median"); cmp.add_argument("learned"); cmp.add_argument("--bootstrap-samples",type=int,default=2000); cmp.add_argument("--seed",type=int,default=0)
    a=p.parse_args()
    if a.command=="train": r=train_box_cascade(a.dataset,a.localizer,a.spec,a.run,device=a.device,reuse=a.reuse,max_epochs_this_run=a.max_epochs)
    elif a.command=="evaluate": r=evaluate_box_cascade(a.dataset,a.run,reuse=a.reuse,verify_only=a.verify_only)
    else: r=compare_box_cascades(a.dataset,a.median,a.learned,bootstrap_samples=a.bootstrap_samples,seed=a.seed)
    print(json.dumps(r,allow_nan=False))
    return 2 if r.get("passed") is False else 0
if __name__=="__main__": raise SystemExit(main())
