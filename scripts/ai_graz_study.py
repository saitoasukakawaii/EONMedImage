"""Local entry point for the frozen prospective 40-case GPU study."""
import argparse,json
from pathlib import Path
from eonmedimage.ai_pipeline.graz_study import prepare_study,prepare_data,run_trainer,evaluate_study,TRAINERS
def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="command",required=True)
    init=sub.add_parser("init"); init.add_argument("spec"); init.add_argument("study"); init.add_argument("--reuse",action="store_true")
    data=sub.add_parser("data"); data.add_argument("study"); data.add_argument("--reuse",action="store_true")
    train=sub.add_parser("train"); train.add_argument("study"); train.add_argument("trainer",choices=TRAINERS); train.add_argument("--resume-checkpoint-sha256")
    ev=sub.add_parser("evaluate"); ev.add_argument("study"); ev.add_argument("--reuse",action="store_true"); ev.add_argument("--verify-only",action="store_true")
    a=p.parse_args()
    if a.command=="init":
        r=prepare_study(a.study,reuse=a.reuse,**json.loads(Path(a.spec).read_text()))
        print(r); return 0
    if a.command=="data": r=prepare_data(a.study,reuse=a.reuse)
    elif a.command=="train": r=run_trainer(a.study,a.trainer,resume_checkpoint_sha256=a.resume_checkpoint_sha256)
    else: r=evaluate_study(a.study,reuse=a.reuse,verify_only=a.verify_only)
    print(json.dumps(r,allow_nan=False))
    return 2 if a.command=="evaluate" and not r["passed"] else 0
if __name__=="__main__": raise SystemExit(main())
