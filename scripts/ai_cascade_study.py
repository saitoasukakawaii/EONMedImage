"""Local development-only cascade and fixed semi-supervised ablation commands."""
import argparse,json
from eonmedimage.ai_pipeline.cascade_study import train_cascade,evaluate_cascade
from eonmedimage.ai_pipeline.semi_study import train_ablation,evaluate_ablation

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest="command",required=True)
    for name in ("train-cascade","train-semi"):
        q=sub.add_parser(name); q.add_argument("dataset"); q.add_argument("spec"); q.add_argument("run")
        q.add_argument("--device",default="cpu"); q.add_argument("--reuse",action="store_true")
    for name in ("evaluate-cascade","evaluate-semi"):
        q=sub.add_parser(name); q.add_argument("dataset"); q.add_argument("run"); q.add_argument("--reuse",action="store_true")
    a=p.parse_args()
    if a.command.startswith("train"):
        fn=train_cascade if a.command=="train-cascade" else train_ablation
        r=fn(a.dataset,a.spec,a.run,device=a.device,reuse=a.reuse)
    else:
        fn=evaluate_cascade if a.command=="evaluate-cascade" else evaluate_ablation
        r=fn(a.dataset,a.run,reuse=a.reuse)
    print(json.dumps(r,allow_nan=False))
    return 2 if r.get("passed") is False else 0
if __name__=="__main__": raise SystemExit(main())
