"""Run the separate whole-field localization study on a local dataset."""
import argparse,json
from pathlib import Path
from eonmedimage.ai_pipeline.global_localizer import train_localizer,evaluate_localizer,predict_localization
from eonmedimage.io.volume import read_volume
from eonmedimage.exchange.bundle import dump_json

def main():
    p=argparse.ArgumentParser(); s=p.add_subparsers(dest="command",required=True)
    t=s.add_parser("train"); t.add_argument("dataset"); t.add_argument("spec"); t.add_argument("run"); t.add_argument("--device",default="cpu"); t.add_argument("--reuse",action="store_true")
    e=s.add_parser("evaluate"); e.add_argument("dataset"); e.add_argument("run")
    q=s.add_parser("predict"); q.add_argument("image"); q.add_argument("run"); q.add_argument("output"); q.add_argument("--strategy",choices=("learned","median"),default="learned")
    a=p.parse_args()
    if a.command=="train": r=train_localizer(a.dataset,a.spec,a.run,device=a.device,reuse=a.reuse)
    elif a.command=="evaluate": r=evaluate_localizer(a.dataset,a.run)
    else:
        r=predict_localization(read_volume(a.image),a.run,strategy=a.strategy)
        dst=Path(a.output)
        if dst.exists() or dst.is_symlink(): raise FileExistsError(dst)
        dump_json(dst,r)
    print(json.dumps(r,allow_nan=False))
    return 0
if __name__=="__main__": raise SystemExit(main())
