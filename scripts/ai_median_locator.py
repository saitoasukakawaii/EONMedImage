"""Build a statistical ROI on development patients only."""
import argparse,json
from pathlib import Path
from eonmedimage.ai_pipeline.median_locator import prepare_median_locator

def main():
    p=argparse.ArgumentParser(); p.add_argument("dataset"); p.add_argument("policy"); p.add_argument("output")
    p.add_argument("--reuse",action="store_true"); a=p.parse_args()
    r=prepare_median_locator(a.dataset,json.loads(Path(a.policy).read_text()),a.output,reuse=a.reuse)
    print(json.dumps(r,allow_nan=False))
    return 0 if r["development_selection"]["passed"] else 2
if __name__=="__main__": raise SystemExit(main())
