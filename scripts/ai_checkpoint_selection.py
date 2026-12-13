"""Select a completed patch model using whole validation volumes only."""
import argparse,json
from pathlib import Path
from eonmedimage.ai_pipeline.checkpoint_selection import select_checkpoints

def main():
    p=argparse.ArgumentParser()
    p.add_argument("dataset");p.add_argument("training");p.add_argument("policy");p.add_argument("output")
    p.add_argument("--device",default="cpu");p.add_argument("--max-host-bytes",type=int,default=4000000000)
    p.add_argument("--reuse",action="store_true");p.add_argument("--verify-only",action="store_true")
    a=p.parse_args()
    r=select_checkpoints(a.dataset,a.training,a.output,json.loads(Path(a.policy).read_text()),device=a.device,
        max_host_bytes=a.max_host_bytes,reuse=a.reuse,verify_only=a.verify_only)
    print(json.dumps(r,allow_nan=False));return 0
if __name__=="__main__":raise SystemExit(main())
