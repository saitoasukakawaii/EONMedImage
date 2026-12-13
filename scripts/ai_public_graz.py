"""One actual public full CTA+TL/FL import, no medical artifacts uploaded."""
import argparse,json,tempfile
from pathlib import Path
import numpy as np
from eonmedimage.ai_pipeline.graz import import_graz,REV
from eonmedimage.ai_pipeline.dataset import load_manifest
from eonmedimage.exchange.bundle import dump_json

def main():
    p=argparse.ArgumentParser()
    p.add_argument("receipt",type=Path)
    p.add_argument("--case",type=int,default=1)
    args=p.parse_args()
    with tempfile.TemporaryDirectory(prefix="eon-public-graz-") as tmp:
        root=import_graz({"train":[],"validation":[],"test":[args.case]},Path(tmp)/"graz",
                         overlap_policy="true_lumen_wins")
        cases=load_manifest(root/"dataset.json")
        image,labels=cases[0].load()
        source=json.loads((root/"source.json").read_text())
        counts={str(i):int(np.count_nonzero(labels.data==i)) for i in (1,2)}
        if not all(v>0 for v in counts.values()) or not set(np.unique(labels.data))<={0,1,2}:
            raise ValueError("reference label gate failed")
        result={"scope":"actual public full CTA and reference import, not model prediction",
                "source_revision":REV,"case":args.case,"shape":list(image.shape),
                "spacing_mm":image.spatial.spacing.tolist(),"foreground_voxels":counts,
                "overlap_voxels":source["cases"][0]["overlap_voxels"],"passed":True}
        dump_json(args.receipt,result)
        print(json.dumps(result,allow_nan=False))
if __name__=="__main__": main()
