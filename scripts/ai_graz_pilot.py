"""Actual public CTA reduced-grid CPU benchmark; never a clinical accuracy claim.

Cases 2,25,27,28 belong to the prospective FULL_STUDY development split.
The pilot's held-out cases are not the full-study final test cases.
No raw images, weights, per-case evidence files or identifiers are uploaded.
"""
import argparse,json,os,tempfile
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter,affine_transform
from eonmedimage.core.image import Spatial,ImageVolume
from eonmedimage.exchange.bundle import digest,dump_json
from eonmedimage.io.volume import write_volume
from eonmedimage.ai_pipeline.graz import import_graz,REV
from eonmedimage.ai_pipeline.graz_study import PILOT_SPLIT,FULL_SPLIT
from eonmedimage.ai_pipeline.dataset import load_manifest
from eonmedimage.ai_pipeline.patch_training import train_patches,export_patch_model
from eonmedimage.ai_pipeline.streaming import streaming_infer
from eonmedimage.ai_pipeline import ModelSpec,write_evidence,check_evidence

def reduced(image,ref,spacing=3.):
    # Fixed full-image grid from acquisition geometry, NOT a reference-derived ROI.
    extent=(np.asarray(image.shape)-1)*image.spatial.spacing
    shape=tuple(np.maximum(2,np.floor(extent/spacing).astype(int)+1))
    new=Spatial(image.spatial.origin,[spacing]*3,image.spatial.direction)
    matrix=np.diag(spacing/image.spatial.spacing)
    smoothed=gaussian_filter(image.data,sigma=np.maximum(0.,spacing/image.spatial.spacing/2),output=np.float32)
    x=affine_transform(smoothed,matrix,output_shape=shape,order=1,prefilter=False,mode="nearest")
    y=affine_transform(ref.data,matrix,output_shape=shape,order=0,prefilter=False,mode="nearest")
    if set(np.unique(y))!={0,1,2}: raise ValueError("downsampling lost a reference class")
    return ImageVolume(x,new),ImageVolume(y,new,"label")

def main():
    p=argparse.ArgumentParser(); p.add_argument("--out",type=Path,required=True); args=p.parse_args()
    import torch
    torch.set_num_threads(2)
    # Intentionally exclude the final 8 prospective test subjects.
    assert not set(sum(PILOT_SPLIT.values(),[]))&set(FULL_SPLIT["test"])
    with tempfile.TemporaryDirectory(prefix="eon-graz-real-pilot-") as d:
        root=Path(d); rows=[]
        for split,ids in PILOT_SPLIT.items():
            for i in ids:
                stage=root/f"raw-{i}"
                import_graz({s:[i] if s==split else [] for s in PILOT_SPLIT},stage,overlap_policy="true_lumen_wins",max_image_bytes=800_000_000,max_voxels=300_000_000)
                case=load_manifest(stage/"dataset.json")[0]
                image,ref=case.load(); x,y=reduced(image,ref)
                folder=root/case.id; folder.mkdir()
                im=folder/"image.npz"; la=folder/"label.npz"; write_volume(x,im); write_volume(y,la)
                rows.append({"id":case.id,"group":case.group,"split":split,"image":im.relative_to(root).as_posix(),
                    "reference":la.relative_to(root).as_posix(),"image_sha256":digest(im),"reference_sha256":digest(la)})
                del image,ref,x,y
                import shutil
                shutil.rmtree(stage)
        manifest=root/"dataset.json"; dump_json(manifest,{"schema":"eonmedimage.ai.dataset.v1","cases":rows})
        base={"patch_size":[24,24,24],"patches_per_case":12,"epochs":2,"learning_rate":.002,
              "mean":0.,"std":300.,"seed":19,"foreground_fraction":.75,"amp":False}
        arch={"kind":"baseline","classes":3,"channels":4}
        outcomes={}
        for name,loss in (("ce",{"kind":"ce"}),("topology",{"kind":"vascular","vessel_ids":[1,2],"iterations":2})):
            cfg=root/f"{name}.json"; dump_json(cfg,{"model":arch,"policy":{**base,"loss":loss}})
            train=train_patches(manifest,cfg,root/f"{name}-run")
            weights=root/f"{name}.pt"; asset=export_patch_model(root/f"{name}-run",weights)
            model=torch.jit.load(str(weights),map_location="cpu").eval()
            spec=ModelSpec("monai",name,"pilot",asset["model_sha256"],"CT_BODY",(1,2),())
            cases=[]
            for c in load_manifest(manifest):
                if c.split!="test": continue
                image,ref=c.load()
                pred=streaming_infer(image,model,classes=3,roi_size=(32,32,32),mean=0,std=300.,overlap=.25,max_host_bytes=2_000_000_000)
                # Empty/failed foreground predictions are retained as such, never hidden.
                e=write_evidence(root/f"{name}-{c.id}",image,pred,spec,ground_truth=ref,configuration={"pilot":True,"spacing_mm":3.})
                r=check_evidence(e)
                cases.append({"case_index":len(cases)+1,"dice":{k:v["dice"] for k,v in r["metrics"].items()},
                              "predicted_voxels":{k:v["voxels"] for k,v in r["metrics"].items()},
                              "structural_gate":r["passed"]})
            outcomes[name]={"history":train["history"],"test_cases":cases}
        # A smoke pass means training and scoring ran; NOT a Dice pass.
        result={"state":"EXECUTED_NOT_ACCURACY_QUALIFIED","public_revision":REV,"spacing_mm":3.,
                "split_counts":{k:len(v) for k,v in PILOT_SPLIT.items()},"models":outcomes,
                "scope":"actual public CTA reduced-grid two-epoch CPU patch pilot, not nnU-Net, full cohort or clinical accuracy"}
        # Aggregate by class; retain every attempted held-out score.
        for value in outcomes.values():
            value["mean_dice"]={k:float(np.mean([r["dice"][k] for r in value["test_cases"]]))
                                for k in ("1","2")}
        dump_json(args.out,result); print(json.dumps(result,allow_nan=False),flush=True)
if __name__=="__main__": main()
