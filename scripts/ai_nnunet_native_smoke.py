"""Real pinned upstream preprocessing, short training and native-grid inference.

Two actual nnU-Net trainers, same synthetic data/plans/fold, one epoch of
two optimizer iterations each. This tests native checkpoint compatibility,
not convergence, clinical accuracy or a full public-cohort experiment.
"""
import argparse,json,os,shutil,subprocess,tempfile
from pathlib import Path
import numpy as np
from eonmedimage.core.image import ImageVolume,Spatial
from eonmedimage.io.volume import write_volume
from eonmedimage.exchange.bundle import digest,dump_json
from eonmedimage.ai_pipeline.dataset import export_nnunet,load_manifest
from eonmedimage.ai_pipeline.contracts import ModelSpec,inventory_digest
from eonmedimage.ai_pipeline.nnunet_checkpoint import final_receipt,check_final,resume_candidate
from eonmedimage.ai_pipeline.nnunet_evaluation import RawNNUNetEvidenceBackend
from eonmedimage.ai_pipeline.evidence import write_evidence,check_evidence

def dataset(root):
    root.mkdir(); rows=[]
    x,y,z=np.indices((40,40,40))
    for i,split in enumerate(("train","train","validation","test")):
        a=np.zeros(x.shape,np.uint8)
        a[((x-15-i)**2+(y-20)**2<=25)&(z>=5)&(z<35)]=1
        a[((x-25-i)**2+(y-20)**2<=16)&(z>=6)&(z<34)]=2
        rng=np.random.default_rng(51+i)
        ct=np.where(a==0,-100.,np.where(a==1,220.,145.))+rng.normal(0,5,a.shape)
        im=ImageVolume(ct.astype(np.float32),Spatial([2,3,4],[1.2]*3,np.diag([-1,1,1])))
        ref=im.with_data(a,"label"); p=root/f"image{i}.npz"; q=root/f"ref{i}.npz"
        write_volume(im,p);write_volume(ref,q)
        rows.append({"id":f"Case_{i}","group":f"Group_{i}","split":split,
                    "image":p.name,"reference":q.name,"image_sha256":digest(p),"reference_sha256":digest(q)})
    path=root/"dataset.json";dump_json(path,{"schema":"eonmedimage.ai.dataset.v1","cases":rows});return path

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    import torch
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(prefix="eon-native-nnunet-") as d:
        root=Path(d); manifest=dataset(root/"data")
        export=export_nnunet(manifest,root/"raw",dataset_id=901,name="EONSmoke",
                            labels={"background":0,"true_lumen":1,"false_lumen":2},channel_name="CT")
        pre=root/"preprocessed";results=root/"results";pre.mkdir();results.mkdir()
        ext=Path(__file__).resolve().parents[1]/"eonmedimage"/"nnunet_ext"
        os.environ.update({"nnUNet_raw":str(export),"nnUNet_preprocessed":str(pre),"nnUNet_results":str(results),
                           "nnUNet_extTrainer":str(ext),"nnUNet_compile":"false","nnUNet_n_proc_DA":"1",
                           "nnUNet_def_n_proc":"1","HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1"})
        exe=shutil.which("nnUNetv2_plan_and_preprocess")
        if exe is None: raise RuntimeError("actual upstream preprocessing executable missing")
        subprocess.run([exe,"-d","901","--verify_dataset_integrity","-overwrite_target_spacing","1.2","1.2","1.2",
                        "-overwrite_plans_name","EONIsoPlans","-gpu_memory_target","2","-c","3d_fullres","-np","1","-npfp","1"],
                       check=True,timeout=600)
        prep=pre/"Dataset901_EONSmoke"; fold=prep/"splits_final.json"
        if fold.exists():raise ValueError("unexpected prior fold")
        shutil.copyfile(export/"splits_final.json",fold); fold_sha=digest(fold)
        plans=prep/"EONIsoPlans.json";plan_sha=digest(plans)
        spacing=json.loads(plans.read_text())["configurations"]["3d_fullres"]["spacing"]
        assert np.allclose(spacing,[1.2]*3,rtol=0,atol=1e-6)
        # The planner passes the DA process setting to torch.set_num_threads;
        # it must be positive during planning. Zero is supported by the
        # trainer for synchronous augmentation only after preprocessing.
        os.environ["nnUNet_n_proc_DA"]="0"
        # Import actual upstream after environment initialization.
        from nnunetv2.run.run_training import get_trainer_from_args
        from nnunetv2.utilities.checkpoints import read_checkpoint_metadata
        out={}
        case=next(c for c in load_manifest(manifest) if c.split=="test")
        for name in ("nnUNetTrainer","nnUNetTrainerEONTopology"):
            torch.manual_seed(23);np.random.seed(23)
            trainer=get_trainer_from_args("901","3d_fullres",0,trainer_name=name,
                                          plans_identifier="EONIsoPlans",device=torch.device("cpu"))
            trainer.num_epochs=1;trainer.num_iterations_per_epoch=2;trainer.num_val_iterations_per_epoch=1
            trainer.run_training()
            # Actual native checkpoint generation; use a deliberately small
            # training schedule on synthetic data, not a production trainer run.
            model=Path(trainer.output_folder).parent
            del trainer
            receipt=final_receipt(model/"fold_0");ck=check_final(model/"fold_0",receipt)
            if ck.suffix!=".safetensors":raise ValueError("pinned upstream did not write safetensors")
            meta=read_checkpoint_metadata(str(ck))
            if meta["current_epoch"]!=1 or meta["trainer_name"]!=name or meta["configuration"]!="3d_fullres":
                raise ValueError("native checkpoint metadata mismatch")
            assert digest(fold)==fold_sha and digest(plans)==plan_sha
            source,ref=case.load();asset=inventory_digest(model)
            spec=ModelSpec("nnunet",name,"synthetic-one-epoch",asset,"CT_BODY",(1,2),(1,2))
            # No masked fallback for low-quality models: empty predictions are
            # real failed segmentation evidence.
            pred=RawNNUNetEvidenceBackend().run(source,spec,device="cpu",model_folder=str(model),folds=[0],checkpoint_name=ck.name)
            pack=write_evidence(root/f"evidence-{name}",source,pred,spec,ground_truth=ref,min_dice=.8,
                                configuration={"checkpoint_name":ck.name,"fold":0,"synthetic":True})
            report=check_evidence(pack)
            out[name]={"checkpoint_name":ck.name,"completed_epochs":meta["current_epoch"],"planned_updates":2,
                       "native_grid":list(pred.shape),"metrics":report["metrics"],"accuracy_gate":report["passed"]}
        doc={"state":"NATIVE_TRAIN_AND_INFER_EXECUTED","variants":out,"shared_spacing_mm":spacing,
             "scope":"actual pinned upstream synthetic short training and inference; not qualified public or clinical accuracy"}
        dump_json(a.out,doc);print(json.dumps(doc,allow_nan=False),flush=True)
if __name__=="__main__":main()
