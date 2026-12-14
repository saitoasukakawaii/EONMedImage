import json

import numpy as np
import pytest

from eonmedimage.ai_pipeline import detail_development as dd
from eonmedimage.ai_pipeline.partial_data import development,LABELS
from eonmedimage.ai_pipeline import ModelSpec,write_evidence
from eonmedimage.core.image import ImageVolume,Spatial
from eonmedimage.io.volume import write_volume
from eonmedimage.exchange.bundle import digest,dump_json


def fixture(root,miss=False):
    rows=[]; declarations={}; candidates={}
    for i,split in enumerate(("train","validation")):
        a=np.zeros((9,9,9),np.uint8)
        a[3:6,3:6,3:6]=1
        a[5,4,4]=2
        a[4,4,4]=3
        image=ImageVolume(a.astype(np.float32)*10+i,Spatial([5,6,7],[1.,1.,1.]))
        p,q=root/f"im{i}.npz",root/f"ref{i}.npz"
        write_volume(image,p); write_volume(image.with_data(a,"label"),q)
        c={"id":f"C{i}","group":f"G{i}","split":split,"image":p.name,"reference":q.name,
           "image_sha256":digest(p),"reference_sha256":digest(q)}
        rows.append(c)
        declarations[c["id"]]={"reviewed":True,"image_sha256":c["image_sha256"],"reference_sha256":c["reference_sha256"],
                  "states":{k:"present" if j<3 else "partial" if j==3 else "unknown" for k,j in LABELS.items()}}
        pred=np.zeros_like(a); pred[0,0,0]=3
        if not miss: pred[4,4,4]=3
        pack=root/f"pred{i}"
        spec=ModelSpec("fixture","candidate","1","a"*64,"CT_BODY",(3,),())
        write_evidence(pack,image,image.with_data(pred,"label"),spec)
        candidates[c["id"]]={"evidence":str(pack),"evidence_sha256":digest(pack/"manifest.json"),
                            "source":"image_only_prediction"}
    manifest,decl,spec=(root/x for x in ("dataset.json","declaration.json","spec.json"))
    dump_json(manifest,{"schema":"eonmedimage.ai.dataset.v1","cases":rows})
    dump_json(decl,{"schema":"eonmedimage.ai.partial-development.v1","class_ids":LABELS,"cases":declarations})
    dump_json(spec,{"schema":dd.SCHEMA,"dataset":str(manifest),"declaration":str(decl),
                   "candidates":candidates,"candidate_ids":[3],"target_ids":[3],
                   "roi":{"margin_mm":1.,"max_voxels":1000,"max_instances":8,"max_roi_voxels":1000,
                          "max_total_roi_voxels":1000},"spacing_mm":[.5,.5,.5],
                   "min_observed_coverage":1.,"max_total_output_voxels":2000})
    return spec


def test_frozen_roi_negative_crops_and_actual_training(tmp_path,monkeypatch):
    spec=fixture(tmp_path)
    # A reference load is forbidden during freeze.
    original=dd.development
    def forbidden(*args,**kw):
        raise AssertionError("reference read during ROI freeze")
    monkeypatch.setattr(dd,"development",forbidden)
    plan=tmp_path/"plan.json"; sha=dd.freeze(spec,plan)["plan_sha256"]
    monkeypatch.setattr(dd,"development",original)
    dest=tmp_path/"fine"; result=dd.prepare(plan,sha,dest)
    assert result["state"]=="READY_NOT_TRAINED"
    assert dd.check(dest,digest(dest/"receipt.json"))==result
    cases,flags,coverage=development(dest/"dataset.json",dest/"declaration.json",1000)
    assert len(cases)==4 and {c.group for c in cases}=={"G0","G1"}
    assert coverage["train"]["flap"]==1
    neg=result["cases"][0]["regions"][0]
    assert neg["empty_reference"] and neg["states"]["true_lumen"]=="absent"
    assert neg["states"]["flap"]=="unknown"
    torch=pytest.importorskip("torch")
    torch.set_num_threads(1)
    from eonmedimage.ai_pipeline import partial_resume as pr
    policy=tmp_path/"training.json"
    dump_json(policy,{"base":{"channels":4,"transfer":{"mode":"scratch"},"patch_size":[3,3,3],
                "patches_per_case":1,"epochs":1,"learning_rate":.01,"mean":0.,"std":10.,"seed":3,
                "foreground_fraction":1.,"max_case_voxels":1000,"dice_weight":1.,"thin_weight":2.,
                "min_positive_train_groups":{k:int(v==3) for k,v in LABELS.items()}},
                "geometry":{"volume_weight":0.,"interface_weight":0.},"ema":None,
                "augmentation":{"noise_std":0.,"scale_jitter":0.,"shift_std":0.}})
    run=tmp_path/"run"
    cs=pr.create_run(dest/"dataset.json",dest/"declaration.json",policy,run,device="cpu")["contract_sha256"]
    assert pr.run_epochs(run,cs,max_epochs=1)["epochs_completed"]==1
    assert pr.verify_final(run,cs)["history"][0]["optimizer_updates"]==2


def test_missed_candidate_blocks_no_ground_truth_expansion(tmp_path):
    spec=fixture(tmp_path,miss=True)
    plan=tmp_path/"plan.json"; sha=dd.freeze(spec,plan)["plan_sha256"]
    dest=tmp_path/"fine"; r=dd.prepare(plan,sha,dest)
    assert r["state"]=="BLOCKED_NO_TRAINABLE_DATASET"
    assert all(x["observed_target_coverage"]["3"]==0. for x in r["cases"])
    assert not (dest/"dataset.json").exists()
    assert dd.check(dest,digest(dest/"receipt.json"))==r
