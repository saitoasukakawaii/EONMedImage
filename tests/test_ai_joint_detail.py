import numpy as np
import pytest

torch=pytest.importorskip("torch")
from eonmedimage.ai_pipeline import joint_detail as jd,detail_development as dd
from eonmedimage.ai_pipeline.partial_data import LABELS
from eonmedimage.ai_pipeline import ModelSpec,write_evidence
from eonmedimage.core.image import ImageVolume,Spatial
from eonmedimage.exchange.bundle import digest,dump_json
from eonmedimage.io.volume import write_volume


def test_joint_gradients_and_instance_decoder():
    torch.set_num_threads(1)
    a=np.zeros((7,7,7),np.uint8); a[2,2,2]=4; a[4,4,4]=4
    labels=ImageVolume(a,Spatial(spacing=[1.,2.,3.]),"label")
    t=jd.instance_targets(labels,exhaustive=True,sigma_mm=1.,max_voxels=1000,max_instances=8)
    assert t["instances"]==2 and t["state"]=="EXHAUSTIVE_UNCLIPPED"
    model=jd.JointDetailNet(4,2)
    x=torch.randn(1,1,7,7,7)
    y=torch.from_numpy(a.astype(np.int64)[None])
    ex=torch.ones((1,7),dtype=torch.bool)
    loss,_=jd.objective(model(x),y,ex,t,dict(dice_weight=1.,thin_weight=2.,coarse_weight=.5,
                     center_weight=1.,offset_weight=1.,center_pos_weight=2.))
    loss.backward()
    assert model.coarse.lumen.weight.grad.abs().sum()>0
    assert model.center.weight.grad.abs().sum()>0
    assert model.offset.weight.grad is not None
    logits=np.full(a.shape,-10.); logits[a==4]=10.
    instances,r=jd.decode_instances(labels,logits,t["offset_mm"],min_center_probability=.8,
                nms_mm=1.,max_assignment_mm=.1,max_voxels=1000,max_peaks=10,max_instances=8)
    assert set(np.unique(instances.data))=={0,1,2} and r["unassigned_tear_voxels"]==0
    a[0,0,0]=4
    assert jd.instance_targets(labels.with_data(a),exhaustive=True,sigma_mm=1.,
                        max_voxels=1000,max_instances=8)["state"]=="CLIPPED_INSTANCE"


def test_proposal_conflict_preserves_coarse():
    image=ImageVolume(np.zeros((5,5,5),np.float32))
    a=np.zeros(image.shape,np.uint8); a[2,2,2]=1
    coarse=image.with_data(a,"label")
    lo=[1,1,1]; hi=[4,4,4]
    local=jd.crop(image,lo,hi)
    x=np.zeros(local.shape,np.uint8); x[1,1,1]=3; x[0,0,0]=4
    y=x.copy(); y[0,0,0]=3
    region={"start_xyz":lo,"stop_xyz":hi}
    proposal,conflict,r=jd.fuse_proposals(image,coarse,[(region,local.with_data(x,"label")),
                         (region,local.with_data(y,"label"))],max_voxels=1000)
    assert r["conflict_voxels"]==2 and not proposal.data.any()
    assert conflict.data[1,1,1] and conflict.data[2,2,2] and coarse.data[2,2,2]==1


def test_actual_joint_detail_training_from_frozen_candidates(tmp_path):
    torch.set_num_threads(1)
    rows=[]; declarations={}; candidates={}
    for i,split in enumerate(("train","validation")):
        a=np.zeros((9,9,9),np.uint8); a[3,3,3]=4; a[5,5,5]=4; a[4,4,4]=1
        image=ImageVolume(a.astype(np.float32)*10+i)
        p,q=tmp_path/f"i{i}.npz",tmp_path/f"r{i}.npz"
        write_volume(image,p); write_volume(image.with_data(a,"label"),q)
        key=f"C{i}"
        row={"id":key,"group":f"G{i}","split":split,"image":p.name,"reference":q.name,
             "image_sha256":digest(p),"reference_sha256":digest(q)}
        rows.append(row)
        declarations[key]={"reviewed":True,"image_sha256":row["image_sha256"],
                           "reference_sha256":row["reference_sha256"],
                           "states":{k:"present" if j in (1,4) else "absent" for k,j in LABELS.items()}}
        pred=np.zeros_like(a); pred[2:7,2:7,2:7]=3
        pack=tmp_path/f"pred{i}"
        write_evidence(pack,image,image.with_data(pred,"label"),ModelSpec("fixture","candidate","1","a"*64,"CT_BODY",(3,),()))
        candidates[key]={"evidence":str(pack),"evidence_sha256":digest(pack/"manifest.json"),
                         "source":"image_only_prediction"}
    ds,dec,spec=(tmp_path/k for k in ("data.json","decl.json","detail.json"))
    dump_json(ds,{"schema":"eonmedimage.ai.dataset.v1","cases":rows})
    dump_json(dec,{"schema":"eonmedimage.ai.partial-development.v1","class_ids":LABELS,"cases":declarations})
    dump_json(spec,{"schema":dd.SCHEMA,"dataset":str(ds),"declaration":str(dec),"candidates":candidates,
        "candidate_ids":[3],"target_ids":[4],"roi":{"margin_mm":0.,"max_voxels":1000,"max_instances":8,
            "max_roi_voxels":1000,"max_total_roi_voxels":1000},"spacing_mm":None,
        "min_observed_coverage":1.,"max_total_output_voxels":1000})
    plan=tmp_path/"plan.json"; sha=dd.freeze(spec,plan)["plan_sha256"]
    fine=tmp_path/"fine"; assert dd.prepare(plan,sha,fine)["state"]=="READY_NOT_TRAINED"
    training=tmp_path/"train.json"
    dump_json(training,{"schema":jd.SCHEMA,"detail_root":str(fine),"detail_receipt_sha256":digest(fine/"receipt.json"),
        "device":"cpu","channels":4,"coarse_factor":2,"epochs":1,"learning_rate":.01,
        "mean":0.,"std":10.,"seed":3,"max_case_voxels":1000,"max_instances":8,"sigma_mm":1.,
        "center_pos_weight":2.,"coarse_weight":.5,"center_weight":1.,"offset_weight":1.,
        "dice_weight":1.,"thin_weight":2.,"min_instance_train_groups":1})
    out=tmp_path/"trained"; r=jd.train(training,out)
    assert r["state"]=="TRAINED_DETAIL_NOT_HELD_OUT_QUALIFIED"
    assert r["history"][0]["supervised_tear_instances"]==2
    assert r["unclipped_instance_train_groups"]==1 and digest(out/"model.pt")==r["asset_sha256"]
