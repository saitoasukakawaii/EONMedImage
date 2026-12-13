import csv
import json
from pathlib import Path
import shutil
import numpy as np
import pytest
from eonmedimage.core.image import ImageVolume,Spatial
from eonmedimage.io.volume import write_volume,read_volume
from eonmedimage.exchange.bundle import digest,dump_json
from eonmedimage.ai_pipeline import ModelSpec,Registry,write_evidence,review
from eonmedimage.ai_pipeline.contracts import numeric_image_fingerprint
from eonmedimage.ai_pipeline.graz import import_graz,merge_lumina,validate_splits
from eonmedimage.ai_pipeline.dataset import load_manifest
from eonmedimage.ai_pipeline.model_validation import compare_aorta
from eonmedimage.ai_pipeline.vascular_proposals import thin_flap_candidates,tear_proposals,centerline_repair
from eonmedimage.ai_pipeline.solver_qualification import audit_history,check_handoff
from eonmedimage.vascular.paths import VesselPath

def fixture():
    sp=Spatial([3,5,7],[.5,1,2],np.diag([-1,1,1]))
    a=np.zeros((9,7,7),np.uint8)
    a[1:3,2:5,1:6]=1; a[4:6,2:5,1:6]=2
    src=ImageVolume(a.astype(np.int16)*100,sp)
    return src,src.with_data(a,"label"),src.with_data(np.ones(a.shape,bool),"mask")

def test_graz_import_and_overlap(tmp_path):
    pytest.importorskip("SimpleITK")
    src,labels,_=fixture()
    tl=src.with_data(labels.data==1,"mask"); fl=src.with_data(labels.data==2,"mask")
    merged,n=merge_lumina(src,tl,fl,overlap_policy="reject")
    assert n==0 and np.array_equal(merged.data,labels.data)
    overlap=fl.with_data(fl.data|tl.data)
    with pytest.raises(ValueError,match="overlap"): merge_lumina(src,tl,overlap,overlap_policy="reject")
    merged,n=merge_lumina(src,tl,overlap,overlap_policy="true_lumen_wins")
    assert n==int(tl.data.sum()) and np.array_equal(merged.data,labels.data)
    with pytest.raises(ValueError,match="leakage"): validate_splits({"train":[1],"validation":[1],"test":[]})
    raw=tmp_path/"raw"; raw.mkdir()
    names=["cta01s.nrrd","truelumen01.seg.nrrd","falselumen01.seg.nrrd"]
    for name,v in zip(names,(src,tl,fl)): write_volume(v,raw/name)
    def meta(i): return {n:{} for n in names}
    def download(i,name,record,dest,limit):
        shutil.copyfile(raw/name,dest); return digest(dest)
    out=import_graz({"train":[],"validation":[],"test":[1]},tmp_path/"local",
                    overlap_policy="reject",_metadata_fn=meta,_download_fn=download)
    cases=load_manifest(out/"dataset.json")
    assert len(cases)==1 and np.array_equal(cases[0].load()[1].data,labels.data)
    assert json.loads((out/"source.json").read_text())["cases"][0]["overlap_voxels"]==0

def test_numeric_duplicate_and_union_comparison(tmp_path):
    src,ref,_=fixture()
    assert numeric_image_fingerprint(src)==numeric_image_fingerprint(src.with_data(src.data.astype(float)))
    rows=[]
    for i in range(2):
        p=tmp_path/f"i{i}.npz"; q=tmp_path/f"r{i}.npz"
        write_volume(src.with_data(src.data+i),p); write_volume(ref,q)
        rows.append({"id":f"Case_{i}","group":f"Case_{i}","split":"test","image":p.name,"reference":q.name,
                     "image_sha256":digest(p),"reference_sha256":digest(q)})
    manifest=tmp_path/"data.json"; dump_json(manifest,{"schema":"eonmedimage.ai.dataset.v1","cases":rows})
    spec=ModelSpec("fixture","binary","1","a"*64,"CT_BODY",(6,),(6,))
    config=tmp_path/"model.json"; dump_json(config,{"model":spec.to_dict()})
    reg=Registry(); calls=[]
    def pred(v,s,*,device):
        calls.append(1); return v.with_data(np.where(v.data>50,6,0).astype(np.uint8),"label")
    reg.register("fixture",pred)
    args=dict(prediction_ids=[6],reference_ids=[1,2],min_dice=.99,min_cases=2,registry=reg)
    out=tmp_path/"run"
    r=compare_aorta(manifest,config,out,**args)
    assert r["passed"] and r["mean_dice"]==1 and len(calls)==2
    assert compare_aorta(manifest,config,out,reuse=True,**args)["passed"] and len(calls)==2

def test_vascular_proposals_physical_grid():
    src,labels,env=fixture()
    flap,report=thin_flap_candidates(labels,env,max_gap_mm=1.1,balance_mm=.01)
    assert flap.data[3,3,3] and not np.any(flap.data&(labels.data>0))
    assert report["scope"].startswith("UNREVIEWED")
    assert tear_proposals(labels,env)["candidates"]==[]
    # Explicit local repair may fill a missing voxel but never change original labels.
    data=labels.data.copy(); data[1,3,3]=0
    holes=labels.with_data(data,"label")
    sp=labels.spatial
    paths={1:VesselPath(sp.world([[1,3,1],[1,3,5]]),[.8,.8]),
           2:VesselPath(sp.world([[5,3,1],[5,3,5]]),[.8,.8])}
    proposal,report=centerline_repair(holes,env,paths,support_mm=3.)
    assert proposal.data[1,3,3]==1 and not np.any((proposal.data>0)&(holes.data>0))
    assert report["scope"]=="UNREVIEWED_ADDITION_PROPOSAL_ONLY"
    contact=data.copy(); contact[3,2:5,1:6]=1
    assert tear_proposals(labels.with_data(contact,"label"),env)["candidates"]

def test_topology_loss_and_training(tmp_path):
    torch=pytest.importorskip("torch")
    from functools import partial
    from eonmedimage.ai_pipeline.vascular_loss import vascular_loss,soft_skeleton
    from eonmedimage.ai_pipeline.training import fit_supervised
    a=torch.zeros(1,1,9,9,9); a[:,:,3:6,3:6,1:8]=1
    assert soft_skeleton(a,4).sum()>0
    src,y,_=fixture()
    target=torch.from_numpy(y.data.astype(np.int64)[None])
    correct=torch.nn.functional.one_hot(target,num_classes=3).movedim(-1,1).float()*12-6
    wrong=torch.zeros_like(correct,requires_grad=True)
    assert vascular_loss(correct,target)<vascular_loss(wrong,target)
    loss=vascular_loss(wrong,target,iterations=2); loss.backward()
    assert torch.isfinite(wrong.grad).all() and wrong.grad.abs().sum()>0
    torch.manual_seed(5)
    model=torch.nn.Conv3d(1,3,1)
    report=fit_supervised(model,[(src,y)],[(src.with_data(src.data+1),y)],tmp_path/"trained.pt",
                          classes=3,epochs=2,learning_rate=.01,mean=0,std=100,
                          loss_fn=partial(vascular_loss,iterations=2))
    assert len(report["history"])==2 and np.isfinite(report["best_validation_loss"])

def test_nnunet_training_contract(tmp_path,monkeypatch):
    pytest.importorskip("SimpleITK")
    from eonmedimage.ai_pipeline.nnunet_training import train_nnunet
    import eonmedimage.ai_pipeline.nnunet_training as mod
    src,ref,_=fixture(); rows=[]
    for i,split in enumerate(("train","validation","test")):
        p=tmp_path/f"i{i}.npz"; q=tmp_path/f"r{i}.npz"
        write_volume(src.with_data(src.data+i),p); write_volume(ref,q)
        rows.append({"id":f"Case_{i}","group":f"Group_{i}","split":split,"image":p.name,"reference":q.name,
                     "image_sha256":digest(p),"reference_sha256":digest(q)})
    path=tmp_path/"data.json"; dump_json(path,{"schema":"eonmedimage.ai.dataset.v1","cases":rows})
    prep=tmp_path/"prep"; train=tmp_path/"train"
    prep.write_text("fixture"); train.write_text("fixture")
    def call(argv,*,cwd,env,stdout,stderr,check,timeout):
        if argv[0]==str(prep):
            assert argv[1:]==["-d","101","--verify_dataset_integrity"]
            (Path(env["nnUNet_preprocessed"])/"Dataset101_Graz").mkdir()
        else:
            assert argv[1:]==["101","3d_fullres","0","-device","cpu"]
            folds=Path(env["nnUNet_preprocessed"])/"Dataset101_Graz"/"splits_final.json"
            assert json.loads(folds.read_text())==[{"train":["Case_0"],"val":["Case_1"]}]
            assert not (Path(env["nnUNet_raw"])/"Dataset101_Graz"/"labelsTr"/"Case_2.nii.gz").exists()
            checkpoint=Path(env["nnUNet_results"])/"Dataset101_Graz"/"nnUNetTrainer__nnUNetPlans__3d_fullres"/"fold_0"/"checkpoint_final.pth"
            checkpoint.parent.mkdir(parents=True); checkpoint.write_bytes(b"synthetic subprocess fixture")
    monkeypatch.setattr(mod.subprocess,"run",call)
    r=train_nnunet(path,tmp_path/"out",dataset_id=101,name="Graz",labels={"background":0,"true_lumen":1,"false_lumen":2},
                   channel_name="CT",preprocess_executable=prep,train_executable=train,device="cpu")
    assert r["state"]=="TRAINED_NOT_HELD_OUT_QUALIFIED"

def test_independent_history_and_handoff(tmp_path):
    names=["step","time","stage_inlet_flow","stage_outlet_flow","stage_wall_flux","stage_mass_residual",
           "endpoint_inlet_flow","target_endpoint_flow","residual","endpoint_min_fluid_j","endpoint_min_solid_j"]
    p=tmp_path/"history.csv"
    def write(bad):
        with p.open("w",newline="") as f:
            w=csv.writer(f); w.writerow(names)
            for i in (1,2): w.writerow([i,i*.1,3e-7,2e-7,1e-7,1e-6 if bad else 0,3e-7,3e-7,1e-10,1,1])
    args=dict(steps=2,dt=.1,max_mass_m3_s=1e-10,max_inlet_error_m3_s=1e-10,max_residual=1e-8)
    write(False); assert audit_history(p,**args)["passed"]
    waveform={"period":.2,"samples":[[0.,3e-7],[.1,3e-7]]}
    assert audit_history(p,**args,flow_rate=waveform)["passed"]
    waveform["samples"]=[[0.,4e-7],[.1,4e-7]]
    assert not audit_history(p,**args,flow_rate=waveform)["passed"]
    write(True); assert not audit_history(p,**args)["passed"]
    src,pred,_=fixture()
    spec=ModelSpec("fixture","anatomy","1","a"*64,"CT_BODY",(1,2),(1,2))
    evidence=write_evidence(tmp_path/"evidence",src,pred,spec,receipt=review(src,pred,spec,approved=True))
    handoff=tmp_path/"handoff"; case=handoff/"case"; case.mkdir(parents=True)
    (case/"case.yaml").write_text("fixture")
    dump_json(handoff/"ai_handoff.json",{"schema":"eonmedimage.ai.handoff.v1","source_manifest_sha256":digest(evidence/"manifest.json"),
        "prediction_sha256":json.loads((evidence/"report.json").read_text())["prediction_sha256"],"model":spec.to_dict(),
        "downstream_files":{"case.yaml":digest(case/"case.yaml")}})
    assert check_handoff(evidence,handoff)
    (case/"case.yaml").write_text("tampered")
    with pytest.raises(ValueError,match="bytes changed"): check_handoff(evidence,handoff)
