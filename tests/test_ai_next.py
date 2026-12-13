import json,sys,csv
import numpy as np
import pytest
from eonmedimage.core.image import ImageVolume,Spatial
from eonmedimage.ai_pipeline.cascade import coarse_to_fine
from eonmedimage.ai_pipeline.calibration import vote_confidence,fit_vote_calibration,evaluate_vote_calibration
from eonmedimage.ai_pipeline.runtime import probe_runtime
from eonmedimage.ai_pipeline.tear_measure import measure_reviewed_tear
from eonmedimage.ai_pipeline.patient_validation import compare_outlet_waveform
from eonmedimage.ai_pipeline.graz_cohort import import_full_graz
from eonmedimage.vascular.contours import Frame

def test_cascade_physical_and_no_reference():
    sp=Spatial([9,3,4],[.5,.7,1.2],np.diag([-1,1,1]))
    a=np.zeros((21,21,15),np.float32); a[6:15,6:15,4:11]=100
    image=ImageVolume(a,sp)
    def coarse(v): return v.with_data((v.data>35).astype(np.uint8),"label")
    def fine(v): return v.with_data((v.data>50).astype(np.uint8),"label")
    p,r=coarse_to_fine(image,coarse,fine,coarse_spacing_mm=[1,1.4,2.4],roi_labels=[1],output_labels=[1],margin_mm=3.)
    assert p.spatial.same(sp) and np.array_equal(p.data,a>50)
    assert not r["artificial_boundary_touches"] and r["review_required"]
    with pytest.raises(ValueError,match="no ROI"):
        coarse_to_fine(image,lambda v:v.with_data(np.zeros(v.shape,np.uint8),"label"),fine,coarse_spacing_mm=[1,1.4,2.4],roi_labels=[1],output_labels=[1],margin_mm=1)

def test_calibration_abstention_and_leakage():
    a=np.ones((3,3,3),np.uint8); image=ImageVolume(a.astype(float)); ref=image.with_data(a,"label")
    b=a.copy(); b[1,1,1]=0; pred=image.with_data(b,"label")
    winner,conf,ties,_=vote_confidence(image,[ref,pred],[1])
    assert ties.data.sum()==1 and conf.data[1,1,1]==0
    roi=image.with_data(np.ones(image.shape,bool),"mask")
    c=fit_vote_calibration([("A","P1",ref,winner,conf,roi)],ensemble_id="a"*64,bins=2,min_bin_voxels=1)
    assert c["counts"]==[0,26] and c["rates"]==[None,1.]
    with pytest.raises(ValueError,match="leakage"):
        evaluate_vote_calibration([("A","P1",ref,winner,conf,roi)],c,ensemble_id="a"*64)
    sp=Spatial([1,0,0]); v=ImageVolume(a,sp,"label"); p=v.with_data(b,"label")
    w,q,t,_=vote_confidence(v,[v,p],[1])
    r=evaluate_vote_calibration([("B","P2",v,w,q,v.with_data(np.ones(v.shape,bool),"mask"))],c,ensemble_id="a"*64)
    assert r["coverage"]==pytest.approx(26/27) and r["calibrated_brier_supported"]==0.

def test_runtime_cpu():
    pytest.importorskip("torch")
    r=probe_runtime(sys.executable,"cpu")
    assert r["gradient_sum"]==27 and r["hardware"]["name"]=="CPU"

def test_multiscale_model_and_loss():
    torch=pytest.importorskip("torch")
    from eonmedimage.ai_pipeline.multiscale import VascularMultiScaleNet
    from eonmedimage.ai_pipeline.vascular_loss import vascular_loss
    net=VascularMultiScaleNet(4,channels=4,thin_head=True,dilations=(1,2))
    x=torch.randn(1,1,7,7,7); y=torch.zeros((1,7,7,7),dtype=torch.long); y[:,1:3]=1;y[:,3:5]=2;y[:,5]=3
    out=net(x); assert tuple(out.shape)==(1,4,7,7,7)
    loss=vascular_loss(out,y,thin_ids=(3,),iterations=2); loss.backward()
    assert torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())

def test_nnunet_external_loss():
    torch=pytest.importorskip("torch"); pytest.importorskip("nnunetv2")
    from eonmedimage.nnunet_ext.nnUNetTrainerEONTopology import EONDeepSupervisionLoss,nnUNetTrainerEONTopology
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
    assert issubclass(nnUNetTrainerEONTopology,nnUNetTrainer)
    x=[torch.randn(1,3,8,8,8,requires_grad=True),torch.randn(1,3,4,4,4,requires_grad=True)]
    y=[torch.ones((1,1,8,8,8),dtype=torch.long),torch.ones((1,1,4,4,4),dtype=torch.long)]
    loss=EONDeepSupervisionLoss()(x,y); loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(v.grad).all() for v in x)

def test_tear_plane_and_flow(tmp_path):
    a=np.zeros((11,11,11),bool); a[4:7,4:7,5]=True
    v=ImageVolume(a,Spatial(), "mask")
    frame=Frame([5,5,5],[1,0,0],[0,1,0],[0,0,1])
    assert measure_reviewed_tear(v,frame,half_width_mm=4,step_mm=1,approved=True)["area_mm2"]==9
    with pytest.raises(ValueError,match="clipped"):
        measure_reviewed_tear(v,frame,half_width_mm=1,step_mm=1,approved=True)
    h=tmp_path/"history.csv"; m=tmp_path/"measured.csv"
    h.write_text("time,endpoint_outlet_flow\n0.1,1e-6\n0.2,2e-6\n0.3,3e-6\n")
    m.write_text("time_s,outlet_flow_m3_s\n0.15,1.5e-6\n0.25,2.5e-6\n")
    r=compare_outlet_waveform(h,m,reference_independent=True,flow_scale_m3_s=1e-6,max_nrmse=.01,max_abs_error_m3_s=1e-8)
    assert r["passed"] and r["rmse_m3_s"]<1e-20
    with pytest.raises(ValueError,match="independent"):
        compare_outlet_waveform(h,m,reference_independent=False,flow_scale_m3_s=1e-6,max_nrmse=.01,max_abs_error_m3_s=1e-8)

def test_full_graz_requires_all40(tmp_path):
    with pytest.raises(ValueError,match="40-case"):
        import_full_graz({"train":[1],"validation":[2],"test":[3]},tmp_path/"x",overlap_policy="reject")


def test_sites_grouped_and_model_identity(tmp_path):
    from eonmedimage.ai_pipeline.generalization import evaluate_sites
    from eonmedimage.ai_pipeline import ModelSpec,write_evidence
    from eonmedimage.exchange.bundle import dump_json,digest
    from eonmedimage.io.volume import write_volume
    rows=[]; sites={}; cohort=tmp_path/"cohort"; cohort.mkdir()
    spec=ModelSpec("fixture","synthetic","1","a"*64,"CT_BODY",(1,),(1,))
    for i,split in enumerate(("train","test","test")):
        a=np.zeros((5,5,5),np.uint8); a[1:4,1:4,1:4]=1
        image=ImageVolume(a.astype(float)*100+i); label=image.with_data(a,"label")
        p=tmp_path/f"im{i}.npz"; q=tmp_path/f"ref{i}.npz"; write_volume(image,p); write_volume(label,q)
        key=f"Case_{i}"
        rows.append({"id":key,"group":f"Patient_{i}","split":split,"image":p.name,"reference":q.name,
                     "image_sha256":digest(p),"reference_sha256":digest(q)})
        sites[key]={"site":"A" if i==0 else "B","scanner":"X" if i==0 else "Y"}
        if split=="test": write_evidence(cohort/key,image,label,spec,ground_truth=label,min_dice=.99,configuration={})
    data=tmp_path/"data.json"; meta=tmp_path/"sites.json"
    dump_json(data,{"schema":"eonmedimage.ai.dataset.v1","cases":rows}); dump_json(meta,sites)
    r=evaluate_sites(data,meta,cohort,min_groups_per_stratum=2,min_mean_dice=.99)
    assert r["passed"] and all(s["unseen_in_development"] and s["groups"]==2 for s in r["strata"])
    assert not evaluate_sites(data,meta,cohort,min_groups_per_stratum=3,min_mean_dice=.99)["passed"]

def test_graz_full_resume_contract(tmp_path):
    from eonmedimage.ai_pipeline.graz import REV
    from eonmedimage.exchange.bundle import dump_json,digest
    from eonmedimage.io.volume import write_volume
    calls=[]
    def importer(splits,dest,*,overlap_policy,**limits):
        split,i=next((s,v[0]) for s,v in splits.items() if v)
        calls.append(i)
        case=f"Graz_{i:02d}"; folder=dest/case; folder.mkdir(parents=True)
        a=np.ones((2,2,2),np.uint8); a[0]=2
        image=ImageVolume(a.astype(float)*100+i); label=image.with_data(a,"label")
        im=folder/"image.npz"; ref=folder/"reference.npz"; write_volume(image,im); write_volume(label,ref)
        dump_json(dest/"dataset.json",{"schema":"eonmedimage.ai.dataset.v1","cases":[
            {"id":case,"group":case,"split":split,"image":f"{case}/image.npz","reference":f"{case}/reference.npz",
             "image_sha256":digest(im),"reference_sha256":digest(ref)}]})
        dump_json(dest/"source.json",{"source_revision":REV,"cases":[{"overlap_policy":overlap_policy,"source_files":{"image.npz":digest(im)}}]})
    splits={"train":list(range(1,25)),"validation":list(range(25,33)),"test":list(range(33,41))}
    dest=tmp_path/"full"
    assert import_full_graz(splits,dest,overlap_policy="reject",_import=importer)["passed"] and len(calls)==40
    assert import_full_graz(splits,dest,overlap_policy="reject",reuse=True,_import=importer)["passed"] and len(calls)==40
    (dest/"Case_01/Graz_01/image.npz").write_bytes(b"damaged")
    result=import_full_graz(splits,dest,overlap_policy="reject",reuse=True,_import=importer)
    assert not result["passed"] and result["complete_cases"]==39 and not (dest/"dataset.json").exists()
