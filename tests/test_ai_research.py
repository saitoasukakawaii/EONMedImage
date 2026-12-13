import json
import sys
import csv
import numpy as np
import pytest
from pathlib import Path
from eonmedimage.core.image import ImageVolume,Spatial
from eonmedimage.io.volume import write_volume
from eonmedimage.exchange.bundle import digest,dump_json
from eonmedimage.ai_pipeline import ModelSpec,write_evidence,review
from eonmedimage.ai_pipeline.contracts import fingerprint
from eonmedimage.ai_pipeline.annotations import assemble_annotations,audit_annotation_coverage
from eonmedimage.ai_pipeline.geometry_sensitivity import geometry_sensitivity
from eonmedimage.ai_pipeline.experiments import compare_studies
from eonmedimage.ai_pipeline.jobs import create_training_job,create_ablation_jobs
from eonmedimage.ai_pipeline.release import audit_release
from eonmedimage.vascular.paths import VesselPath

def _data(tmp_path,thin=False):
    rows=[]; originals=[]
    for i,split in enumerate(("train","validation","test","test")):
        a=np.zeros((7,7,7),np.uint8); a[1:3,1:6,1:6]=1; a[4:6,1:6,1:6]=2
        if thin: a[3,1:6,1:6]=3
        im=ImageVolume(a.astype(np.float32)*100+i); ref=im.with_data(a,"label")
        p=tmp_path/f"im{i}.npz"; q=tmp_path/f"ref{i}.npz"; write_volume(im,p); write_volume(ref,q)
        rows.append({"id":f"Case_{i}","group":f"Group_{i}","split":split,"image":p.name,"reference":q.name,"image_sha256":digest(p),"reference_sha256":digest(q)})
        originals.append((im,ref))
    path=tmp_path/"dataset.json"; dump_json(path,{"schema":"eonmedimage.ai.dataset.v1","cases":rows})
    return path,rows,originals

def _policy():
    return {"patch_size":[5,5,5],"patches_per_case":2,"epochs":2,"learning_rate":.01,"mean":0.,"std":100.,
            "seed":17,"foreground_fraction":.5,"loss":{"kind":"ce"},"amp":False}

def test_patch_resume_exact_and_export(tmp_path):
    torch=pytest.importorskip("torch")
    from eonmedimage.ai_pipeline.patch_training import train_patches,export_patch_model
    data,_,_=_data(tmp_path)
    cfg=tmp_path/"config.json"; dump_json(cfg,{"model":{"kind":"baseline","classes":3,"channels":4},"policy":_policy()})
    a=tmp_path/"run"; b=tmp_path/"full"
    first=train_patches(data,cfg,a,max_epochs_this_run=1)
    assert first["state"]=="CHECKPOINTED"
    sha=digest(a/"epoch-000001/checkpoint.pt")
    r=train_patches(data,cfg,a,resume=True)
    full=train_patches(data,cfg,b)
    assert r["state"]=="TRAINED_NOT_HELD_OUT_QUALIFIED" and r["history"]==full["history"]
    assert digest(a/"epoch-000001/checkpoint.pt")==sha
    assert train_patches(data,cfg,a,resume=True)==r
    saved=export_patch_model(a,tmp_path/"model.pt")
    model=torch.jit.load(str(tmp_path/"model.pt"))
    assert tuple(model(torch.zeros(1,1,5,5,5)).shape)==(1,3,5,5,5)
    assert saved["model_sha256"]==digest(tmp_path/"model.pt")
    (a/"epoch-000001/receipt.json").write_text("{}")
    with pytest.raises(ValueError,match="receipt"):
        train_patches(data,cfg,a,resume=True)

def test_job_plan(tmp_path):
    data,_,_=_data(tmp_path)
    cfg=tmp_path/"config.json"; dump_json(cfg,{"model":{"kind":"baseline","classes":3,"channels":4},"policy":_policy()})
    args=dict(cpus=2,memory_gib=4,gpus=0,walltime_minutes=90,partition="cpu",device="cpu")
    root=create_training_job(tmp_path/"job",python=sys.executable,manifest=data,configuration=cfg,run_dir=tmp_path/"run",**args)
    text=(root/"submit.sh").read_text()
    assert "#SBATCH --time=01:30:00" in text and "execute-training-job" in text and digest(root/"job.json") in text
    variants={"baseline":{"model":{"kind":"baseline","classes":3,"channels":4},"loss":{"kind":"ce"}},
              "topology":{"model":{"kind":"multiscale","classes":3,"channels":4},"loss":{"kind":"vascular"}}}
    s=create_ablation_jobs(tmp_path/"study",manifest=data,python=sys.executable,common_config=cfg,variants=variants,resources=args)
    a=json.loads((s/"baseline.json").read_text()); b=json.loads((s/"topology.json").read_text())
    assert {k:v for k,v in a["policy"].items() if k!="loss"}=={k:v for k,v in b["policy"].items() if k!="loss"}

def test_streaming_inference(tmp_path):
    torch=pytest.importorskip("torch"); pytest.importorskip("monai")
    from eonmedimage.ai_pipeline.streaming import streaming_infer
    src=ImageVolume(np.ones((11,9,7),np.float32))
    model=torch.nn.Conv3d(1,2,1)
    with torch.no_grad(): model.weight.zero_(); model.bias.copy_(torch.tensor([0.,1.]))
    out=streaming_infer(src,model,classes=2,roi_size=(5,5,5),mean=0,std=1,max_host_bytes=1_000_000)
    assert np.all(out.data==1) and out.spatial.same(src.spatial)
    with pytest.raises(ValueError,match="memory"):
        streaming_infer(src,model,classes=2,roi_size=(5,5,5),mean=0,std=1,max_host_bytes=1)

def test_annotations_and_thin_coverage(tmp_path):
    data,rows,originals=_data(tmp_path,thin=True)
    src,ref=originals[0]
    masks={name:src.with_data(ref.data==i,"mask") for name,i in (("tl",1),("fl",2),("flap",3))}
    label,receipt=assemble_annotations(src,masks,{"tl":1,"fl":2,"flap":3},reviewed=True,fully_annotated=True,required=["tl","fl","flap"])
    assert np.array_equal(label.data,ref.data) and receipt["classes"]["flap"]["voxels"]==25
    with pytest.raises(ValueError,match="exhaustive"): assemble_annotations(src,masks,{"tl":1,"fl":2,"flap":3},reviewed=True,fully_annotated=False,required=[])
    spec=tmp_path/"annotations.json"
    doc={"schema":"eonmedimage.ai.annotation-coverage.v1","cases":{r["id"]:{"reviewed":True,"fully_annotated":True,"image_sha256":r["image_sha256"],"reference_sha256":r["reference_sha256"],"annotated_ids":[1,2,3]} for r in rows}}
    dump_json(spec,doc)
    assert audit_annotation_coverage(data,spec,thin_ids=[3])["passed"]
    doc["cases"]["Case_1"]["fully_annotated"]=False; dump_json(spec,doc)
    with pytest.raises(ValueError,match="review"): audit_annotation_coverage(data,spec,thin_ids=[3])

def test_geometry_and_tear():
    a=np.zeros((11,11,11),bool); a[4:7,4:7,1:10]=True
    b=np.zeros_like(a); b[3:8,3:8,1:10]=True
    v=ImageVolume(a,Spatial(),"mask")
    path=VesselPath([[5,5,2],[5,5,5],[5,5,8]])
    r=geometry_sensitivity(v,{"wide":v.with_data(b)},path,half_width_mm=4,step_mm=1,viscosity_pa_s=.004,reviewed=True)
    assert r["baseline"]["area_mm2"]==[9.,9.,9.]
    assert r["changes"]["wide"]["resistance_relative_change"]==pytest.approx((9/25)**2-1)
    from test_medimg_19_26 import mini
    from eonmedimage.ai_pipeline.tear_geometry import describe_tears
    report=describe_tears(mini(),reviewed=True)
    assert len(report["tears"])==2 and all(t["volume_mm3"]==.125 for t in report["tears"])

def test_paired_ablation_and_release(tmp_path):
    data,rows,originals=_data(tmp_path)
    for name in ("baseline","variant"):
        (tmp_path/name).mkdir()
        spec=ModelSpec("fixture",name,"1","a"*64,"CT_BODY",(1,2),(1,2))
        for row,(src,ref) in zip(rows,originals):
            if row["split"]!="test": continue
            pred=ref
            if name=="baseline":
                a=ref.data.copy(); a[1,1,1]=0; pred=ref.with_data(a,"label")
            write_evidence(tmp_path/name/row["id"],src,pred,spec,ground_truth=ref,min_dice=.9,configuration={})
    r=compare_studies(data,tmp_path/"baseline",{"improved":tmp_path/"variant"},bootstrap_samples=100)
    assert r["passed"] and r["comparisons"][0]["delta_dice"]>0 and r["comparisons"][0]["groups"]==2
    spec={"schema":"eonmedimage.ai.release.v1","required":["seg","missing"],"stages":{"seg":{"kind":"evidence","path":str(tmp_path/"variant/Case_2"),"require_reference":True}}}
    result=audit_release(spec)
    assert result["stages"]["seg"]["passed"] and not result["passed"]

def test_multiscale_reviewed(tmp_path):
    pytest.importorskip("vtk")
    from eonmedimage.phantoms import tube
    from eonmedimage.ai_pipeline.multiscale_handoff import prepare_multiscale,check_multiscale
    src,mask=tube(); pred=src.with_data(mask.data.astype(np.uint8),"label")
    spec=ModelSpec("fixture","tube","1","a"*64,"CT_BODY",(1,),(1,))
    e=write_evidence(tmp_path/"evidence",src,pred,spec,receipt=review(src,pred,spec,approved=True))
    geometry=json.loads((Path(__file__).resolve().parents[1]/"examples/tube_ports.json").read_text())
    root=prepare_multiscale(e,{"aorta":1},geometry,tmp_path/"multi",source_lps=geometry["ports"][0]["center_mm"],
        targets=[geometry["ports"][1]["center_mm"]],outlet_tags=[geometry["ports"][1]["tag"]],
        density_kg_m3=1060.,viscosity_pa_s=.004,wall_default={"young_pa":1e5,"thickness_mm":.5,"source":"user_assumption"},tree_reviewed=True)
    assert check_multiscale(e,root)["state"]=="PREPARED_NOT_COUPLED"

def test_fsi_sensitivity_bound_receipts(tmp_path):
    from eonmedimage.ai_pipeline.fsi_sensitivity import compare_fsi_variants
    src=ImageVolume(np.ones((3,3,3),np.float32)); model=ModelSpec("fixture","label","1","a"*64,"CT_BODY",(1,),(1,))
    cases=[]
    for i in range(2):
        a=np.ones(src.shape,np.uint8); a[0,0,0]=i
        pred=src.with_data(a,"label")
        e=write_evidence(tmp_path/f"e{i}",src,pred,model,receipt=review(src,pred,model,approved=True))
        h=tmp_path/f"h{i}"; x=tmp_path/f"x{i}"; (h/"case").mkdir(parents=True); (x/"case/results").mkdir(parents=True)
        physics={"steps":2,"dt":.1,"inlet":{"flow_rate":{"period":.2,"samples":[[0.,1e-6],[.1,1e-6]]}}}
        for root in (h,x): dump_json(root/"case/case.yaml",{"fsi":physics})
        dump_json(h/"ai_handoff.json",{"schema":"eonmedimage.ai.handoff.v1","source_manifest_sha256":digest(e/"manifest.json"),"prediction_sha256":fingerprint(pred),"model":model.to_dict(),"scope":"PREPARED_NOT_SOLVED","downstream_files":{"case.yaml":digest(h/"case/case.yaml")}})
        hist=x/"case/results/fsi.csv"; fields=["step","time","stage_inlet_flow","stage_outlet_flow","stage_wall_flux","stage_mass_residual","endpoint_inlet_flow","target_endpoint_flow","endpoint_outlet_flow","residual","endpoint_min_fluid_j","endpoint_min_solid_j"]
        with hist.open("w",newline="") as stream:
            w=csv.writer(stream); w.writerow(fields)
            for step in (1,2):
                q=9e-7+i*1e-8
                w.writerow([step,.1*step,1e-6,q,1e-6-q,0.,1e-6,1e-6,q,1e-10,1.,1.])
        dump_json(x/"qualification.json",{"state":"NUMERICAL_GATES_PASSED","handoff_sha256":digest(h/"ai_handoff.json"),"source_manifest_sha256":digest(e/"manifest.json"),"run":{"history_sha256":digest(hist),"case_sha256":digest(x/"case/case.yaml"),"solver_sha256":"b"*64}})
        cases.append({"evidence":str(e),"handoff":str(h),"execution":str(x)})
    args=dict(max_mass_m3_s=1e-11,max_inlet_error_m3_s=1e-11,max_residual=1e-7)
    r=compare_fsi_variants(cases[0],{"new":cases[1]},**args)
    assert r["variants"]["new"]["outlet_waveform_rmse_m3_s"]==pytest.approx(1e-8)
    (Path(cases[1]["execution"])/"case/results/fsi.csv").write_text("tampered")
    with pytest.raises(ValueError,match="history"):
        compare_fsi_variants(cases[0],{"new":cases[1]},**args)
