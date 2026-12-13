import json
from pathlib import Path
import numpy as np
import pytest
from eonmedimage.core.image import ImageVolume,Spatial
from eonmedimage.io.volume import write_volume,read_volume
from eonmedimage.exchange.bundle import digest
from eonmedimage.ai_pipeline import ModelSpec,Registry,write_evidence
from eonmedimage.ai_pipeline.dataset import load_manifest,export_nnunet
from eonmedimage.ai_pipeline.cohort import run_cohort
from eonmedimage.ai_pipeline.evidence import review_existing
from eonmedimage.ai_pipeline.qualification import check_review_chain,export_labels

def dataset(tmp):
    rows=[]
    for i,split in enumerate(("train","validation","test","test")):
        a=np.zeros((5,5,5),np.uint32); a[1:4,1:4,1:3]=1; a[1:4,1:4,3]=2
        sp=Spatial([1,2,3],[.5,1,2],np.diag([-1,1,1]))
        image=ImageVolume(a.astype(float)*100+i,sp); ref=image.with_data(a,"label")
        p=tmp/f"image{i}.npz"; q=tmp/f"ref{i}.npz"
        write_volume(image,p); write_volume(ref,q)
        rows.append({"id":f"Case_{i}","group":f"Group_{i}","split":split,"image":p.name,"reference":q.name,"image_sha256":digest(p),"reference_sha256":digest(q)})
    path=tmp/"dataset.json"; path.write_text(json.dumps({"schema":"eonmedimage.ai.dataset.v1","cases":rows}))
    return path,rows

def test_dataset_groups_and_nnunet(tmp_path):
    path,rows=dataset(tmp_path)
    assert len(load_manifest(path))==4
    rows[1]["group"]=rows[0]["group"]
    path.write_text(json.dumps({"schema":"eonmedimage.ai.dataset.v1","cases":rows}))
    with pytest.raises(ValueError,match="group leakage"): load_manifest(path)
    rows[1]["group"]="Group_1"; path.write_text(json.dumps({"schema":"eonmedimage.ai.dataset.v1","cases":rows}))
    pytest.importorskip("SimpleITK")
    d=export_nnunet(path,tmp_path/"nn",dataset_id=101,name="Synthetic",labels={"background":0,"a":1,"b":2},channel_name="CT")
    assert json.loads((d/"splits_final.json").read_text())==[{"train":["Case_0"],"val":["Case_1"]}]
    assert not (d/"Dataset101_Synthetic"/"labelsTr"/"Case_2.nii.gz").exists()

def test_cohort_reuse_and_fail_closed(tmp_path):
    path,_=dataset(tmp_path)
    spec=ModelSpec("fixture","synthetic","1","a"*64,"CT_BODY",(1,2),(1,2))
    config=tmp_path/"model.json"; config.write_text(json.dumps({"model":spec.to_dict(),"config":{}}))
    reg=Registry(); calls=[]
    def predict(v,s,*,device):
        calls.append(1)
        return v.with_data((v.data//100).astype(np.uint32),"label")
    reg.register("fixture",predict)
    out=tmp_path/"result"
    r=run_cohort(path,config,out,min_dice=.99,min_cases=2,min_reference_cases=2,registry=reg)
    assert r["passed"] and len(calls)==2 and r["per_class"]["1"]["mean_dice"]==1
    r=run_cohort(path,config,out,min_dice=.99,min_cases=2,min_reference_cases=2,registry=reg,reuse=True)
    assert r["passed"] and all(x["reused"] for x in r["cases"]) and len(calls)==2
    (out/"Case_2"/"report.json").write_text("{}")
    r=run_cohort(path,config,out,min_dice=.99,min_cases=2,min_reference_cases=2,registry=reg,reuse=True)
    assert not r["passed"] and r["coverage_gaps"]==["1","2"]
    with pytest.raises(ValueError,match="contract changed"):
        run_cohort(path,config,out,min_dice=.9,min_cases=2,min_reference_cases=2,registry=reg,reuse=True)

def test_review_chain_and_source_identity(tmp_path):
    path,_=dataset(tmp_path); src,pred=load_manifest(path)[0].load()
    spec=ModelSpec("fixture","synthetic","1","a"*64,"CT_BODY",(1,2),(1,2))
    a=write_evidence(tmp_path/"original",src,pred,spec,configuration={})
    data=pred.data.copy(); data[1,1,1]=2
    b=review_existing(a,pred.with_data(data,"label"),tmp_path/"reviewed",approved=True)
    assert check_review_chain(a,b)["changed_voxels"]==1
    assert export_labels(a,tmp_path/"image0.npz",tmp_path/"labels.npz")==[1,2]
    assert np.array_equal(read_volume(tmp_path/"labels.npz","label").data,pred.data)
    with pytest.raises(ValueError,match="source"):
        export_labels(a,tmp_path/"image1.npz",tmp_path/"wrong.npz")
