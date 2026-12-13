import json
import numpy as np
import pytest
from eonmedimage.core.image import ImageVolume,Spatial
from eonmedimage.ai_pipeline import ModelSpec,Registry,fingerprint,inventory_digest,audit,compare,consensus,edit_labels,review,require_review,write_evidence,check_evidence
from eonmedimage.ai_pipeline.anatomy import aorta_candidate,dissection_candidate
from eonmedimage.ai_pipeline.adapters import default_registry
from eonmedimage.ai_pipeline.training import fit_supervised

def sample():
    sp=Spatial([3,4,5],[.7,1.2,2],np.diag([-1,1,1]))
    a=np.zeros((5,5,5),np.uint32); a[1:3,1:3,1:3]=1; a[3,1:3,1:3]=2
    src=ImageVolume(a.astype(float),sp)
    pred=src.with_data(a,"label")
    spec=ModelSpec("mock","fixture","1","a"*64,"CT_BODY",(1,2),(1,2))
    return src,pred,spec

def test_registry_and_metrics():
    src,pred,spec=sample()
    reg=Registry()
    reg.register("mock",lambda v,s,device:pred)
    assert fingerprint(reg.run(src,spec))==fingerprint(pred)
    assert set(default_registry()._backends)=={"monai","nnunet","nv-segment-ct","nv-segment-ctmr","totalsegmentator"}
    r=audit(src,pred,spec,ground_truth=pred,min_dice=.99,max_components={1:1})
    assert r["passed"] and r["metrics"]["1"]["dice"]==1
    bad=pred.with_data(np.zeros(pred.shape,np.uint32),"label")
    assert not audit(src,bad,spec)["passed"]
    reg2=Registry(); reg2.register("mock",lambda *a,**k:bad)
    with pytest.raises(ValueError): reg2.run(src,spec)

def test_evidence_replay_and_tampering(tmp_path):
    src,pred,spec=sample()
    receipt=review(src,pred,spec,approved=True,ground_truth=pred,min_dice=1)
    path=write_evidence(tmp_path/"run",src,pred,spec,ground_truth=pred,min_dice=1,receipt=receipt)
    assert check_evidence(path)["passed"]
    with pytest.raises(FileExistsError): write_evidence(path,src,pred,spec)
    (path/"report.json").write_text("{}")
    with pytest.raises(ValueError,match="checksum"): check_evidence(path)

def test_edit_and_consensus():
    src,pred,spec=sample()
    mask=np.zeros(src.shape,bool); mask[1,1,1]=True
    fixed,record=edit_labels(pred,[(1,2,src.with_data(mask,"mask"))],spec.labels)
    assert record["before"]!=record["after"] and fixed.data[1,1,1]==2
    receipt=review(src,pred,spec,approved=True)
    with pytest.raises(ValueError): require_review(src,fixed,spec,receipt)
    with pytest.raises(ValueError): edit_labels(pred,[(2,1,src.with_data(mask,"mask"))],spec.labels)
    out,entropy,ties,report=consensus(src,[pred,fixed],spec.labels)
    assert out.data[1,1,1]==0 and ties.data.sum()==1 and report["tie_voxels"]==1
    assert entropy.data[1,1,1]>0 and compare(src,[pred,pred],spec.labels)[0]["voxel_agreement"]==1
    out,_,ties,_=consensus(src,[pred,pred,fixed],spec.labels)
    assert out.data[1,1,1]==1 and not ties.data.any()

def test_anatomy_review():
    src,pred,spec=sample()
    receipt=review(src,pred,spec,approved=True)
    lumen=aorta_candidate(src,pred,spec,receipt,{"aorta":1,"branch":2},connections=[("aorta","branch")])
    assert lumen.data.sum()==12
    with pytest.raises(ValueError): aorta_candidate(src,pred,spec,{},{"aorta":1})
    from eonmedimage.vascular.dissection import phantom
    d=phantom(); a=np.zeros(d.true_lumen.shape,np.uint32)
    mapping={"true_lumen":1,"false_lumen":2,"flap":3,"wall":4}
    for key,id in mapping.items(): a[getattr(d,key).data]=id
    for i,t in enumerate(d.tears,5): a[t.mask.data]=i; mapping["tear:"+t.name]=i
    src=d.true_lumen.with_data(a.astype(float),"intensity"); pred=src.with_data(a,"label")
    spec=ModelSpec("mock","phantom","1","b"*64,"CT_BODY",tuple(mapping.values()),tuple(mapping.values()))
    actual=dissection_candidate(src,pred,spec,review(src,pred,spec,approved=True),mapping)
    observed,expected=actual.report(),d.report()
    assert {t['name']:t for t in observed.pop('tears')}=={t['name']:t for t in expected.pop('tears')}
    assert observed==expected

def test_inventory(tmp_path):
    (tmp_path/"weights").write_bytes(b"abc")
    a=inventory_digest(tmp_path)
    (tmp_path/"weights").write_bytes(b"def")
    assert inventory_digest(tmp_path)!=a

def test_training_cpu(tmp_path):
    torch=pytest.importorskip("torch")
    src,pred,_=sample()
    other=src.with_data(src.data+0.1)
    report=fit_supervised(torch.nn.Conv3d(1,3,1),[(src,pred)],[(other,pred)],tmp_path/"checkpoint.pt",classes=3,epochs=2,learning_rate=.01,mean=0,std=1)
    assert len(report["history"])==2 and (tmp_path/"checkpoint.pt").exists()
    with pytest.raises(ValueError,match="leakage"):
        fit_supervised(torch.nn.Conv3d(1,3,1),[(src,pred)],[(src,pred)],tmp_path/"bad.pt",classes=3,epochs=1,learning_rate=.01,mean=0,std=1)

def test_monai_pinned_torchscript(tmp_path):
    torch=pytest.importorskip("torch"); pytest.importorskip("monai")
    from eonmedimage.exchange.bundle import digest
    src,pred,_=sample()
    model=torch.nn.Conv3d(1,3,1)
    with torch.no_grad():
        model.weight.zero_(); model.bias.copy_(torch.tensor([0.,1.,0.]))
    path=tmp_path/"m.pt"
    torch.jit.trace(model,torch.zeros(1,1,5,5,5)).save(str(path))
    spec=ModelSpec("monai","fixture","1",digest(path),"CT_BODY",(1,2),(1,))
    result=default_registry().run(src,spec,model_path=path,roi_size=(5,5,5),mean=0,std=1)
    assert np.all(result.data==1)
    bad=ModelSpec("monai","fixture","1","0"*64,"CT_BODY",(1,2),(1,))
    with pytest.raises(ValueError,match="SHA256"):
        default_registry().run(src,bad,model_path=path,roi_size=(5,5,5),mean=0,std=1)


def test_nvidia_subprocess_contract(tmp_path):
    pytest.importorskip("SimpleITK")
    import sys
    from eonmedimage.exchange.bundle import digest
    src,pred,_=sample()
    src=src.with_data(pred.data.astype(np.uint16),"intensity")
    root=tmp_path/"skills_repo"
    skill=root/"skills/nv-segment-ct"
    weights=skill/"bundle"; weights.mkdir(parents=True)
    (weights/"model").write_bytes(b"synthetic-only")
    scripts=skill/"scripts"; scripts.mkdir()
    script=scripts/"run_vista3d.py"
    script.write_text("import sys,json,shutil\nfrom pathlib import Path\n"
                      "out=Path(sys.argv[sys.argv.index('--output-dir')+1])/'result.nii.gz'\n"
                      "shutil.copyfile(sys.argv[1],out)\n"
                      "print(json.dumps({'output':{'path':str(out),'label_set_valid':True}}))\n")
    spec=ModelSpec("nv-segment-ct","contract-fixture","1",inventory_digest(weights),"CT_BODY",(1,2),(1,2))
    config=dict(skills_root=root,python=sys.executable,weights_root=weights,script_sha256=digest(script))
    result=default_registry().run(src,spec,**config)
    assert np.array_equal(result.data,pred.data)
    (weights/"model").write_bytes(b"changed")
    with pytest.raises(ValueError,match="SHA256"):
        default_registry().run(src,spec,**config)

def test_reviewed_cfd_handoff(tmp_path):
    pytest.importorskip("vtk")
    from eonmedimage.phantoms import tube
    from eonmedimage.ai_pipeline.anatomy import prepare_reviewed_cfd
    from eonmedimage.exchange.bundle import check_bundle
    src,mask=tube()
    labels=src.with_data(mask.data.astype(np.uint32),"label")
    spec=ModelSpec("mock","tube","1","a"*64,"CT_BODY",(1,),(1,))
    receipt=review(src,labels,spec,approved=True)
    evidence=write_evidence(tmp_path/"evidence",src,labels,spec,receipt=receipt)
    geometry=json.loads((__import__("pathlib").Path(__file__).resolve().parents[1]/"examples/tube_ports.json").read_text())
    path=prepare_reviewed_cfd(evidence,{"aorta":1},geometry,tmp_path/"handoff")
    assert check_bundle(path/"case")
    handoff=json.loads((path/"ai_handoff.json").read_text())
    assert handoff["prediction_sha256"]==receipt["prediction_sha256"]
    assert "manifest.json" in handoff["downstream_files"]


def test_review_existing_binds_original(tmp_path):
    from eonmedimage.ai_pipeline.evidence import review_existing
    from eonmedimage.exchange.bundle import digest
    src,pred,spec=sample()
    original=write_evidence(tmp_path/"original",src,pred,spec,configuration={"roi_size":[5,5,5]})
    data=pred.data.copy(); data[1,1,1]=2
    corrected=pred.with_data(data,"label")
    reviewed=review_existing(original,corrected,tmp_path/"reviewed",approved=True)
    assert check_evidence(reviewed)["passed"]
    run=json.loads((reviewed/"run.json").read_text())
    edit=json.loads((reviewed/"edit.json").read_text())
    assert run["parent_evidence_sha256"]==digest(original/"manifest.json")
    assert edit["changed_voxels"]==1 and edit["transitions"]==[{"from":1,"to":2,"voxels":1}]
    assert json.loads((reviewed/"configuration.json").read_text())=={"roi_size":[5,5,5]}
    assert not (original/"review.json").exists()
    with pytest.raises(ValueError,match="explicit"):
        review_existing(original,corrected,tmp_path/"unapproved",approved=False)
