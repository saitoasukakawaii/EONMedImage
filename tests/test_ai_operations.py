import json,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from eonmedimage.core.image import ImageVolume,Spatial
from eonmedimage.exchange.bundle import digest,dump_json
from eonmedimage.io.volume import write_volume
from eonmedimage.ai_pipeline import ModelSpec,write_evidence
from eonmedimage.ai_pipeline.scheduler import parse_accounting,register_job,poll_job
from eonmedimage.ai_pipeline.jobs import create_training_job
from eonmedimage.ai_pipeline.volume_cache import build_cache,CachedCase
from eonmedimage.ai_pipeline.active_learning import rank_pool
from eonmedimage.ai_pipeline.mesh_uncertainty import mark_cells
from eonmedimage.ai_pipeline.coupling_exchange import audit_junction_volumes,UPSTREAM
from eonmedimage.ai_pipeline.research_workflow import audit_workflow
from eonmedimage.ai_pipeline.distributed import partition_indices

def dataset(root):
    rows=[]; vols=[]
    for i,s in enumerate(("train","validation","test")):
        a=np.zeros((7,7,7),np.uint8); a[1:3,1:6,1:6]=1; a[4:6,1:6,1:6]=2
        src=ImageVolume(a.astype(np.float32)*100+i,Spatial([5,7,9],[1,1,1],np.diag([-1,1,1])))
        ref=src.with_data(a,"label")
        p=root/f"i{i}.npz"; q=root/f"r{i}.npz"; write_volume(src,p); write_volume(ref,q)
        rows.append({"id":f"Case_{i}","group":f"Group_{i}","split":s,"image":p.name,"reference":q.name,"image_sha256":digest(p),"reference_sha256":digest(q)})
        vols.append((src,ref))
    path=root/"dataset.json"; dump_json(path,{"schema":"eonmedimage.ai.dataset.v1","cases":rows})
    return path,vols

def test_scheduler_ledger(tmp_path):
    data,_=dataset(tmp_path)
    config=tmp_path/"train.json"; dump_json(config,{})
    root=create_training_job(tmp_path/"job",python=sys.executable,manifest=data,configuration=config,run_dir=tmp_path/"run",
        cpus=2,memory_gib=4,gpus=0,walltime_minutes=20,partition="cpu",device="cpu")
    register_job(root,"123",submitted_by_operator=True)
    def runner(args,**kwargs):
        return SimpleNamespace(returncode=0,stdout="123|COMPLETED|0:0|25|\n123.batch|COMPLETED|0:0|25|\n")
    assert poll_job(root,_run=runner)["state"]=="COMPLETED"
    assert parse_accounting("123|COMPLETED|1:0|1|","123")["state"]=="FAILED"
    with pytest.raises(ValueError,match="ambiguous"): parse_accounting("123|RUNNING|0:0|1|\n123|RUNNING|0:0|2|","123")
    def missing(args,**kwargs): return SimpleNamespace(returncode=0,stdout="")
    assert poll_job(root,_run=missing)["state"]=="UNKNOWN"
    (root/"submit.sh").write_text("changed")
    with pytest.raises(ValueError,match="identity"): poll_job(root,_run=runner)

def test_cache_and_cached_training(tmp_path):
    data,vols=dataset(tmp_path)
    root=build_cache(data,tmp_path/"cache",max_bytes=1_000_000)
    c=CachedCase(root,data,"Case_0"); im,ref=c.patch([1,2,1],[3,3,3])
    np.testing.assert_array_equal(im.data,vols[0][0].data[1:4,2:5,1:4])
    np.testing.assert_allclose(im.spatial.origin,vols[0][0].spatial.world([1,2,1]))
    assert c.label_inventory()[0]=={0,1,2}
    with pytest.raises(ValueError,match="bounds"): c.patch([6,0,0],[2,2,2])
    pytest.importorskip("torch")
    from eonmedimage.ai_pipeline.patch_training import train_patches
    cfg=tmp_path/"train.json"
    dump_json(cfg,{"model":{"kind":"baseline","classes":3,"channels":4},"cache_dir":str(root),
        "policy":{"patch_size":[5,5,5],"patches_per_case":2,"epochs":1,"learning_rate":.01,"mean":0.,"std":100.,
            "seed":17,"foreground_fraction":1.,"loss":{"kind":"ce"},"amp":False}})
    result=train_patches(data,cfg,tmp_path/"trained")
    assert result["completed_epochs"]==1 and result["state"]=="TRAINED_NOT_HELD_OUT_QUALIFIED"
    with (root/"Case_1"/"label.npy").open("ab") as stream: stream.write(b"x")
    with pytest.raises(ValueError,match="cache byte"): CachedCase(root,data,"Case_1")

def test_rank_pool_rejects_known_groups(tmp_path):
    data,vols=dataset(tmp_path)
    image=vols[0][0].with_data(vols[0][0].data+20)
    p=vols[0][1]
    alt=p.data.copy(); alt[1:3,1:6,1:6]=2; q=p.with_data(alt,"label")
    roi=image.with_data(np.ones(image.shape,bool),"mask")
    candidate={"case":"new","group":"new_group","image":image,"predictions":[p,q],"roi":roi}
    r=rank_pool(data,[candidate],labels=[1,2],budget=1)
    assert r["selected"][0]["mean_vote_disagreement"]>0
    with pytest.raises(ValueError,match="overlap"):
        rank_pool(data,[{**candidate,"group":"Group_2"}],labels=[1,2],budget=1)
    with pytest.raises(ValueError,match="duplicate"):
        rank_pool(data,[{**candidate,"image":vols[0][0]}],labels=[1,2],budget=1)

def test_semisupervised_step():
    torch=pytest.importorskip("torch"); import copy
    from eonmedimage.ai_pipeline.semisupervised import consistency_step
    model=torch.nn.Conv3d(1,2,1); teacher=copy.deepcopy(model)
    with torch.no_grad(): teacher.weight.zero_(); teacher.bias.copy_(torch.tensor([0.,5.]))
    x=torch.ones((1,1,3,3,3)); y=torch.ones((1,3,3,3),dtype=torch.long)
    opt=torch.optim.SGD(model.parameters(),lr=.01)
    r=consistency_step(model,teacher,opt,x,y,x,x*.9,threshold=.8,weight=.5,ema=.9,classes=2)
    assert r["accepted_fraction"]==1 and r["consistency_loss"]>0
    with torch.no_grad(): teacher.weight.zero_(); teacher.bias.zero_()
    r=consistency_step(model,teacher,opt,x,y,x,x,threshold=.9,weight=.5,ema=.9,classes=2)
    assert r["accepted_fraction"]==0 and r["consistency_loss"]==0

def test_mesh_marks_and_partitions():
    u=np.zeros((5,5,5),np.float32); u[1:3,1:3,1:3]=1
    im=ImageVolume(u)
    p=np.array([[1,1,1],[2,1,1],[1,2,1],[1,1,2],[4,4,4],[3,4,4],[4,3,4],[4,4,3]])*.001
    ids,score=mark_cells(p,np.array([[0,1,2,3],[4,5,6,7]]),im,threshold=.5,max_cells=1)
    assert ids==[1] and score[0]==1 and score[1]==0
    a=partition_indices(10,2,0,seed=1,epoch=2); b=partition_indices(10,2,1,seed=1,epoch=2)
    assert set(a)|set(b)==set(range(10)) and not set(a)&set(b)
    with pytest.raises(ValueError,match="equal"): partition_indices(9,2,0,seed=1,epoch=2)

def test_coupling_sign_and_workflow(tmp_path):
    domains={"d3":{"dimension":"3D","ports":[{"index":0,"tag":1,"native_volume_sign":-1},{"index":1,"tag":2,"native_volume_sign":-1}]},
             "d0":{"dimension":"0D","ports":[{"index":0,"tag":10,"native_volume_sign":1},{"index":1,"tag":20,"native_volume_sign":1}]}}
    exchange={"schema":"eonmedimage.ai.coupling-exchange.v1","upstream_revision":UPSTREAM,
              "domains":domains,"3d_tags":[1,2],"junctions":[{"name":"in","ports":[["d3",0],["d0",0]]},{"name":"out","ports":[["d3",1],["d0",1]]}]}
    args={"macro_step_s":.01,"abs_flow_tol":1e-12,"rel_flow_tol":1e-8}
    assert audit_junction_volumes(exchange,{"d3":[1e-8,-2e-8],"d0":[1e-8,-2e-8]},**args)["passed"]
    assert not audit_junction_volumes(exchange,{"d3":[1e-8,-2e-8],"d0":[2e-8,-2e-8]},**args)["passed"]
    data,vols=dataset(tmp_path); im,ref=vols[0]
    spec=ModelSpec("fixture","synthetic","1","a"*64,"CT_BODY",(1,2),(1,2))
    ev=write_evidence(tmp_path/"evidence",im,ref,spec,ground_truth=ref,min_dice=1)
    path=tmp_path/"workflow.json"; doc={"schema":"eonmedimage.ai.research-workflow.v1","stages":{
        "seg":{"depends_on":[],"check":{"kind":"evidence","path":str(ev),"require_reference":True}},
        "missing":{"depends_on":["seg"],"check":{"kind":"evidence","path":str(tmp_path/"absent"),"require_reference":True}},
        "last":{"depends_on":["missing"],"check":{"kind":"evidence","path":str(ev),"require_reference":True}}}}
    dump_json(path,doc); result=audit_workflow(path,tmp_path/"run")
    assert not result["passed"] and result["stages"]["seg"]["passed"] and result["stages"]["last"]["state"]=="BLOCKED"
    assert audit_workflow(path,tmp_path/"run",reuse=True)==result
    doc["stages"]["seg"]["depends_on"]=["last"]; dump_json(path,doc)
    with pytest.raises(ValueError,match="cyclic"): audit_workflow(path,tmp_path/"other")


def test_nnunet_continuation_no_cold_restart(tmp_path,monkeypatch):
    from eonmedimage.ai_pipeline.nnunet_resume import continue_nnunet
    from eonmedimage.ai_pipeline.contracts import inventory_digest
    import eonmedimage.ai_pipeline.nnunet_resume as mod
    manifest,_=dataset(tmp_path)
    root=tmp_path/"run"; raw=root/"export"; pre=root/"preprocessed"/"Dataset101_Test"
    model=root/"results/Dataset101_Test/nnUNetTrainer__nnUNetPlans__3d_fullres"
    fold=model/"fold_0"
    for p in (raw,pre,fold): p.mkdir(parents=True)
    dump_json(raw/"receipt.json",{"dataset_manifest_sha256":digest(manifest)})
    for p in (raw,pre): dump_json(p/"splits_final.json",[{"train":["Case_0"],"val":["Case_1"]}])
    latest=fold/"checkpoint_latest.pth"; latest.write_bytes(b"local checkpoint fixture")
    exe=tmp_path/"trainer"; exe.write_text("test double")
    called=[]
    def run(argv,**kwargs):
        called.append(argv)
        assert "-c" in argv and argv[0]==str(exe) and kwargs["env"]["nnUNet_preprocessed"]==str(root/"preprocessed")
        (fold/"checkpoint_final.pth").write_bytes(b"fixture final checkpoint")
    monkeypatch.setattr(mod.subprocess,"run",run)
    kw=dict(dataset_id=101,name="Test",trainer="nnUNetTrainer",train_executable=exe,
        checkpoint_sha256=digest(latest),preprocessed_sha256=inventory_digest(pre),fold_sha256=digest(pre/"splits_final.json"),device="cpu",approved=True)
    with pytest.raises(ValueError,match="digest"): continue_nnunet(manifest,root,**{**kw,"checkpoint_sha256":"0"*64})
    assert not called
    r=continue_nnunet(manifest,root,**kw)
    assert r["state"]=="TRAINED_NOT_HELD_OUT_QUALIFIED" and len(called)==1
    assert continue_nnunet(manifest,root,**kw)["reused"] and len(called)==1

def test_fsi_batch_reuses_and_rejects_changed_contract(tmp_path,monkeypatch):
    import eonmedimage.ai_pipeline.fsi_batch as mod
    exe=tmp_path/"solver"; exe.write_bytes(b"test-double")
    h=tmp_path/"handoff"; h.mkdir(); (h/"ai_handoff.json").write_text("{}")
    e=tmp_path/"evidence"; e.mkdir()
    calls=[]
    monkeypatch.setattr(mod,"check_handoff",lambda *args:{"scope":"PREPARED_NOT_SOLVED","source_manifest_sha256":"a"*64})
    def qualify(ev,ha,solver,destination,**kw):
        calls.append(str(destination)); destination.mkdir(); return {"audit":{"passed":True}}
    def read(entry,gates):
        assert Path(entry["execution"]).is_dir()
        return {"solver":digest(exe),"history_sha256":"b"*64,"metrics":{"volume":1.}}
    monkeypatch.setattr(mod,"qualify_fsi",qualify); monkeypatch.setattr(mod,"_read_case",read)
    cases={"baseline":{"evidence":str(e),"handoff":str(h)}}; gates={"max_mass_m3_s":1e-11,"max_inlet_error_m3_s":1e-11,"max_residual":1e-7}
    dest=tmp_path/"batch"; kw=dict(executable=exe,solver_sha256=digest(exe),gates=gates)
    assert mod.run_fsi_batch(cases,dest,**kw)["passed"] and len(calls)==1
    r=mod.run_fsi_batch(cases,dest,reuse=True,**kw)
    assert r["cases"]["baseline"]["reused"] and len(calls)==1
    (h/"ai_handoff.json").write_text("changed")
    with pytest.raises(ValueError,match="contract"): mod.run_fsi_batch(cases,dest,reuse=True,**kw)
