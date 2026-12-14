import numpy as np
import pytest

from eonmedimage.ai_pipeline import local_ensemble as le,native_chain as nc
from eonmedimage.ai_pipeline import ModelSpec,write_evidence
from eonmedimage.core.image import ImageVolume,Spatial
from eonmedimage.exchange.bundle import digest,dump_json
from eonmedimage.io.volume import read_volume


def test_actual_disk_votes_preserve_abstentions_and_originals(tmp_path,monkeypatch):
    image=ImageVolume(np.arange(64,dtype=np.float32).reshape(4,4,4),Spatial(spacing=[1.,2.,3.]))
    a=np.zeros(image.shape,np.uint8); a[1,1,1]=1; a[2,2,2]=2
    b=a.copy(); b[2,2,2]=1
    models=[]
    for i,data in enumerate((a,b)):
        pack=tmp_path/f"m{i}"
        write_evidence(pack,image,image.with_data(data,"label"),
            ModelSpec("fixture",f"M{i}","1",str(i+1)*64,"CT_BODY",(1,2),()))
        models.append({"evidence":str(pack),"sha256":digest(pack/"manifest.json")})
    spec=tmp_path/"spec.json"
    dump_json(spec,{"schema":le.SCHEMA,"models":models,"min_vote_fraction":.5,
                    "max_voxels":1000,"slab_depth":1,"scratch":str(tmp_path),"max_disk_bytes":100000})
    root=tmp_path/"result"; r=le.run(spec,root)
    assert r["diagnostics"]["abstained_voxels"]==1
    pred=read_volume(root/"evidence/prediction.npz","label")
    mask=read_volume(root/"abstention.npz","mask")
    assert pred.data[1,1,1]==1 and pred.data[2,2,2]==0 and mask.data[2,2,2]
    assert le.verify(spec,root,r["receipt_sha256"])==r
    assert all(digest(le.Path(v["evidence"])/"manifest.json")==v["sha256"] for v in models)
    assert not list(tmp_path.glob(".vote-*"))
    original_check=le.check_evidence
    def fail_second(root):
        if root.name=="m1":
            raise ValueError("injected second-model failure")
        return original_check(root)
    monkeypatch.setattr(le,"check_evidence",fail_second)
    with pytest.raises(ValueError,match="injected second-model failure"):
        le.run(spec,tmp_path/"failed")
    assert not list(tmp_path.glob(".vote-*"))
    assert not (tmp_path/"failed").exists()


def test_native_chain_reuses_completed_stages(tmp_path,monkeypatch):
    from eonmedimage.ai_pipeline.evidence import review_existing
    from eonmedimage.ai_pipeline import anatomy,solver_qualification
    source=ImageVolume(np.zeros((5,5,5),np.float32))
    a=np.zeros(source.shape,np.uint8); a[2,2,2]=1
    labels=source.with_data(a,"label")
    original=tmp_path/"original"
    write_evidence(original,source,labels,ModelSpec("fixture","M","1","a"*64,"CT_BODY",(1,),()))
    reviewed=tmp_path/"reviewed"; review_existing(original,labels,reviewed,approved=True)
    physics=tmp_path/"physics.json"; dump_json(physics,{"reviewed":True})
    solver=tmp_path/"solver"; solver.write_bytes(b"fixture")
    spec=tmp_path/"chain.json"
    dump_json(spec,{"schema":nc.SCHEMA,"original":str(original),"original_sha256":digest(original/"manifest.json"),
        "reviewed":str(reviewed),"reviewed_sha256":digest(reviewed/"manifest.json"),"mapping":{"true_lumen":1},
        "physics":str(physics),"physics_sha256":digest(physics),"solver":str(solver),"solver_sha256":digest(solver),
        "gates":{"max_mass_m3_s":1e-11,"max_inlet_error_m3_s":1e-11,"max_residual":1e-7},
        "timeout_s":60,"allow_disconnected_false_lumen":False})
    root=tmp_path/"run"; sha=nc.create(spec,root)["contract_sha256"]
    assert nc.status(root,sha)["state"]=="REVIEWED_NOT_PREPARED"
    with pytest.raises(ValueError,match="prepare"):
        nc.advance(root,sha,"solve")
    calls=[]
    def prepare(*args,**kwargs): calls.append("prepare"); args[3].mkdir()
    def solve(*args,**kwargs): calls.append("solve"); args[3].mkdir()
    monkeypatch.setattr(anatomy,"prepare_reviewed_fsi",prepare)
    monkeypatch.setattr(solver_qualification,"qualify_fsi",solve)
    monkeypatch.setattr(nc,"_prepared",lambda *a:{"mesh_sha256":"b"*64})
    monkeypatch.setattr(nc,"_solved",lambda *a:{"history_sha256":"c"*64})
    assert nc.advance(root,sha,"prepare")["state"]=="PREPARED_NOT_SOLVED"
    assert nc.advance(root,sha,"prepare")["state"]=="PREPARED_NOT_SOLVED"
    assert nc.advance(root,sha,"solve")["state"]=="NUMERICAL_GATES_CHECKED"
    assert nc.advance(root,sha,"solve")==nc.status(root,sha)
    assert calls==["prepare","solve"]
