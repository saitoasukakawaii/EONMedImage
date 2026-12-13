"""Native format contracts and honest missing-class research evidence."""
from types import SimpleNamespace
import json,sys
import numpy as np
import pytest
from eonmedimage.ai_pipeline.nnunet_checkpoint import (find_checkpoint,exact_checkpoint,final_receipt,check_final,resume_candidate)
from eonmedimage.ai_pipeline.nnunet_evaluation import RawNNUNetEvidenceBackend
from eonmedimage.ai_pipeline.contracts import ModelSpec
from eonmedimage.exchange.bundle import digest,dump_json
from eonmedimage.core.image import ImageVolume
from eonmedimage.ai_pipeline.evidence import write_evidence,check_evidence

@pytest.mark.parametrize("suffix",[".pth",".safetensors"])
def test_final_format_and_exact_name(tmp_path,suffix):
    p=tmp_path/("checkpoint_final"+suffix);p.write_bytes(b"local test fixture")
    r=final_receipt(tmp_path)
    assert r=={"checkpoint_name":p.name,"checkpoint_sha256":digest(p)}
    assert check_final(tmp_path,r)==p
    other=tmp_path/("checkpoint_final"+(".pth" if suffix==".safetensors" else ".safetensors"))
    with pytest.raises(ValueError,match="missing"):exact_checkpoint(tmp_path,other.name)
    other.write_bytes(b"ambiguous")
    with pytest.raises(ValueError,match="ambiguous"):find_checkpoint(tmp_path,"checkpoint_final")
    other.unlink();p.write_bytes(b"changed")
    with pytest.raises(ValueError,match="identity"):check_final(tmp_path,r)

def test_resume_candidate_binds_actual_upstream_choice(tmp_path,monkeypatch):
    import eonmedimage.ai_pipeline.nnunet_checkpoint as mod
    latest=tmp_path/"checkpoint_latest.safetensors";latest.write_bytes(b"older")
    best=tmp_path/"checkpoint_best.safetensors";best.write_bytes(b"newer")
    calls=[]
    def selector(argv,**kw):
        calls.append(argv)
        return SimpleNamespace(returncode=0,stdout=json.dumps(str(best))+"\n")
    monkeypatch.setattr(mod.subprocess,"run",selector)
    with pytest.raises(ValueError,match="digest"):resume_candidate(tmp_path,digest(latest),python=sys.executable)
    assert resume_candidate(tmp_path,digest(best),python=sys.executable)==best and len(calls)==2
    (tmp_path/"checkpoint_final.safetensors").write_bytes(b"finished")
    with pytest.raises(ValueError,match="final checkpoint"):resume_candidate(tmp_path,digest(best))

def test_native_raw_empty_prediction_is_scored_not_hidden(tmp_path,monkeypatch):
    from eonmedimage.ai_pipeline import adapters
    im=ImageVolume(np.zeros((5,5,5),np.float32))
    a=np.zeros(im.shape,np.uint8);a[1,1,1]=1;a[2,2,2]=2
    ref=im.with_data(a,"label")
    spec=ModelSpec("nnunet","test","1","a"*64,"CT_BODY",(1,2),(1,2))
    monkeypatch.setattr(adapters,"nnunet",lambda v,*args,**kw:v.with_data(np.zeros(v.shape,np.uint8),"label"))
    p=RawNNUNetEvidenceBackend().run(im,spec)
    pack=write_evidence(tmp_path/"pack",im,p,spec,ground_truth=ref,min_dice=.8)
    r=check_evidence(pack)
    assert not r["passed"] and r["metrics"]["1"]["dice"]==r["metrics"]["2"]["dice"]==0
    monkeypatch.setattr(adapters,"nnunet",lambda v,*args,**kw:v.with_data(np.full(v.shape,7,np.uint8),"label"))
    with pytest.raises(ValueError,match="unknown"):RawNNUNetEvidenceBackend().run(im,spec)

def test_adapter_no_checkpoint_extension_fallback(tmp_path,monkeypatch):
    import eonmedimage.ai_pipeline.adapters as ad
    from eonmedimage.ai_pipeline.contracts import inventory_digest
    fold=tmp_path/"fold_0";fold.mkdir();ck=fold/"checkpoint_final.safetensors";ck.write_bytes(b"fixture")
    src=ImageVolume(np.zeros((3,3,3),np.float32))
    spec=ModelSpec("nnunet","fixture","1",inventory_digest(tmp_path),"CT_BODY",(1,2),())
    called=[]
    def predict(v,folder,**kw):
        called.append(kw);return v.with_data(np.ones(v.shape,np.uint8),"label")
    monkeypatch.setattr(ad,"nnunet_predict",predict)
    with pytest.raises(ValueError,match="missing"):ad.nnunet(src,spec,device="cpu",model_folder=tmp_path,folds=[0])
    ad.nnunet(src,spec,device="cpu",model_folder=tmp_path,folds=[0],checkpoint_name=ck.name)
    assert len(called)==1 and called[0]["checkpoint_name"]==ck.name
