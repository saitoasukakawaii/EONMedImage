import json
import numpy as np
import pytest

torch=pytest.importorskip("torch")
from eonmedimage.ai_pipeline import partial_resume as pr
from eonmedimage.ai_pipeline.partial_training import DissectionNet,LABELS
from eonmedimage.core.image import ImageVolume,Spatial
from eonmedimage.exchange.bundle import digest,dump_json
from eonmedimage.io.volume import write_volume


def fixture(root,transfer=False):
    rows=[]; decl={}
    for i,split in enumerate(("train","validation")):
        a=np.zeros((5,5,5),np.uint8)
        a[1:3,1:4,1:4]=1
        a[3,1:4,1:4]=2
        a[2,2,2]=3
        src=ImageVolume(a.astype(np.float32)*10+i,Spatial(spacing=[1.,2.,3.]))
        p,q=root/f"i{i}.npz",root/f"r{i}.npz"
        write_volume(src,p); write_volume(src.with_data(a,"label"),q)
        row={"id":f"C{i}","group":f"G{i}","split":split,"image":p.name,"reference":q.name,
             "image_sha256":digest(p),"reference_sha256":digest(q)}
        rows.append(row)
        decl[row["id"]]={"reviewed":True,"image_sha256":row["image_sha256"],
                        "reference_sha256":row["reference_sha256"],
                        "states":{k:("present" if j<=2 else "partial" if j==3 else "unknown")
                                  for k,j in LABELS.items()}}
    manifest,annotation,policy=(root/x for x in ("dataset.json","declaration.json","policy.json"))
    dump_json(manifest,{"schema":"eonmedimage.ai.dataset.v1","cases":rows})
    dump_json(annotation,{"schema":"eonmedimage.ai.partial-development.v1","class_ids":LABELS,"cases":decl})
    t={"mode":"scratch"}
    if transfer:
        torch.manual_seed(12)
        path=root/"encoder.pt"
        torch.save(DissectionNet(4).encoder.state_dict(),path)
        t={"mode":"lora","encoder_path":str(path),"encoder_sha256":digest(path),"rank":2,"alpha":4.}
    doc={"base":{"channels":4,"transfer":t,"patch_size":[5,5,5],"patches_per_case":2,
          "epochs":3,"learning_rate":.01,"mean":0.,"std":10.,"seed":12,
          "foreground_fraction":.5,"max_case_voxels":1000,"dice_weight":1.,"thin_weight":2.,
          "min_positive_train_groups":{k:int(v<=3) for k,v in LABELS.items()}},
         "geometry":{"volume_weight":.1,"interface_weight":.2},
         "augmentation":{"noise_std":.01,"scale_jitter":.05,"shift_std":.01},
         "ema":{"decay":.9,"warmup_epochs":1,"classes":[3],"thresholds":[.51]*6,
                "min_margin":.01,"consistency_weight":.2,"min_positive_groups":1}}
    dump_json(policy,doc)
    return manifest,annotation,policy


def _state(path):
    return torch.load(path,map_location="cpu",weights_only=True)


def test_actual_epoch_resume_matches_uninterrupted(tmp_path):
    torch.set_num_threads(1)
    args=fixture(tmp_path,transfer=True)
    a,b=tmp_path/"a",tmp_path/"b"
    sa=pr.create_run(*args,a,device="cpu")["contract_sha256"]
    sb=pr.create_run(*args,b,device="cpu")["contract_sha256"]
    assert sa==sb
    first=pr.run_epochs(a,sa,max_epochs=1)
    assert first["epochs_completed"]==1 and first["state"]=="EPOCH_BUDGET_REACHED"
    old=digest(a/"epoch-000001/checkpoint.pt")
    pr.run_epochs(a,sa,max_epochs=2)
    pr.run_epochs(b,sb,max_epochs=3)
    assert digest(a/"epoch-000001/checkpoint.pt")==old
    x,y=pr.verify_final(a,sa),pr.verify_final(b,sb)
    assert x["history"]==y["history"] and x["best_epoch"]==y["best_epoch"]
    for key,v in _state(a/"final/model.pt").items():
        assert torch.equal(v,_state(b/"final/model.pt")[key])
    ca,cb=(_state(k/"epoch-000003/checkpoint.pt") for k in (a,b))
    for key,v in ca["teacher"].items():
        assert torch.equal(v,cb["teacher"][key])
    assert ca["row"]["optimizer_updates"]==2
    assert pr.status(a,sa)["state"]=="DEVELOPMENT_EXPORT_CHECKED"
    before=digest(a/"final/receipt.json")
    assert pr.run_epochs(a,sa,max_epochs=1)["epochs_completed"]==3
    assert digest(a/"final/receipt.json")==before
    # No geometry/pseudo loss influences the shared marginal CE selection metric.
    assert x["best_validation_loss"]==min(v["validation_loss"] for v in x["history"])
    assert x["history"][0]["pseudo_accepted"]=={str(k):0 for k in range(1,7)}


def test_fail_closed_on_lock_and_checkpoint_tamper(tmp_path):
    torch.set_num_threads(1)
    args=fixture(tmp_path)
    root=tmp_path/"run"
    sha=pr.create_run(*args,root,device="cpu")["contract_sha256"]
    pr.run_epochs(root,sha,max_epochs=1)
    (root/"RUNNING.lock").write_text("operator")
    with pytest.raises(FileExistsError):
        pr.run_epochs(root,sha,max_epochs=1)
    (root/"RUNNING.lock").unlink()
    p=root/"epoch-000001/checkpoint.pt"
    with p.open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError,match="identity"):
        pr.status(root,sha)


def test_unsupported_ema_winner_abstains():
    class Teacher(torch.nn.Module):
        def forward(self,x):
            y=torch.zeros(1,7,*x.shape[2:])
            y[:,4]=12.
            y[:,3]=10.
            return y
    logits=pr._teacher_logits(Teacher(),torch.zeros(1,1,2,2,2),[3])
    assert not torch.count_nonzero(logits)
