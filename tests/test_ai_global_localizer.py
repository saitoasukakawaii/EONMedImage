"""Actual whole-field model and prediction-only ROI tests."""
import json
import numpy as np
import pytest
from eonmedimage.ai_pipeline.global_localizer import (full_field,reference_box,canonical_box,physical_bounds,
    train_localizer,evaluate_localizer,predict_localization,box_loss)
from eonmedimage.core.image import ImageVolume,Spatial
from eonmedimage.io.volume import write_volume
from eonmedimage.exchange.bundle import digest,dump_json

def sample(i=0):
    a=np.zeros((16,20,24),np.uint8); a[5:8,7:12,4:20]=1; a[8:10,7:12,4:20]=2
    src=ImageVolume(a.astype(np.float32)*150-100+i,Spatial([3,4,5],[.8,1.,1.5],np.diag([-1,1,1])))
    return src,src.with_data(a,"label")

def test_physical_orientation_and_bounds():
    image,ref=sample()
    # A physical axis permutation/reflection must preserve canonical input and box.
    p=[1,0,2]; d=image.spatial.direction[:,p]; origin=image.spatial.origin
    sp=Spatial(origin,image.spatial.spacing[p],d)
    other=ImageVolume(np.transpose(image.data,p),sp)
    label=ImageVolume(np.transpose(ref.data,p),sp,"label")
    np.testing.assert_allclose(full_field(image,[8,8,8],[-200,600]),full_field(other,[8,8,8],[-200,600]),atol=1e-6)
    canon=canonical_box(image,reference_box(ref))
    np.testing.assert_allclose(canon,canonical_box(other,reference_box(label)),atol=1e-7)
    np.testing.assert_allclose(canonical_box(image,canon,inverse=True),reference_box(ref),atol=1e-7)
    lo,hi,frac,ok=physical_bounds(image,reference_box(ref),margin_mm=0,max_roi_fraction=.65)
    assert lo.tolist()==[5,7,4] and hi.tolist()==[10,12,20] and ok
    assert frac==pytest.approx(5*5*16/(16*20*24))
    with pytest.raises(ValueError,match="invalid"):
        physical_bounds(image,[.8,0,0,.2,1,1],margin_mm=0,max_roi_fraction=.65)

def test_box_loss_undercoverage():
    torch=pytest.importorskip("torch")
    t=torch.tensor([[.2,.2,.2,.8,.8,.8]])
    small=torch.tensor([[.3,.3,.3,.7,.7,.7]],requires_grad=True)
    big=torch.tensor([[.1,.1,.1,.9,.9,.9]],requires_grad=True)
    l=box_loss(small,t,4.)
    assert l>box_loss(big,t,4.)
    l.backward()
    assert torch.isfinite(small.grad).all()

def test_actual_train_no_test_data_and_frozen_evaluation(tmp_path):
    pytest.importorskip("torch")
    rows=[]; absent=[]
    for i,split in enumerate(("train","train","validation","test","test")):
        image,ref=sample(i)
        p=tmp_path/f"im{i}.npz"; q=tmp_path/f"ref{i}.npz"; write_volume(image,p); write_volume(ref,q)
        rows.append({"id":f"Case_{i}","group":f"Group_{i}","split":split,"image":p.name,"reference":q.name,
            "image_sha256":digest(p),"reference_sha256":digest(q)})
        if split=="test":
            for path in (p,q):
                backup=path.with_suffix(".hidden"); path.rename(backup); absent.append((path,backup))
    manifest=tmp_path/"dataset.json"; dump_json(manifest,{"schema":"eonmedimage.ai.dataset.v1","cases":rows})
    spec=tmp_path/"spec.json"
    dump_json(spec,{"grid":[8,8,8],"channels":4,"epochs":2,"learning_rate":.001,"seed":3,
        "hu_window":[-200,600],"margins_mm":[1.,3.],"min_coverage":.95,"max_roi_fraction":.65,"undercoverage_weight":4.})
    root=tmp_path/"run"
    result=train_localizer(manifest,spec,root)
    assert result["state"]=="DEVELOPMENT_TRAINED" and len(result["history"])==2
    assert result["validation"]["median"]["passed"]
    assert train_localizer(manifest,spec,root,reuse=True)==result
    assert not (root/"test-result.json").exists()
    for path,backup in absent: backup.rename(path)
    out=evaluate_localizer(manifest,root)
    assert out["case_count"]==2 and out["models"]["median"]["passed"]
    assert evaluate_localizer(manifest,root)==out
    (root/"model.pt").write_bytes(b"tampered")
    with pytest.raises(ValueError,match="identity"):
        predict_localization(sample()[0],root)
