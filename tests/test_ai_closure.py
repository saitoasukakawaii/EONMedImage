"""Synthetic actual training and adversarial split/ROI regression tests."""
import json
from pathlib import Path
import numpy as np
import pytest
from eonmedimage.core.image import ImageVolume,Spatial
from eonmedimage.io.volume import write_volume
from eonmedimage.exchange.bundle import digest,dump_json
from eonmedimage.ai_pipeline.cascade_study import prepare_coarse,prepare_fine,train_cascade,evaluate_cascade
from eonmedimage.ai_pipeline.semi_study import split_development,train_ablation,evaluate_ablation
from eonmedimage.ai_pipeline.dataset import load_manifest

def dataset(root):
    rows=[]
    for i,split in enumerate(("train","train","validation","test","test")):
        data=np.zeros((16,16,16),np.uint8)
        data[3:8,3:13,3:13]=1; data[8:13,3:13,3:13]=2
        src=ImageVolume(data.astype(np.float32)*150-100+i,Spatial([2,3,4],[1,1,1],np.diag([-1,1,1])))
        ref=src.with_data(data,"label")
        p=root/f"image{i}.npz"; q=root/f"ref{i}.npz"
        write_volume(src,p); write_volume(ref,q)
        rows.append({"id":f"Case_{i}","group":f"Group_{i}","split":split,"image":p.name,"reference":q.name,
                     "image_sha256":digest(p),"reference_sha256":digest(q)})
    path=root/"dataset.json"; dump_json(path,{"schema":"eonmedimage.ai.dataset.v1","cases":rows})
    return path

def roi():
    return {"coarse_spacing_mm":[2.,2.,2.],"fine_spacing_mm":[1.,1.,1.],
            "margin_mm":4.,"max_voxels":100_000}

def test_development_roi_never_reads_heldout(tmp_path):
    manifest=dataset(tmp_path)
    for c in load_manifest(manifest,verify=False):
        if c.split=="test": c.image.unlink(); c.reference.unlink()
    p=prepare_coarse(manifest,tmp_path/"coarse",roi())
    assert {c.split for c in load_manifest(p)}=={"train","validation"}
    predict=lambda v:v.with_data((v.data>-25).astype(np.uint8),"label")
    out=prepare_fine(manifest,tmp_path/"fine",roi(),predict,coarse_asset_sha256="a"*64,min_coverage=.99)
    receipt=json.loads((out.parent/"receipt.json").read_text())
    assert all(min(x["coverage"].values())==1 for x in receipt["details"])
    empty=lambda v:v.with_data(np.zeros(v.shape,np.uint8),"label")
    with pytest.raises(ValueError,match="no ROI"):
        prepare_fine(manifest,tmp_path/"bad",roi(),empty,coarse_asset_sha256="b"*64,min_coverage=.99)
    with pytest.raises(ValueError,match="field-of-view"):
        prepare_fine(manifest,tmp_path/"wide",{**roi(),"max_roi_fraction":.01},predict,coarse_asset_sha256="c"*64,min_coverage=.99)
    assert not (tmp_path/"bad").exists()
    (tmp_path/"image0.npz").write_bytes(b"tampered")
    with pytest.raises(ValueError,match="source bytes"):
        prepare_coarse(manifest,tmp_path/"coarse",roi(),reuse=True)

def test_actual_unet_forward_backward():
    torch=pytest.importorskip("torch")
    from eonmedimage.ai_pipeline.unet import PatchUNet3D
    model=PatchUNet3D(3,channels=4,depth=2)
    x=torch.randn(1,1,7,9,11)
    logits=model(x)
    assert tuple(logits.shape)==(1,3,7,9,11)
    logits.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())

def test_actual_two_stage_train_and_original_grid_score(tmp_path):
    pytest.importorskip("torch"); pytest.importorskip("monai")
    manifest=dataset(tmp_path)
    common={"patch_size":[6,6,6],"patches_per_case":5,"epochs":10,"learning_rate":.03,
            "mean":0.,"std":100.,"seed":17,"foreground_fraction":.65,"loss":{"kind":"ce"},"amp":False}
    spec=tmp_path/"cascade.json"
    dump_json(spec,{"coarse":{"model":{"kind":"baseline","classes":2,"channels":4},"policy":common},
         "fine":{"model":{"kind":"baseline","classes":3,"channels":4},"policy":{**common,"foreground_sampling":"class"}},
         "roi":{**roi(),"margin_mm":6.},"min_development_coverage":.95,"min_test_dice":0.,"max_host_bytes":10_000_000})
    root=tmp_path/"run"
    r=train_cascade(manifest,spec,root)
    assert r["state"]=="TRAINED_NOT_HELD_OUT_QUALIFIED"
    assert not (root/"test").exists()
    c=load_manifest(root/"fine-dev"/"dataset.json")
    assert {x.split for x in c}=={"train","validation"}
    same=train_cascade(manifest,spec,root,reuse=True)
    assert same==r
    e=evaluate_cascade(manifest,root)
    assert len(e["cases"])==2
    assert all("metrics" in x for x in e["cases"])
    from eonmedimage.ai_pipeline.evidence import check_evidence
    from eonmedimage.ai_pipeline.contracts import fingerprint
    for c in load_manifest(manifest):
        if c.split=="test":
            image,ref=c.load(); p=check_evidence(root/"test"/c.id)
            assert p["input_sha256"]==fingerprint(image) and p["ground_truth_sha256"]==fingerprint(ref)
    assert evaluate_cascade(manifest,root,reuse=True)==e

def test_actual_semi_training_with_withheld_reference_unavailable(tmp_path):
    pytest.importorskip("torch"); pytest.importorskip("monai")
    manifest=dataset(tmp_path)
    with pytest.raises(ValueError,match="training groups"): split_development(manifest,["Group_3"])
    withheld=tmp_path/"ref1.npz"; backup=tmp_path/"withheld.tmp"; withheld.rename(backup)
    spec=tmp_path/"semi.json"
    dump_json(spec,{"model":{"kind":"baseline","classes":3,"channels":4},"unlabeled_train_groups":["Group_1"],
        "patch_size":[6,6,6],"epochs":2,"steps_per_epoch":3,"learning_rate":.01,"mean":0.,"std":100.,
        "seed":17,"threshold":.6,"weight":.5,"ema":.9,"strong_noise_std":3.,"min_test_dice":0.,"max_host_bytes":10_000_000})
    root=tmp_path/"run"
    r=train_ablation(manifest,spec,root)
    assert set(r["models"])=={"supervised","ema"} and all(len(v["history"])==2 for v in r["models"].values())
    assert not (root/"ema-test").exists()
    assert train_ablation(manifest,spec,root,reuse=True)==r
    backup.rename(withheld)
    e=evaluate_ablation(manifest,root)
    assert set(e["models"])=={"supervised","ema"}
    assert all(len(v["cases"])==2 for v in e["models"].values())
