"""Deterministic sampling, bounded class index, real cached training and audit."""
import json
import numpy as np
import pytest
from eonmedimage.ai_pipeline.patch_sampling import ForegroundIndex,iter_patches
from eonmedimage.ai_pipeline.volume_cache import build_cache,CachedCase
from eonmedimage.ai_pipeline.patch_training import train_patches,_patches
from eonmedimage.ai_pipeline.median_locator import prepare_median_locator
from eonmedimage.ai_pipeline.box_cascade import train_box_cascade,evaluate_box_cascade
from eonmedimage.ai_pipeline.dataset import load_manifest
from eonmedimage.exchange.bundle import dump_json,digest
from test_ai_operations import dataset
from test_ai_box_cascade import _dataset,_fine

@pytest.mark.parametrize("mode",["voxel","class"])
def test_rank_draw_matches_explicit_full_index(mode):
    a=np.zeros((8,9,10),np.uint8)
    a[1:6,2:7,1:9]=1; a[7,8,9]=2
    idx=ForegroundIndex.build(a,block=37,by_class=mode=="class")
    assert idx.ids==(0,1,2)
    g=np.random.default_rng(23); h=np.random.default_rng(23)
    flat=a.ravel()
    for _ in range(100):
        if mode=="class": k=int(h.choice([1,2])); explicit=np.flatnonzero(flat==k)
        else: explicit=np.flatnonzero(flat)
        assert idx.draw(a,g,mode=mode)==int(h.choice(explicit))
    assert idx.foreground[-1]==201
    if mode=="class": assert idx.classes[1][-1]==200 and idx.classes[2][-1]==1

def test_rare_class_sampling_and_bounded_index():
    a=np.ones((9,9,9),np.uint8);a[0,0,0]=2
    idx=ForegroundIndex.build(a,block=31,by_class=True)
    rng=np.random.default_rng(73)
    values=[a.ravel()[idx.draw(a,rng,mode="class")] for _ in range(3000)]
    assert .45<np.mean(np.asarray(values)==2)<.55
    with pytest.raises(ValueError,match="budget"): ForegroundIndex.build(a,block=1,by_class=True,max_index_bytes=16)
    with pytest.raises(ValueError,match="empty foreground"): ForegroundIndex.build(np.zeros_like(a))
    # A mismatched inventory must not silently produce incorrect offsets.
    a[0,0,0]=1
    with pytest.raises(ValueError,match="differs"):
        for _ in range(30): idx.draw(a,rng,mode="class")

@pytest.mark.parametrize("mode",["voxel","class"])
@pytest.mark.parametrize("validation",[False,True])
def test_cached_and_decoded_patches_identical(tmp_path,mode,validation):
    manifest,vols=dataset(tmp_path)
    root=build_cache(manifest,tmp_path/"cache",max_bytes=1_000_000)
    cache=CachedCase(root,manifest,"Case_0")
    policy={"patch_size":[3,3,3],"patches_per_case":30,"foreground_fraction":.7,
            "foreground_sampling":mode,"mean":0.,"std":100.,"loss":{"kind":"ce"}}
    index=cache.sampling_index(block=31,by_class=mode=="class")
    a=list(cache.patches(policy,np.random.default_rng(21),validation=validation,inventory=index))
    b=list(_patches(*vols[0],policy,np.random.default_rng(21),validation=validation))
    for (x,y),(z,w) in zip(a,b):
        np.testing.assert_array_equal(x,z);np.testing.assert_array_equal(y,w)

def test_actual_class_cached_training_resume_equivalence(tmp_path):
    pytest.importorskip("torch")
    manifest,_=dataset(tmp_path)
    cache=build_cache(manifest,tmp_path/"cache",max_bytes=1000000)
    cfg={"model":{"kind":"baseline","classes":3,"channels":4},
         "policy":{"patch_size":[5,5,5],"patches_per_case":4,"epochs":2,"learning_rate":.01,
                   "mean":0.,"std":100.,"seed":17,"foreground_fraction":.75,
                   "foreground_sampling":"class","loss":{"kind":"ce"},"amp":False}}
    plain=tmp_path/"plain.json";dump_json(plain,cfg)
    cached=tmp_path/"cache.json";dump_json(cached,{**cfg,"cache_dir":str(cache)})
    a=train_patches(manifest,plain,tmp_path/"plain")
    b=train_patches(manifest,cached,tmp_path/"cached",max_epochs_this_run=1)
    old=digest(tmp_path/"cached/epoch-000001/checkpoint.pt")
    c=train_patches(manifest,cached,tmp_path/"cached",resume=True)
    assert a["history"]==c["history"] and b["history"]==c["history"][:1]
    assert digest(tmp_path/"cached/epoch-000001/checkpoint.pt")==old
    assert train_patches(manifest,cached,tmp_path/"cached",resume=True)==c

def test_actual_cached_box_cascade_and_tamper(tmp_path):
    pytest.importorskip("torch");pytest.importorskip("monai")
    manifest=_dataset(tmp_path)
    missing=[]
    for c in load_manifest(manifest,verify=False):
        if c.split=="test":
            for p in (c.image,c.reference):
                hidden=p.with_suffix(".hidden");p.rename(hidden);missing.append((p,hidden))
    loc=tmp_path/"locator"
    prepare_median_locator(manifest,{"margins_mm":[2.,4.],"min_coverage":.95,"max_roi_fraction":.65},loc)
    spec=tmp_path/"fine.json";dump_json(spec,{**_fine("median"),"cache_max_bytes":1000000})
    run=tmp_path/"run"
    a=train_box_cascade(manifest,loc,spec,run)
    assert a["state"]=="TRAINED_NOT_HELD_OUT_QUALIFIED"
    cache=json.loads((run/"fine-cache/manifest.json").read_text())
    assert {v["split"] for v in cache["cases"].values()}=={"train","validation"}
    assert train_box_cascade(manifest,loc,spec,run,reuse=True)==a
    for p,q in missing:q.rename(p)
    r=evaluate_box_cascade(manifest,run)
    assert r["case_count"]==2 and all("metrics" in x for x in r["cases"])
    assert evaluate_box_cascade(manifest,run,verify_only=True)==r
    file=run/"fine-cache/Case_0/label.npy"
    with file.open("ab") as f:f.write(b"tampered")
    with pytest.raises(ValueError,match="cache byte"):
        evaluate_box_cascade(manifest,run,verify_only=True)
