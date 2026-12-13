"""Actual synthetic locator-to-fine training and immutable evaluation checks."""
import json
from pathlib import Path
import numpy as np
import pytest
from eonmedimage.core.image import ImageVolume,Spatial
from eonmedimage.io.volume import write_volume
from eonmedimage.exchange.bundle import digest,dump_json
from eonmedimage.ai_pipeline.global_localizer import train_localizer
from eonmedimage.ai_pipeline.box_cascade import (train_box_cascade,evaluate_box_cascade,compare_box_cascades,
    _check_localizer,_box_receipt,_whole_grid_prediction)
from eonmedimage.ai_pipeline.dataset import load_manifest
from eonmedimage.ai_pipeline.evidence import check_evidence
from eonmedimage.ai_pipeline.contracts import fingerprint

def _dataset(root):
    rows=[]
    for i,split in enumerate(("train","train","validation","test","test")):
        a=np.zeros((16,20,24),np.uint8); a[5:8,7:12,4:20]=1; a[8:10,7:12,4:20]=2
        image=ImageVolume(a.astype(np.float32)*150-100+i,Spatial([3,4,5],[1.,1.,1.],np.diag([-1,1,1])))
        ref=image.with_data(a,"label")
        p=root/f"im{i}.npz"; q=root/f"ref{i}.npz"; write_volume(image,p); write_volume(ref,q)
        rows.append({"id":f"Case_{i}","group":f"Group_{i}","split":split,"image":p.name,"reference":q.name,
             "image_sha256":digest(p),"reference_sha256":digest(q)})
    path=root/"dataset.json"; dump_json(path,{"schema":"eonmedimage.ai.dataset.v1","cases":rows})
    return path

def _locator_policy():
    return {"grid":[8,8,8],"channels":4,"epochs":2,"learning_rate":.001,"seed":17,
          "hu_window":[-200,600],"margins_mm":[2.,4.],"min_coverage":.95,"max_roi_fraction":.65,"undercoverage_weight":4.}

def _fine(strategy):
    return {"strategy":strategy,"fine":{"model":{"kind":"baseline","classes":3,"channels":4},
        "policy":{"patch_size":[4,4,4],"patches_per_case":4,"epochs":2,"learning_rate":.02,"mean":0.,"std":100.,
             "seed":17,"foreground_fraction":.5,"foreground_sampling":"class","loss":{"kind":"ce"},"amp":False}},
        "fine_spacing_mm":None,"min_development_coverage":.95,"min_test_dice":0.,
        "max_roi_voxels":100000,"max_output_voxels":100000,"max_host_bytes":10000000}

def test_actual_box_cascade_and_audit(tmp_path,monkeypatch):
    torch=pytest.importorskip("torch"); pytest.importorskip("monai")
    manifest=_dataset(tmp_path)
    missing=[]
    for c in load_manifest(manifest,verify=False):
        if c.split=="test":
            for p in (c.image,c.reference):
                q=p.with_suffix(".hidden"); p.rename(q); missing.append((p,q))
    locspec=tmp_path/"locator.json"; dump_json(locspec,_locator_policy())
    loc=tmp_path/"locator"; first=train_localizer(manifest,locspec,loc)
    assert first["validation"]["median"]["passed"] and first["validation"]["learned"]["passed"]
    runs={}
    for strategy in ("median","learned"):
        path=tmp_path/f"{strategy}.json"; dump_json(path,_fine(strategy))
        root=tmp_path/strategy
        result=train_box_cascade(manifest,loc,path,root)
        assert result["state"]=="TRAINED_NOT_HELD_OUT_QUALIFIED"
        assert {x.split for x in load_manifest(root/"fine-dev"/"dataset.json")}=={"train","validation"}
        assert not (root/"test").exists()
        assert train_box_cascade(manifest,loc,path,root,reuse=True)==result
        runs[strategy]=root
    for p,q in missing: q.rename(p)
    outputs={}
    for strategy,root in runs.items():
        result=evaluate_box_cascade(manifest,root)
        assert result["case_count"]==2 and all("metrics" in x for x in result["cases"])
        for c in load_manifest(manifest):
            if c.split!="test": continue
            im,ref=c.load(); p=root/"test"/c.id; r=check_evidence(p)
            assert r["input_sha256"]==fingerprint(im) and r["ground_truth_sha256"]==fingerprint(ref)
            aux=json.loads((p/"auxiliary.json").read_text())
            assert aux["localization"]["strategy"]==strategy
            assert aux["geometry"]["roi_start_xyz"]==aux["localization"]["roi_start_xyz"]
        outputs[strategy]=result
    import eonmedimage.ai_pipeline.box_cascade as mod
    def forbidden(*args,**kwargs):
        raise AssertionError("verified evaluation must not run a model again")
    monkeypatch.setattr(mod,"_predictor",forbidden); monkeypatch.setattr(mod,"predict_localization",forbidden)
    for strategy,root in runs.items():
        assert evaluate_box_cascade(manifest,root,verify_only=True)==outputs[strategy]
    paired=compare_box_cascades(manifest,runs["median"],runs["learned"],bootstrap_samples=100)
    assert paired["median"]==outputs["median"] and paired["learned"]==outputs["learned"]
    assert len(paired["paired"]["comparisons"])==2
    path=runs["learned"]/"test/Case_3/auxiliary.json"; path.write_text("{}")
    failed=evaluate_box_cascade(manifest,runs["learned"],verify_only=True)
    assert not failed["passed"] and any(row.get("error_type")=="ValueError" for row in failed["cases"])

def test_crop_geometry_and_coverage_gate(tmp_path):
    pytest.importorskip("torch")
    manifest=_dataset(tmp_path); config=tmp_path/"locator.json"; dump_json(config,_locator_policy())
    loc=tmp_path/"locator"; train_localizer(manifest,config,loc)
    info=_check_localizer(manifest,loc,"median")
    case=load_manifest(manifest)[0]; im,ref=case.load()
    q=_box_receipt(im,info[2]["prior_box"],info[1]["policy"],info[3])
    # A known fine-grid mock validates physical remapping, not AI accuracy.
    def fine(v):
        return v.with_data(np.where(v.data>125,2,np.where(v.data>0,1,0)).astype(np.uint8),"label")
    pred,geometry=_whole_grid_prediction(im,q,fine,info,_fine("median"))
    assert np.array_equal(pred.data,ref.data) and pred.spatial.same(im.spatial)
    assert not geometry["artificial_boundary_touches"]
    with pytest.raises(ValueError,match="geometry"):
        _whole_grid_prediction(im,{**q,"roi_fraction":.01},fine,info,_fine("median"))
    cfg=tmp_path/"bad.json"; dump_json(cfg,{**_fine("median"),"min_development_coverage":.90})
    with pytest.raises(ValueError,match="cannot weaken"):
        train_box_cascade(manifest,loc,cfg,tmp_path/"bad-run")
