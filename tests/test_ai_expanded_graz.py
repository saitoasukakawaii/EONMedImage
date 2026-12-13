"""Resumable source subset and actual bounded fine optimization tests."""
import importlib.util,json
from pathlib import Path
import numpy as np
import pytest
from eonmedimage.core.image import ImageVolume
from eonmedimage.io.volume import write_volume
from eonmedimage.exchange.bundle import digest,dump_json
from eonmedimage.ai_pipeline.graz import REV
from eonmedimage.ai_pipeline.graz_subset import import_development_subset
from eonmedimage.ai_pipeline.dataset import load_manifest
from eonmedimage.ai_pipeline.median_locator import prepare_median_locator
from eonmedimage.ai_pipeline.box_cascade import train_box_cascade,evaluate_box_cascade
from test_ai_box_cascade import _dataset,_fine

def test_subset_resume_and_source_tamper(tmp_path):
    pytest.importorskip("SimpleITK")
    calls=[]; fail_once={2}
    def fake_import(splits,root,**kw):
        i=next(i for ids in splits.values() for i in ids)
        split=next(k for k,v in splits.items() if v)
        calls.append(i)
        if i in fail_once:
            fail_once.remove(i);raise RuntimeError("simulated interrupted download")
        key=f"Graz_{i:02d}"; folder=root/key;folder.mkdir(parents=True)
        a=np.zeros((8,8,8),np.uint8);a[2:4,2:5,2:6]=1;a[4:6,2:5,2:6]=2
        im=ImageVolume(a.astype(np.int16)*100+i);ref=im.with_data(a,"label")
        image=folder/f"cta{i:02d}s.nrrd";tl=folder/f"truelumen{i:02d}.seg.nrrd";fl=folder/f"falselumen{i:02d}.seg.nrrd";label=folder/"reference.nrrd"
        write_volume(im,image);write_volume(im.with_data(a==1,"mask"),tl);write_volume(im.with_data(a==2,"mask"),fl);write_volume(ref,label)
        dump_json(root/"source.json",{"schema":"eonmedimage.ai.graz.v1","source_revision":REV,"cases":[{"case":key,
            "overlap_policy":kw["overlap_policy"],"source_files":{p.name:digest(p) for p in (image,tl,fl)}}]})
        dump_json(root/"dataset.json",{"schema":"eonmedimage.ai.dataset.v1","cases":[{"id":key,"group":key,"split":split,
            "image":image.relative_to(root).as_posix(),"reference":label.relative_to(root).as_posix(),
            "image_sha256":digest(image),"reference_sha256":digest(label)}]})
        return root
    root=tmp_path/"data";splits={"train":[1],"validation":[2],"test":[3]}
    kw={"overlap_policy":"true_lumen_wins","max_disk_bytes":1000000,"max_image_bytes":100000,"max_mask_bytes":100000,"max_voxels":1000,"_import":fake_import}
    with pytest.raises(RuntimeError,match="interrupted"):import_development_subset(splits,root,**kw)
    assert not (root/"dataset.json").exists() and json.loads((root/"summary.json").read_text())["state"]=="INCOMPLETE"
    path=import_development_subset(splits,root,reuse=True,**kw)
    assert calls==[1,2,2,3] and len(load_manifest(path))==3
    original=digest(path)
    assert import_development_subset(splits,root,reuse=True,**kw)==path
    assert digest(path)==original and calls==[1,2,2,3]
    with pytest.raises(ValueError,match="final cases"):
        import_development_subset({"train":[1],"validation":[2],"test":[33]},tmp_path/"forbidden",**kw)
    with pytest.raises(ValueError,match="changed subset"):
        import_development_subset(splits,root,reuse=True,**{**kw,"max_disk_bytes":2000000})
    (root/"Case_01/Graz_01/truelumen01.seg.nrrd").write_bytes(b"tampered")
    with pytest.raises(ValueError,match="source asset changed"):import_development_subset(splits,root,reuse=True,**kw)
    assert not (root/"dataset.json").exists()
    assert json.loads((root/"summary.json").read_text())["state"]=="INCOMPLETE"

def test_bounded_fine_epochs_and_selection_after_completion(tmp_path):
    pytest.importorskip("torch");pytest.importorskip("monai")
    manifest=_dataset(tmp_path);loc=tmp_path/"loc"
    prepare_median_locator(manifest,{"margins_mm":[2.,4.],"min_coverage":.95,"max_roi_fraction":.65},loc)
    cfg=tmp_path/"fine.json";dump_json(cfg,{**_fine("median"),"cache_max_bytes":1000000,
        "checkpoint_selection":{"candidate_epochs":[1,2],"include_patch_best":True}})
    root=tmp_path/"run"
    partial=train_box_cascade(manifest,loc,cfg,root,max_epochs_this_run=1)
    assert partial["state"]=="CHECKPOINTED" and partial["completed_epochs"]==1
    assert not (root/"fine-selection").exists() and not (root/"fine.pt").exists() and not (root/"training-receipt.json").exists()
    sha=digest(root/"fine-run/epoch-000001/checkpoint.pt")
    full=train_box_cascade(manifest,loc,cfg,root,reuse=True,max_epochs_this_run=1)
    assert full["state"]=="TRAINED_NOT_HELD_OUT_QUALIFIED" and digest(root/"fine-run/epoch-000001/checkpoint.pt")==sha
    assert full["fine_model"]["selected_epoch"] in (1,2)
    r=evaluate_box_cascade(manifest,root)
    assert r["case_count"]==2 and all("metrics" in x for x in r["cases"])
    assert evaluate_box_cascade(manifest,root,verify_only=True)==r

def test_public_expanded_protocol_preserves_final_holdout():
    path=Path(__file__).resolve().parents[1]/"scripts/ai_graz_expanded_fine.py"
    spec=importlib.util.spec_from_file_location("expanded_pilot",path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    assert [len(mod.SPLIT[k]) for k in ("train","validation","test")]==[12,4,2]
    assert not set(sum(mod.SPLIT.values(),[]))&set(range(33,41))
    assert mod.SPLIT["test"]==[13,14]
    assert mod.FINE["fine"]["policy"]["loss"]["topology_weight"]==0.
    assert mod.FINE["fine"]["policy"]["patch_size"]==[32,32,32]
    assert mod.FINE["checkpoint_selection"]["candidate_epochs"]==[5,10,15,20]
    assert mod.FINE["min_test_dice"]==.8 and mod.ROI["min_coverage"]==.95 and mod.ROI["max_roi_fraction"]==.65
