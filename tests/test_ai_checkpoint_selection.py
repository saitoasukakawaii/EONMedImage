"""Actual checkpoint selection, hidden-test isolation and no-inference replay."""
import json
import numpy as np
import pytest
from eonmedimage.core.image import ImageVolume
from eonmedimage.exchange.bundle import digest,dump_json
from eonmedimage.io.volume import read_volume
from eonmedimage.ai_pipeline.checkpoint_selection import select_checkpoints,_counts,_aggregate
from eonmedimage.ai_pipeline.patch_training import train_patches
from eonmedimage.ai_pipeline.dataset import load_manifest
from eonmedimage.ai_pipeline.median_locator import prepare_median_locator
from eonmedimage.ai_pipeline.box_cascade import train_box_cascade,evaluate_box_cascade
from test_ai_box_cascade import _dataset,_fine

def test_counts_empty_and_group_balancing():
    a=np.array([[[0,1,2,2]]],np.uint8)
    ref=ImageVolume(a,kind="label")
    pred=ref.with_data(np.array([[[2,1,0,0]]],np.uint8),"label")
    c=_counts(pred,ref)
    assert c["1"]["dice"]==1. and c["2"]=={"tp":0,"fp":1,"fn":2,"reference_voxels":2,"predicted_voxels":1,"dice":0.}
    empty=_counts(ref.with_data(np.zeros(a.shape,np.uint8),"label"),ref)
    assert empty["1"]["dice"]==empty["2"]["dice"]==0
    perfect=_counts(ref,ref)
    summary=_aggregate([{"group":"A","counts":perfect},{"group":"A","counts":perfect},{"group":"B","counts":empty}])
    assert summary["groups"]==2 and summary["min_class_mean_dice"]==summary["macro_dice"]==.5

def test_completed_checkpoint_selection_and_verify_only(tmp_path,monkeypatch):
    torch=pytest.importorskip("torch");pytest.importorskip("monai")
    manifest=_dataset(tmp_path); cfg=tmp_path/"train.json"
    dump_json(cfg,_fine("median")["fine"])
    training=tmp_path/"training";train_patches(manifest,cfg,training)
    # Test files are present for original dataset audit, but must not be
    # opened by the selection stage.
    for a in load_manifest(manifest,verify=False):
        if a.split=="test":a.image.unlink();a.reference.unlink()
    out=tmp_path/"selection";policy={"candidate_epochs":[1,2],"include_patch_best":True}
    r=select_checkpoints(manifest,training,out,policy)
    assert r["state"]=="VALIDATION_SELECTED_NOT_HELD_OUT_QUALIFIED"
    assert len(r["candidates"])==2
    expected=max(r["candidates"],key=lambda a:(a["min_class_mean_dice"],a["macro_dice"],-a["epoch"]))
    assert r["selected_epoch"]==expected["epoch"] and digest(out/"model.pt")==r["model_sha256"]
    assert all(len(row["cases"])==1 for row in r["candidates"])
    # Confirm exported weights match actual selected checkpoint inference.
    from eonmedimage.ai_pipeline.streaming import streaming_infer
    case=next(a for a in load_manifest(manifest,verify=False) if a.split=="validation")
    im,ref=case.load();m=torch.jit.load(str(out/"model.pt")).eval()
    p=_fine("median")["fine"]["policy"]
    pred=streaming_infer(im,m,classes=3,roi_size=tuple(p["patch_size"]),mean=p["mean"],std=p["std"])
    expected_mask=read_volume(out/f"epoch-{r['selected_epoch']:06d}"/case.id/"prediction.npz","label")
    np.testing.assert_array_equal(pred.data,expected_mask.data)
    import eonmedimage.ai_pipeline.checkpoint_selection as mod
    def forbidden(*args,**kwargs):raise AssertionError("verification must never infer or build a model")
    monkeypatch.setattr(mod,"streaming_infer",forbidden);monkeypatch.setattr(mod,"_model",forbidden)
    assert select_checkpoints(manifest,training,out,policy,verify_only=True)==r
    with pytest.raises(ValueError,match="contract differs"):
        select_checkpoints(manifest,training,out,{"candidate_epochs":[1],"include_patch_best":False},verify_only=True)
    path=out/"epoch-000001"/case.id/"prediction.npz"
    path.write_bytes(b"tampered")
    with pytest.raises(ValueError,match="cached validation prediction identity"):
        select_checkpoints(manifest,training,out,policy,verify_only=True)

def test_actual_box_cascade_selected_model(tmp_path):
    pytest.importorskip("torch");pytest.importorskip("monai")
    manifest=_dataset(tmp_path);hidden=[]
    for a in load_manifest(manifest,verify=False):
        if a.split=="test":
            for p in (a.image,a.reference):
                q=p.with_suffix(".hidden");p.rename(q);hidden.append((p,q))
    loc=tmp_path/"loc"
    prepare_median_locator(manifest,{"margins_mm":[2.,4.],"min_coverage":.95,"max_roi_fraction":.65},loc)
    spec=tmp_path/"fine.json";dump_json(spec,{**_fine("median"),"cache_max_bytes":1000000,
        "checkpoint_selection":{"candidate_epochs":[1,2],"include_patch_best":True}})
    root=tmp_path/"run"
    r=train_box_cascade(manifest,loc,spec,root)
    assert r["fine_model"]["selected_epoch"] in (1,2)
    assert digest(root/"fine.pt")==digest(root/"fine-selection/model.pt")
    assert train_box_cascade(manifest,loc,spec,root,reuse=True)==r
    for p,q in hidden:q.rename(p)
    result=evaluate_box_cascade(manifest,root)
    assert result["case_count"]==2 and all("metrics" in row for row in result["cases"])
    assert evaluate_box_cascade(manifest,root,verify_only=True)==result
    (root/"fine-selection/selection.json").write_text("{}")
    with pytest.raises(ValueError,match="frozen selection"):
        evaluate_box_cascade(manifest,root,verify_only=True)
