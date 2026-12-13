import json
import numpy as np
import pytest
from eonmedimage.core.image import ImageVolume,Spatial
from eonmedimage.ai_pipeline.error_diagnostics import confusion,attribute_errors,diagnose_cohort
from eonmedimage.ai_pipeline.contracts import ModelSpec,fingerprint
from eonmedimage.ai_pipeline.evidence import write_evidence
from eonmedimage.ai_pipeline.dataset import load_manifest
from test_ai_box_cascade import _dataset

def test_exact_attribution_and_roi_ceiling():
    ref=np.zeros((4,5,6),np.uint8); pred=np.zeros_like(ref)
    ref[1,1,1:4]=1;ref[2,2,1:4]=2
    pred[1,1,1]=1;pred[1,1,2]=2
    pred[2,2,1]=2;pred[2,2,2]=1
    pred[1,2,1]=1;pred[2,1,1]=2
    sp=Spatial([2,3,4],[.5,1,2],np.diag([1,1,-1]))
    im=ImageVolume(ref.astype(float),sp);r=im.with_data(ref,"label");p=im.with_data(pred,"label")
    geo={"source_sha256":fingerprint(im),"prediction_sha256":fingerprint(p),
         "roi_start_xyz":[0,0,0],"roi_stop_xyz":[4,5,3],"roi_fraction":.5,
         "artificial_boundary_touches":[[2,-1]]}
    result=attribute_errors(im,r,p,geometry=geo,slab_mm=4.,block_voxels=3)
    m=np.array(result["confusion"])
    assert m.tolist()==[[112,1,1],[1,1,1],[1,1,1]]
    for k in ("1","2"):
        c=result["classes"][k]
        assert c["dice"]==pytest.approx(1/3)
        assert c["false_positive_background"]==c["false_positive_other_lumen"]==1
        assert c["false_negative_other_lumen"]==c["false_negative_outside_roi"]==1
        assert c["false_negative_background_inside_roi"]==0
        assert c["roi_coverage"]==pytest.approx(2/3)
        assert c["dice_upper_bound_given_roi"]==pytest.approx(.8)
    assert result["union"]["dice"]==pytest.approx(2/3)
    assert result["union"]["within_lumen_class_swaps"]==2
    np.testing.assert_array_equal(np.sum([a["confusion"] for a in result["longitudinal"]["slabs"]],axis=0),m)
    with pytest.raises(ValueError,match="boundary flags"):
        attribute_errors(im,r,p,geometry={**geo,"artificial_boundary_touches":[]})

def test_oblique_abstains_only_profile_and_unknown_label():
    a=np.zeros((3,3,3),np.uint8);a[1,1,1]=1;a[1,1,2]=2
    angle=.2;c,s=np.cos(angle),np.sin(angle)
    im=ImageVolume(a.astype(float),Spatial(direction=[[c,0,s],[0,1,0],[-s,0,c]]))
    r=im.with_data(a,"label")
    assert attribute_errors(im,r,r,slab_mm=2.)["longitudinal"]["state"]=="UNSUPPORTED_OBLIQUE"
    assert attribute_errors(im,r,r)["union"]["dice"]==1.
    b=a.copy();b[0,0,0]=7
    with pytest.raises(ValueError,match="unknown"):confusion(r,im.with_data(b,"label"))

def test_cohort_preserves_failed_and_missing_cases(tmp_path):
    manifest=_dataset(tmp_path);root=tmp_path/"evidence";root.mkdir()
    model=ModelSpec("fixture","diagnostic","1","a"*64,"CT_BODY",(1,2),(1,2))
    test=[c for c in load_manifest(manifest) if c.split=="test"]
    for i,c in enumerate(test):
        im,ref=c.load()
        pred=ref if i==0 else im.with_data(np.zeros(im.shape,np.uint8),"label")
        write_evidence(root/c.id,im,pred,model,ground_truth=ref,min_dice=.8,configuration={})
    result=diagnose_cohort(manifest,root)
    assert result["complete"] and not result["all_segmentation_gates_passed"]
    assert result["summary"]["group_mean_class_dice"]=={"1":.5,"2":.5}
    assert result["summary"]["group_mean_union_dice"]==.5
    (root/test[1].id/"prediction.npz").write_bytes(b"tampered")
    result=diagnose_cohort(manifest,root)
    assert not result["complete"] and result["scored_cases"]==1 and result["summary"] is None


def test_numeric_receipt_exact_counts():
    from eonmedimage.ai_pipeline.error_diagnostics import diagnose_numeric_receipt
    row={"coverage":{"1":.9,"2":1.},"metrics":{
        "1":{"dice":2*30/150,"voxels":50,"volume_relative_error":-.5},
        "2":{"dice":2*5/60,"voxels":10,"volume_relative_error":-.8}}}
    r=diagnose_numeric_receipt({"state":"EXECUTED","cases":[row]})
    a=r["cases"][0]["classes"]["1"]
    assert (a["tp"],a["fp"],a["fn"],a["false_negative_outside_roi"],a["false_negative_inside_roi"])==(30,20,70,10,60)
    assert a["precision"]==.6 and a["recall"]==.3
    row["metrics"]["1"]["dice"]=.401
    with pytest.raises(ValueError,match="consistent voxel counts"):
        diagnose_numeric_receipt({"state":"EXECUTED","cases":[row]})


def test_actual_public_pilot_receipt_reconstruction():
    from pathlib import Path
    from eonmedimage.ai_pipeline.error_diagnostics import diagnose_numeric_receipt
    path=Path(__file__).resolve().parents[1]/"docs/validation/ai_median_fine_pilot_numeric.json"
    r=diagnose_numeric_receipt(json.loads(path.read_text()))
    assert r["complete"] and len(r["cases"])==2
    a,b=[x["classes"] for x in r["cases"]]
    assert a["1"]["recall"]==pytest.approx(.14780365215322389)
    assert b["2"]["recall"]==pytest.approx(.005222139051560918)
    assert a["1"]["dice_upper_bound_given_roi"]==pytest.approx(.91823373280785)
    assert all(v["false_negative_inside_roi"]>v["false_negative_outside_roi"] for row in (a,b) for v in row.values())
