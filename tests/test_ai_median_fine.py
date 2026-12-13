"""Check statistical locator reuse, actual fine training and exact bounded EDT."""
import json
import numpy as np
import pytest
from scipy.ndimage import binary_erosion,distance_transform_edt
from eonmedimage.core.image import ImageVolume,Spatial
from eonmedimage.validation import segmentation_metrics
from eonmedimage.ai_pipeline.median_locator import prepare_median_locator,check_median_locator
from eonmedimage.ai_pipeline.box_cascade import train_box_cascade,evaluate_box_cascade
from eonmedimage.ai_pipeline.dataset import load_manifest
from eonmedimage.exchange.bundle import dump_json
from test_ai_box_cascade import _dataset,_fine

def original_metrics(a,b,spacing):
    ar=a&~binary_erosion(a); br=b&~binary_erosion(b)
    ab=distance_transform_edt(~br,sampling=spacing)[ar]
    ba=distance_transform_edt(~ar,sampling=spacing)[br]
    return {"dice":float(2*(a&b).sum()/(a.sum()+b.sum())),
            "iou":float((a&b).sum()/(a|b).sum()),
            "hd95_mm":float(max(np.percentile(ab,95),np.percentile(ba,95))),
            "assd_mm":float((ab.sum()+ba.sum())/(len(ab)+len(ba))),
            "volume_relative_error":float((int(a.sum())-int(b.sum()))/b.sum())}

@pytest.mark.parametrize("kind",["overlap","edge","disjoint","one-plane","single"])
def test_bounded_edt_exactly_matches_original(kind):
    a=np.zeros((27,31,34),bool); b=np.zeros_like(a)
    if kind=="overlap":
        a[5:12,7:16,9:20]=True; b[7:14,9:18,10:21]=True
    elif kind=="edge":
        a[:5,0:4,:8]=True; b[1:7,:6,3:12]=True
    elif kind=="disjoint":
        a[2:5,4:8,6:10]=True; b[21:25,26:30,30:33]=True
    elif kind=="one-plane":
        a[7,5:12,9:16]=True; b[7,9:16,13:20]=True
    else: a[3,5,7]=True;b[6,9,11]=True
    sp=Spatial([3,4,5],[.7,1.3,2.1],np.diag([-1,1,1]))
    x=ImageVolume(a,sp,"mask"); y=ImageVolume(b,sp,"mask")
    assert segmentation_metrics(x,y)==original_metrics(a,b,sp.spacing)

def test_actual_statistical_locator_fine_no_cnn_or_test_data(tmp_path,monkeypatch):
    pytest.importorskip("torch"); pytest.importorskip("monai")
    import eonmedimage.ai_pipeline.box_cascade as mod
    import eonmedimage.ai_pipeline.global_localizer as gl
    def forbidden(*args,**kwargs):
        raise AssertionError("statistical locator must not run CNN")
    monkeypatch.setattr(gl,"_network",forbidden); monkeypatch.setattr(mod,"predict_localization",forbidden)
    manifest=_dataset(tmp_path)
    hidden=[]
    for c in load_manifest(manifest,verify=False):
        if c.split=="test":
            for p in (c.image,c.reference):
                q=p.with_suffix(".hidden");p.rename(q);hidden.append((p,q))
    locator=tmp_path/"locator"
    policy={"margins_mm":[2.,4.],"min_coverage":.95,"max_roi_fraction":.65}
    receipt=prepare_median_locator(manifest,policy,locator)
    assert receipt["development_selection"]["passed"] and receipt["no_neural_weights"]
    assert not (locator/"model.pt").exists()
    assert prepare_median_locator(manifest,policy,locator,reuse=True)==receipt
    spec=tmp_path/"fine.json"; dump_json(spec,_fine("median"))
    out=tmp_path/"fine"
    train=train_box_cascade(manifest,locator,spec,out)
    assert train["state"]=="TRAINED_NOT_HELD_OUT_QUALIFIED"
    assert not (out/"test").exists()
    for p,q in hidden:q.rename(p)
    result=evaluate_box_cascade(manifest,out)
    assert result["case_count"]==2 and all("metrics" in row for row in result["cases"])
    assert evaluate_box_cascade(manifest,out,verify_only=True)==result
    prior=json.loads((locator/"prior.json").read_text());prior["canonical_lps_box"][0]=0.
    dump_json(locator/"prior.json",prior)
    with pytest.raises(ValueError,match="prior differs"):
        check_median_locator(manifest,locator)

def test_median_coverage_blocks_without_using_test(tmp_path):
    manifest=_dataset(tmp_path)
    locator=tmp_path/"blocked"
    for c in load_manifest(manifest,verify=False):
        if c.split=="test": c.image.unlink();c.reference.unlink()
    receipt=prepare_median_locator(manifest,{"margins_mm":[0.],"min_coverage":.95,"max_roi_fraction":.001},locator)
    assert not receipt["development_selection"]["passed"]
    with pytest.raises(ValueError,match="no development-qualified"):
        check_median_locator(manifest,locator)
