"""Prediction-only ROI, validation cache and independent geometry regression."""
import json
from pathlib import Path
import numpy as np
import pytest
from eonmedimage.core.image import ImageVolume,Spatial
from eonmedimage.io.volume import write_volume
from eonmedimage.exchange.bundle import digest,dump_json
from eonmedimage.ai_pipeline.contracts import fingerprint,ModelSpec
from eonmedimage.ai_pipeline.evidence import write_evidence,check_evidence
from eonmedimage.ai_pipeline.localization import select_components,roi_bounds,check_geometry
from eonmedimage.ai_pipeline.roi_calibration import calibrate_roi,reuse_validation_predictor
from eonmedimage.ai_pipeline.cascade import coarse_to_fine

def fixture():
    a=np.zeros((40,40,40),np.float32)
    a[16:22,16:22,12:28]=100
    src=ImageVolume(a,Spatial([20,30,40],[.8,1.,1.5],np.diag([-1,1,1])))
    pred=(a>0).astype(np.uint8); pred[1,1,1]=1; pred[-2,-2,-2]=1
    y=np.zeros(a.shape,np.uint8); y[16:19,16:22,12:28]=1; y[19:22,16:22,12:28]=2
    return src,src.with_data(pred,"label"),src.with_data(y,"label")

def test_component_filter_physical_roi():
    image,pred,ref=fixture()
    args={"roi_labels":[1],"margin_mm":2.,"max_voxels":100000,"max_roi_fraction":.25}
    with pytest.raises(ValueError,match="field-of-view"):
        roi_bounds(image,image,pred,**args)
    cp={"min_volume_mm3":2.,"max_components":1}
    selected,stats=select_components(pred,[1],component_policy=cp)
    assert stats["components"]==3 and stats["retained_components"]==1
    assert stats["retained_voxels"]==6*6*16
    assert stats["retained_volume_mm3"]==pytest.approx(6*6*16*.8*1*1.5)
    lo,hi,r=roi_bounds(image,image,pred,component_policy=cp,**args)
    assert r["roi_fraction"]<.25 and np.count_nonzero(ref.data[tuple(slice(a,b) for a,b in zip(lo,hi))])==np.count_nonzero(ref.data)
    with pytest.raises(ValueError,match="no components"):
        select_components(pred,[1],component_policy={"min_volume_mm3":1e9,"max_components":1})

def dataset(tmp_path):
    rows=[]
    for i,s in enumerate(("train","validation","validation","test")):
        image,_,ref=fixture()
        image=image.with_data(image.data+i)
        p=tmp_path/f"im{i}.npz"; q=tmp_path/f"ref{i}.npz"
        write_volume(image,p); write_volume(ref,q)
        rows.append({"id":f"Case_{i}","group":f"Group_{i}","split":s,"image":p.name,"reference":q.name,
                     "image_sha256":digest(p),"reference_sha256":digest(q)})
        # Calibration must not open train or test files at all.
        if s!="validation": p.unlink(); q.unlink()
    path=tmp_path/"dataset.json"; dump_json(path,{"schema":"eonmedimage.ai.dataset.v1","cases":rows})
    return path

def test_validation_policy_selects_once_and_reuses(tmp_path):
    manifest=dataset(tmp_path)
    base={"coarse_spacing_mm":[.8,1.,1.5],"fine_spacing_mm":None,"margin_mm":2.,
          "max_voxels":100000,"max_roi_fraction":.25}
    options=[{},{"component_policy":{"min_volume_mm3":2.,"max_components":1}},
                {"margin_mm":4.,"component_policy":{"min_volume_mm3":2.,"max_components":1}}]
    calls=[]
    def predictor(v):
        calls.append(1)
        p=(v.data>50).astype(np.uint8); p[1,1,1]=1;p[-2,-2,-2]=1
        return v.with_data(p,"label")
    root=tmp_path/"cal"
    result=calibrate_roi(manifest,root,base,options,predictor,coarse_asset_sha256="a"*64,min_coverage=.99)
    assert result["passed"] and result["selected_index"]==1 and len(calls)==2
    assert not result["candidates"][0]["passed"]
    assert calibrate_roi(manifest,root,base,options,predictor,coarse_asset_sha256="a"*64,min_coverage=.99,reuse=True)==result
    assert len(calls)==2
    from eonmedimage.ai_pipeline.dataset import load_manifest
    from eonmedimage.ai_pipeline.cascade import coarse_image
    case=next(c for c in load_manifest(manifest,verify=False) if c.split=="validation")
    image,_=case.load()
    cached=reuse_validation_predictor(root,"a"*64,predictor)
    cached(coarse_image(image,base["coarse_spacing_mm"],base["max_voxels"]))
    assert len(calls)==2
    with pytest.raises(ValueError,match="contract changed"):
        calibrate_roi(manifest,root,base,options,predictor,coarse_asset_sha256="a"*64,min_coverage=.9,reuse=True)
    failed=calibrate_roi(manifest,tmp_path/"all-fail",base,[{}],predictor,coarse_asset_sha256="a"*64,min_coverage=.99)
    assert not failed["passed"] and failed["selected_policy"] is None
    (root/"Case_1"/"prediction.npz").write_bytes(b"tampered")
    with pytest.raises(ValueError,match="cache changed"):
        calibrate_roi(manifest,root,base,options,predictor,coarse_asset_sha256="a"*64,min_coverage=.99,reuse=True)

def test_crop_flags_recomputed_and_evidence_bound(tmp_path):
    image,pred,ref=fixture()
    # Fine mock deliberately touches the crop boundary; independent audit
    # must not let an edited flag turn this into a qualified prediction.
    def fine(v): return v.with_data(np.ones(v.shape,np.uint8),"label")
    def coarse(v):
        p=(v.data>50).astype(np.uint8); p[1,1,1]=1;p[-2,-2,-2]=1
        return v.with_data(p,"label")
    out,geometry=coarse_to_fine(image,coarse,fine,coarse_spacing_mm=[.8,1.,1.5],
        roi_labels=[1],output_labels=[1,2],margin_mm=2.,max_voxels=100000,max_roi_fraction=.25,
        component_policy={"min_volume_mm3":2.,"max_components":1})
    q=check_geometry(image,out,geometry,max_roi_fraction=.25)
    assert q["artificial_boundary_touches"]
    with pytest.raises(ValueError,match="boundary flags"):
        check_geometry(image,out,{**geometry,"artificial_boundary_touches":[]},max_roi_fraction=.25)
    m=ModelSpec("fixture","crop","1","a"*64,"CT_BODY",(1,2),())
    pack=write_evidence(tmp_path/"pack",image,out,m,ground_truth=ref,auxiliary={"geometry":geometry})
    assert check_evidence(pack)
    doc=json.loads((pack/"auxiliary.json").read_text())
    doc["geometry"]["artificial_boundary_touches"]=[]
    dump_json(pack/"auxiliary.json",doc)
    with pytest.raises(ValueError,match="checksum"):
        check_evidence(pack)
