"""Manufactured pair alignment, support, native geometry and review gates."""
import copy
import json

import numpy as np
import pytest

from eonmedimage.core.image import ImageVolume,Spatial
from eonmedimage.io.volume import write_volume
from eonmedimage.vascular.paths import VesselPath
from eonmedimage.remodeling import compare_phases,measure_spec

IDS={"true_lumen":1,"false_lumen":2}
SECTION={"half_width_mm":8.,"sample_step_mm":1.,"station_step_mm":1.}


def phantom(*,rotated=False,change=True):
    shape=(21,21,15)
    x=np.zeros(shape,np.uint64)
    x[6:9,9:12,1:14]=1
    x[12:15,9:12,1:14]=2
    y=x.copy()
    if change:
        y[6:9,9:12,1:14]=0
        y[7:8,9:12,1:14]=1
    fs=Spatial([10.,20.,30.],[1.,1.,2.],np.diag([-1.,1.,1.]))
    q=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]]) if rotated else np.eye(3)
    t=np.array([3.,-4.,5.])
    ms=Spatial(q@fs.origin+t,fs.spacing,q@fs.direction)
    a=np.eye(4); a[:3,:3]=q; a[:3,3]=t
    def pairs(indices,prefix):
        return [{"id":prefix+str(i),"fixed_lps_mm":fs.world(p).tolist(),
                 "moving_lps_mm":ms.world(p).tolist()} for i,p in enumerate(indices)]
    fit=pairs([[1,1,1],[18,1,2],[3,18,3],[4,5,10]],"fit")
    val=pairs([[2,2,2],[17,3,4],[5,17,5],[6,6,11]],"val")
    cfg={"mode":"landmarks","fit_landmarks":fit,"validation_landmarks":val,
         "max_validation_error_mm":.01,"min_common_support_fraction":.99,"reviewed":True}
    images=(ImageVolume(x.astype(float),fs),ImageVolume(y.astype(float),ms),
            ImageVolume(x,fs,"label"),ImageVolume(y,ms,"label"))
    path=VesselPath(fs.world([[10,10,3],[10,10,10]]))
    return images,path,cfg,a


def run(images,path,cfg,**kwargs):
    return compare_phases(*images,path=path,registration=cfg,
                          **{"label_ids":IDS,"section":SECTION,**kwargs})


@pytest.mark.parametrize("rotated",[False,True])
def test_landmark_alignment_and_native_area_change(rotated):
    images,path,cfg,a=phantom(rotated=rotated)
    p=run(images,path,cfg)
    assert p["registration"]["status"]=="RESEARCH_GATES_PASSED"
    np.testing.assert_allclose(p["registration"]["fixed_to_moving_lps"],a,atol=1e-10)
    np.testing.assert_allclose(np.asarray(p["registration"]["moving_to_fixed_lps"])@a,np.eye(4),atol=1e-10)
    assert p["registration"]["validation_landmarks"]["max_mm"]<1e-10
    assert p["common_support"]["fixed_to_moving"]["common_support_fraction"]==1
    assert p["common_support"]["moving_to_fixed"]["common_support_fraction"]==1
    assert p["common_support"]["fixed_to_moving"]["labels"]["true_lumen"]["dice_on_common_support"]==.5
    m=p["remodeling"]
    assert len(m["stations"])==15
    for row in m["stations"]:
        tl=row["targets"]["true_lumen"]
        fl=row["targets"]["false_lumen"]
        assert tl["fixed_area_mm2"]==9 and tl["moving_area_mm2"]==3
        assert tl["area_change_mm2"]=={"delta":-6.,"relative_change_fraction":-2/3}
        assert fl["area_change_mm2"]=={"delta":0.,"relative_change_fraction":0.}
    assert m["paired_section_summary"]["true_lumen"]["paired_covered_arc_fraction"]==1
    assert m["native_label_volumes"]["true_lumen"]["fixed"]["observed_volume_mm3"]==pytest.approx(234.,rel=1e-12)
    assert m["native_label_volumes"]["true_lumen"]["moving"]["observed_volume_mm3"]==pytest.approx(78.,rel=1e-12)
    native=run(images,path,supplied(cfg,a))["remodeling"]["native_label_volumes"]
    assert m["native_label_volumes"]==native
    assert not p["clinical_validation"]


def supplied(cfg,a):
    cfg=copy.deepcopy(cfg)
    cfg.pop("fit_landmarks")
    cfg.update(mode="supplied_rigid",fixed_to_moving_lps=a.tolist())
    return cfg


def test_held_out_error_blocks_morphometry():
    images,path,cfg,a=phantom()
    cfg["validation_landmarks"][0]["moving_lps_mm"][0]+=.5
    p=run(images,path,cfg)
    assert p["registration"]["status"]=="REJECTED"
    assert "validation_landmark_error" in p["registration"]["rejection_reasons"]
    assert p["remodeling"] is None


def test_asymmetric_support_gate_and_exact_integer_labels():
    images,path,cfg,a=phantom()
    big=2**63+7
    images=list(images)
    for i in (2,3):
        v=images[i]; data=v.data.copy(); data[data==1]=big
        images[i]=v.with_data(data)
    # Move the sampling domain by two fixed voxel widths; held-out pairs
    # reflect that translation, so only the common-support gate fails.
    a[:3,3]+=np.array([2.,0.,0.])
    cfg=supplied(cfg,a)
    for row in cfg["validation_landmarks"]:
        row["moving_lps_mm"][0]+=2.
    p=run(images,path,cfg,label_ids={"true_lumen":big,"false_lumen":2})
    assert p["registration"]["validation_landmarks"]["max_mm"]<1e-10
    assert p["registration"]["status"]=="REJECTED"
    assert p["registration"]["rejection_reasons"]==["insufficient_common_support"]
    assert p["common_support"]["fixed_to_moving"]["common_support_fraction"]==pytest.approx(19/21)
    assert p["label_ids"]["true_lumen"]==str(big) and p["remodeling"] is None


@pytest.mark.parametrize("kind",["reflection","scale","shear","overlap_id","overlap_point","collinear","unreviewed"])
def test_invalid_registration(kind):
    images,path,cfg,a=phantom()
    if kind in ("reflection","scale","shear"):
        if kind=="reflection": a[0,0]=-1
        if kind=="scale": a[0,0]=2
        if kind=="shear": a[0,1]=.1
        cfg=supplied(cfg,a)
    elif kind=="overlap_id":
        cfg["validation_landmarks"][0]["id"]=cfg["fit_landmarks"][0]["id"]
    elif kind=="overlap_point":
        cfg["validation_landmarks"][0]["fixed_lps_mm"]=cfg["fit_landmarks"][0]["fixed_lps_mm"]
    elif kind=="collinear":
        cfg["fit_landmarks"]=cfg["fit_landmarks"][:3]
        sp=images[0].spatial
        for i,row in enumerate(cfg["fit_landmarks"]):
            row["fixed_lps_mm"]=sp.world([i+1,1,1]).tolist()
    else:
        cfg["reviewed"]=False
    with pytest.raises(ValueError): run(images,path,cfg)


def test_invalid_section_is_not_a_change_and_native_truncation():
    images,path,cfg,a=phantom()
    images=list(images)
    v=images[3]; d=v.data.copy()
    d[:,:,6][d[:,:,6]==1]=0
    d[7,9:12,0]=1
    images[3]=v.with_data(d)
    p=run(images,path,supplied(cfg,a))
    m=p["remodeling"]
    tl=m["native_label_volumes"]["true_lumen"]
    assert tl["status"]=="native_label_touches_image_boundary" and tl["change_mm3"] is None
    row=m["stations"][6]["targets"]["true_lumen"]
    assert row["moving_status"]=="target_not_sampled" and row["area_change_mm2"] is None
    assert m["paired_section_summary"]["true_lumen"]["paired_covered_arc_fraction"]<1


def test_intensity_backend_fixed_to_moving_contract(monkeypatch):
    images,path,cfg,a=phantom(rotated=True,change=False)
    cfg=copy.deepcopy(cfg); cfg.pop("fit_landmarks")
    cfg.update(mode="intensity_rigid",iterations=10)
    class Transform:
        def TransformPoint(self,p):
            return tuple(a[:3,:3]@p+a[:3,3])
    def register(f,m,*,mode,iterations):
        assert f is images[0] and m is images[1] and mode=="rigid" and iterations==10
        return f,Transform(),{"metric":0.,"mode":"rigid"}
    monkeypatch.setattr("eonmedimage.registration.register",register)
    p=run(images,path,cfg)
    assert p["registration"]["status"]=="RESEARCH_GATES_PASSED"
    assert p["registration"]["optimizer"]["mode"]=="rigid"
    np.testing.assert_allclose(p["registration"]["fixed_to_moving_lps"],a)


def test_cli_workbench_and_rejected_report(tmp_path):
    from eonmedimage.cli import main
    from eonmedimage.workbench import command
    images,path,cfg,a=phantom()
    files=["fixed_image","moving_image","fixed_labels","moving_labels"]
    body={k:k+".npz" for k in files}
    for k,v in zip(files,images):
        write_volume(v,tmp_path/body[k])
    (tmp_path/"paths.json").write_text(json.dumps({"coordinate_system":"LPS","units":"mm",
                         "paths":[{"points":path.points.tolist()}]}),encoding="utf-8")
    body.update(coordinate_system="LPS",units="mm",reviewed=True,label_ids=IDS,
                paths="paths.json",path_index=0,section=SECTION,registration=cfg)
    spec=tmp_path/"spec.json"; out=tmp_path/"report.json"
    spec.write_text(json.dumps(body),encoding="utf-8")
    args=command("Paired-phase CTA remodeling",[str(spec),str(out)])
    assert args[1:4]==["-m","eonmedimage","phase-remodeling"]
    assert main(args[3:])==0
    assert json.loads(out.read_text(encoding="utf-8"))["remodeling"] is not None
    before=out.read_bytes()
    assert main(args[3:])==2 and out.read_bytes()==before
    cfg["validation_landmarks"][0]["moving_lps_mm"][0]+=.5
    spec.write_text(json.dumps(body),encoding="utf-8")
    denied=tmp_path/"rejected.json"
    assert main(["phase-remodeling",str(spec),str(denied)])==2
    assert json.loads(denied.read_text(encoding="utf-8"))["remodeling"] is None


def test_label_specific_support_withholds_native_volume_change():
    images,path,cfg,a=phantom()
    images=list(images)
    # A reviewed optional label near the fixed grid edge is wholly
    # interior natively, but outside the other phase's mapped support.
    for i in (2,3):
        v=images[i]; d=v.data.copy(); d[1,5:7,5:7]=3
        images[i]=v.with_data(d)
    a[:3,3]+=np.array([2.,0.,0.])
    cfg=supplied(cfg,a)
    cfg["min_common_support_fraction"]=.85
    for row in cfg["validation_landmarks"]:
        row["moving_lps_mm"][0]+=2.
    p=run(images,path,cfg,label_ids={**IDS,"thrombus":3})
    assert p["registration"]["status"]=="RESEARCH_GATES_PASSED"
    assert p["common_support"]["fixed_to_moving"]["labels"]["thrombus"]["source_label_support_fraction"]==0
    m=p["remodeling"]["native_label_volumes"]["thrombus"]
    assert m["status"]=="native_label_not_fully_in_common_support"
    assert m["change_mm3"] is None


def test_empty_true_lumen_not_interpreted_as_occlusion():
    images,path,cfg,a=phantom()
    images=list(images)
    v=images[3]; d=v.data.copy(); d[d==1]=0
    images[3]=v.with_data(d)
    with pytest.raises(ValueError,match="nonempty true lumen"):
        run(images,path,cfg)
