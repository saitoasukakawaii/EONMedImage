"""Physical longitudinal stations, gap handling and reviewed references."""
import json
import numpy as np
import pytest

from eonmedimage.core.image import ImageVolume,Spatial
from eonmedimage.io.volume import write_volume
from eonmedimage.vascular.paths import VesselPath
from eonmedimage.vascular.longitudinal_profile import longitudinal_profile,measure_spec


def phantom(*,gap=False,missing=False,direction=None):
    shape=(25,25,15)
    a=np.zeros(shape,bool); b=a.copy(); flap=a.copy()
    a[8:11,11:14,:]=True; b[14:17,11:14,:]=True
    a[8:11,11:14,5:8]=False
    a[9:10,11:14,5:8]=True
    if gap:
        flap[4,12,6]=True
    if missing:
        a[:,:,6]=False
    sp=Spatial([10,20,30],[1.,1.,1.],np.eye(3) if direction is None else direction)
    masks={k:ImageVolume(x,sp,"mask") for k,x in
           (("true_lumen",a),("false_lumen",b),("flap",flap))}
    path=VesselPath(sp.world([[12,12,1],[12,12,11]]))
    return masks,path


def ref(start=0,end=2,threshold=.5):
    return {"true_lumen":{"start_mm":start,"end_mm":end,
                         "threshold_fraction":threshold,"reviewed":True}}


def run(masks,path,**kwargs):
    return longitudinal_profile(masks,path,**{"half_width_mm":8.,
                                "sample_step_mm":1.,"station_step_mm":1.,**kwargs})


@pytest.mark.parametrize("direction",[np.eye(3),np.diag([-1.,1.,1.]),
    np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])])
def test_analytic_narrowing_and_physical_orientation(direction):
    masks,path=phantom(direction=direction)
    p=run(masks,path,references=ref())
    assert p["total_arc_length_mm"]==10
    assert p["actual_max_station_spacing_mm"]==1
    assert [x["source_vertex_index"] for x in p["stations"]]==[0]+[-1]*9+[1]
    tl=p["summaries"]["true_lumen"]
    fl=p["summaries"]["false_lumen"]
    assert tl["reference"]["reference_area_mm2"]==9
    assert tl["arc_weighted_mean_area_mm2"]==pytest.approx(7.2)
    assert tl["sampled_minimum"]=={"station_index":4,"arc_length_mm":4.,"area_mm2":3.}
    assert tl["covered_arc_fraction"]==1 and fl["arc_weighted_mean_area_mm2"]==9
    assert fl["reference"] is None and fl["area_reduction_candidates"] is None
    a=tl["area_reduction_candidates"]
    assert len(a)==1 and not a[0]["length_censored"]
    assert a[0]["start_mm"]==pytest.approx(3.75)
    assert a[0]["end_mm"]==pytest.approx(6.25)
    assert a[0]["observed_length_mm"]==pytest.approx(2.5)
    assert a[0]["peak_reduction_fraction"]==pytest.approx(2/3)
    assert p["stations"][4]["longitudinal"]["true_lumen"]["equivalent_diameter_reduction_fraction"]==pytest.approx(1-np.sqrt(1/3))
    assert not p["clinical_validation"]


@pytest.mark.parametrize("missing",[False,True])
def test_invalid_or_missing_station_splits_candidates(missing):
    p=run(*phantom(gap=not missing,missing=missing),references=ref())
    tl=p["summaries"]["true_lumen"]
    s=p["stations"][5]["longitudinal"]["true_lumen"]
    assert s["status"]==("target_not_sampled" if missing else "roi_edge_contact")
    assert s["area_mm2"] is None and s["area_reduction_fraction"] is None
    assert tl["covered_arc_length_mm"]==8 and tl["covered_arc_fraction"]==.8
    a,b=tl["area_reduction_candidates"]
    assert a["end_mm"]==4 and b["start_mm"]==6
    assert a["end_boundary"]==b["start_boundary"]=="invalid_gap"
    assert a["length_censored"] and b["length_censored"]
    assert p["summaries"]["false_lumen"]["covered_arc_length_mm"]==(10 if missing else 8)


def test_reference_may_not_bridge_gap_or_use_missing_target():
    for kwargs in ({"gap":True},{"missing":True}):
        with pytest.raises(ValueError,match="reference interval"):
            run(*phantom(**kwargs),references=ref(3.5,6.5))


def test_nonuniform_subdivision_retains_original_vertex():
    masks,path=phantom()
    original=VesselPath([path.points[0],path.points[0]+[0,0,2.5],path.points[-1]])
    p=run(masks,original,station_step_mm=2.)
    assert [x["arc_length_mm"] for x in p["stations"]]==[0,1.25,2.5,4.375,6.25,8.125,10]
    assert [x["source_vertex_index"] for x in p["stations"]]==[0,-1,1,-1,-1,-1,2]
    assert p["actual_max_station_spacing_mm"]<=2
    assert p["summaries"]["true_lumen"]["reference"] is None


def test_reference_weighted_on_fractional_bounds():
    # Areas 9 at s=3, 3 at s=4 and 3 at s=5; half-interval interpolation.
    p=run(*phantom(),references=ref(3.5,4.5))
    assert p["summaries"]["true_lumen"]["reference"]["reference_area_mm2"]==pytest.approx(3.75)


def test_multicomponent_target_excluded_and_empty_coverage():
    masks,path=phantom()
    tl=masks["true_lumen"]
    a=tl.data.copy()
    a[6,12,:]=True
    masks["true_lumen"]=tl.with_data(a)
    p=run(masks,path)
    t=p["summaries"]["true_lumen"]
    assert t["eligible_stations"]==0 and t["covered_arc_length_mm"]==0
    assert t["arc_weighted_mean_area_mm2"] is None and t["sampled_minimum"] is None
    assert p["stations"][0]["longitudinal"]["true_lumen"]["status"]=="multiple_target_components"
    assert p["summaries"]["false_lumen"]["covered_arc_fraction"]==1


@pytest.mark.parametrize("config",[ref(-1,2),ref(0,20),ref(2,2),ref(0,1,0),
    ref(0,1,1),{"true_lumen":{"start_mm":0,"end_mm":2,"threshold_fraction":.5,"reviewed":False}},
    {"bad":{"start_mm":0}}])
def test_reject_bad_reference(config):
    with pytest.raises(ValueError):
        run(*phantom(),references=config)


@pytest.mark.parametrize("step",[0,True,1e-10,float("nan")])
def test_station_budget(step):
    with pytest.raises(ValueError):
        run(*phantom(),station_step_mm=step)


def test_cli_workbench_and_no_overwrite(tmp_path):
    from eonmedimage.cli import main
    from eonmedimage.workbench import command
    masks,path=phantom()
    for name,v in masks.items():
        write_volume(v,tmp_path/(name+".npz"))
    (tmp_path/"paths.json").write_text(json.dumps({"coordinate_system":"LPS","units":"mm",
                              "paths":[{"points":path.points.tolist()}]}),encoding="utf-8")
    spec=tmp_path/"spec.json"; out=tmp_path/"report.json"
    cfg={"masks":{k:k+".npz" for k in masks},"paths":"paths.json","path_index":0,
         "half_width_mm":8.,"sample_step_mm":1.,"station_step_mm":1.,
         "references":ref(),"reviewed":True}
    spec.write_text(json.dumps(cfg),encoding="utf-8")
    args=command("Longitudinal dissection profile",[str(spec),str(out)])
    assert args[1:4]==["-m","eonmedimage","longitudinal-profile"]
    assert main(args[3:])==0
    p=json.loads(out.read_text(encoding="utf-8"))
    assert p["summaries"]["true_lumen"]["reference"]["reference_area_mm2"]==9
    before=out.read_bytes()
    assert main(args[3:])==2 and out.read_bytes()==before
    cfg["reviewed"]=False; spec.write_text(json.dumps(cfg),encoding="utf-8")
    with pytest.raises(ValueError):
        measure_spec(spec,tmp_path/"denied.json")
    assert not (tmp_path/"denied.json").exists()
