"""Manufactured tear geometry and review-gated CLI tests."""
import json

import numpy as np
import pytest

from eonmedimage.core.image import ImageVolume, Spatial
from eonmedimage.io.volume import write_volume
from eonmedimage.vascular.paths import VesselPath
from eonmedimage.vascular.tear_morphometry import measure_tears, planar_contour, measure_spec


def phantom(direction=None):
    sp = Spatial([10,20,30],[.5,1.,2.],np.eye(3) if direction is None else direction)
    a = np.zeros((9,10,12),bool)
    b,m = a.copy(),a.copy()
    a[1:4,1:9,1:11] = True
    b[5:8,1:9,1:11] = True
    m[4,3:6,4:8] = True
    return tuple(ImageVolume(v,sp,"mask") for v in (a,b,m))


@pytest.mark.parametrize("direction",[np.eye(3),np.diag([-1.,1.,1.]),
    np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])])
def test_anisotropic_rotated_reflected_exact_faces(direction):
    tl,fl,tear = phantom(direction)
    s = tl.spatial
    path = VesselPath(s.world([[4,4,0],[4,4,11]]))
    result = measure_tears(tl,fl,{"tear":tear},path=path)
    row = result["tears"][0]
    m = row["measurements"]
    assert row["status"]=="ok" and m["volume_mm3"]==pytest.approx(12.)
    assert not result["clinical_validation"] and not result["direct_tl_fl_contact_elsewhere"]
    np.testing.assert_allclose(row["observed_centroid_lps_mm"],s.world([4,4,5.5]))
    np.testing.assert_allclose(m["geometric_tl_to_fl_direction_lps"],direction[:,0],atol=1e-12)
    assert m["contact_centroid_separation_mm"]==pytest.approx(.5)
    for side in ("tl_contact","fl_contact"):
        face = m[side]
        assert face["face_count"]==12
        assert face["area_mm2"]==pytest.approx(24.)
        assert face["signed_projected_area_mm2"]==pytest.approx(24.)
        assert face["absolute_face_projection_sum_mm2"]==pytest.approx(24.)
        assert face["normal_coherence"]==pytest.approx(1.)
        np.testing.assert_allclose(face["mean_normal_lps"],direction[:,0],atol=1e-12)
    assert row["centerline"]["arc_length_mm"]==pytest.approx(11.)
    assert row["centerline"]["direction_angle_to_centerline_deg"]==pytest.approx(90.)


def test_reviewed_contour_and_area_distinct_from_voxel_faces():
    tl,fl,tear = phantom(np.diag([-1.,1.,1.]))
    polygon = tl.spatial.world([[4,3,4],[4,5,4],[4,5,6],[4,3,6]])
    c = {"points_lps_mm":polygon.tolist(),"planarity_tolerance_mm":.01,"reviewed":True}
    row = measure_tears(tl,fl,{"a":tear},contours={"a":c})["tears"][0]
    metrics = row["reviewed_planar_contour"]
    assert metrics["area_mm2"]==pytest.approx(8.)
    assert metrics["projected_perimeter_mm"]==pytest.approx(12.)
    np.testing.assert_allclose(metrics["centroid_lps_mm"],tl.spatial.world([4,4,5]))
    np.testing.assert_allclose(metrics["normal_lps_oriented_tl_to_fl"],[-1,0,0])
    assert row["measurements"]["tl_contact"]["area_mm2"]==24.


@pytest.mark.parametrize("points",[
    [[0,0,0],[1,0,0],[2,0,0]],
    [[0,0,0],[2,2,0],[0,2,0],[2,0,0]],
    [[0,0,0],[2,0,0],[1,0,0],[1,1,0],[0,1,0]],
    [[0,0,0],[2,0,0],[2,2,1],[0,2,0]],
])
def test_bad_contours(points):
    with pytest.raises(ValueError):
        planar_contour(points,.01)


def test_truncated_tear_no_complete_metrics():
    tl,fl,tear = phantom()
    a = tear.data.copy()
    a[4,0:3,4:8] = True
    row = measure_tears(tl,fl,{"a":tear.with_data(a)})["tears"][0]
    assert row["status"]=="truncated_at_image_boundary"
    assert row["measurements"] is None


def test_tied_centerline_station_not_silently_selected():
    tl,fl,tear = phantom()
    center = tl.spatial.world([4,4,5.5])
    path = VesselPath(center + [[-3,-1,0],[3,-1,0],[3,1,0],[-3,1,0]])
    row = measure_tears(tl,fl,{"a":tear},path=path)["tears"][0]["centerline"]
    assert row["arc_length_mm"] is None and "ambiguous_centerline_station" in row["flags"]
    assert row["distance_to_centerline_mm"]==pytest.approx(1.)


@pytest.mark.parametrize("kind",["overlap","disconnected","missing_contact","misaligned","touching"])
def test_invalid_anatomy(kind):
    tl,fl,tear = phantom()
    a = tear.data.copy()
    if kind=="overlap":
        a[3,3,4] = True
    elif kind=="disconnected":
        a[4,8,10] = True
    elif kind=="missing_contact":
        a[:] = False
        a[0,0,0] = True
    if kind=="misaligned":
        tear = ImageVolume(a,Spatial(),"mask")
    else:
        tear = tear.with_data(a)
    masks = {"a":tear}
    if kind=="touching":
        b = np.zeros_like(a); b[4,6,4:8]=True
        masks["b"] = tear.with_data(b)
    with pytest.raises(ValueError):
        measure_tears(tl,fl,masks)


def test_cli_contract_no_overwrite(tmp_path):
    from eonmedimage.cli import main
    from eonmedimage.workbench import command
    tl,fl,tear = phantom()
    for name,v in zip(("tl","fl","tear"),(tl,fl,tear)):
        write_volume(v,tmp_path/(name+".npz"))
    spec = tmp_path/"spec.json"
    out = tmp_path/"new.json"
    body = dict(true_lumen="tl.npz",false_lumen="fl.npz",tears={"a":"tear.npz"},
                coordinate_system="LPS",units="mm",reviewed=True)
    spec.write_text(json.dumps(body),encoding="utf-8")
    args = command("Reviewed tear morphometry",[str(spec),str(out)])
    assert args[1:4]==["-m","eonmedimage","tear-morphometry"]
    assert main(args[3:])==0
    report=json.loads(out.read_text(encoding="utf-8"))
    assert report["tears"][0]["measurements"]["tl_contact"]["area_mm2"]==24.
    before=out.read_bytes()
    assert main(args[3:])==2 and out.read_bytes()==before
    body["reviewed"]=False
    spec.write_text(json.dumps(body),encoding="utf-8")
    with pytest.raises(ValueError):
        measure_spec(spec,tmp_path/"denied.json")
    assert not (tmp_path/"denied.json").exists()
