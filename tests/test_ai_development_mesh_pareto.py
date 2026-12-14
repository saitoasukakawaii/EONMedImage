import copy
import pytest

from eonmedimage.ai_pipeline import development_mesh_pareto as p


def arm():
    return {"source_sha256":"a","ground_truth_sha256":"b","label_semantics":{"labels":[1,2]},
            "mapping":{"true_lumen":1,"false_lumen":2},"allow_disconnected_false_lumen":False,
            "fixed_preparation":{"physics":{"dt":.01}},"configuration":{"fsi":{"steps":2}},
            "volumes_mm3":{"true_lumen":10.,"false_lumen":5.},"tears":[{"name":"T1"}],
            "original_gate_passed":True,"reviewed_dice":{"1":.92,"2":.9},"edit_voxels":2,
            "native_mesh":{k:{"absolute_volume_m3":1e-8,"minimum_mean_ratio":.3,
                            "negative_orientation_cells":0,"tetrahedra":100} for k in ("fluid","solid")}}


def gates():
    return {"min_dice":.8,"min_mesh_ratio":.1,"max_tetrahedra":1000,"max_edit_voxels":10,
            "max_anatomy_volume_relative_change":.1,"max_mesh_volume_relative_change":.1}


def test_pareto_preserves_tradeoff_and_rejects_dominated():
    a=arm(); b=copy.deepcopy(a); c=copy.deepcopy(a); d=copy.deepcopy(a)
    for v in b["native_mesh"].values():
        v["minimum_mean_ratio"]=.5; v["tetrahedra"]=150
    for v in c["native_mesh"].values(): v["minimum_mean_ratio"]=.2
    d["reviewed_dice"]["2"]=.2
    rows={k:p._score(a,v,gates()) for k,v in {"a":a,"b":b,"c":c,"d":d}.items()}
    assert p.pareto(rows)==["a","b"] and rows["d"]["failures"]==["reviewed_dice"]


def test_physics_orientation_and_zero_baseline_guard():
    a=arm(); b=copy.deepcopy(a)
    b["configuration"]["fsi"]["steps"]=3
    with pytest.raises(ValueError,match="configuration"): p._score(a,b,gates())
    b=copy.deepcopy(a); b["native_mesh"]["fluid"]["negative_orientation_cells"]=1
    assert "negative_orientation" in p._score(a,b,gates())["failures"]
    a["volumes_mm3"]["wall"]=0.; b=copy.deepcopy(a); b["volumes_mm3"]["wall"]=.1
    r=p._score(a,b,gates())
    assert r["anatomy_volume_relative_change"]["wall"] is None
    assert not r["eligible"]
