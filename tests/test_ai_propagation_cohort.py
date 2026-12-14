import numpy as np
import pytest

from eonmedimage.ai_pipeline import propagation_cohort as pc
from eonmedimage.exchange.bundle import digest,dump_json
from eonmedimage.ai_pipeline.native_pair import archive_pair


def test_group_weighted_complete_statistics_and_missing():
    x="segmentation.1.dice_delta"; y="fsi.outlet_waveform_rmse_m3_s"
    rows=[{"case":"A1","group":"A","metrics":{x:.1,y:1.}},
          {"case":"A2","group":"A","metrics":{x:.3,y:3.}},
          {"case":"B1","group":"B","metrics":{x:.4,y:4.}},
          {"case":"C1","group":"C","metrics":{x:.6,y:6.}}]
    kw=dict(min_groups=2,bootstrap_samples=200,seed=4,association_label=1)
    r=pc.summarize(rows,**kw)
    assert r["metrics"][x]["mean"]==pytest.approx(.4)
    assert r["metrics"][x]["expected_groups"]==3
    assert r["association"]["spearman_rho"]==pytest.approx(1.)
    assert pc.summarize(rows,**kw)==r
    rows.append({"case":"D1","group":"D","state":"MISSING"})
    r=pc.summarize(rows,**kw)
    assert r["metrics"][x]["mean"] is None and r["metrics"][x]["ci95"] is None
    assert r["metrics"][x]["missing_or_undefined_cases"]==["D1"]
    assert r["association"]["spearman_rho"] is None


def test_ordered_linkage_and_existing_native_delta(tmp_path,monkeypatch):
    a,b=(tmp_path/k for k in ("a","b"))
    for i,p in enumerate((a,b)):
        p.mkdir(); dump_json(p/"manifest.json",{"fixture":i})
    spec=tmp_path/"pair.json"
    dump_json(spec,{"baseline":{"original":str(a)},"variant":{"original":str(b)},"gates":{}})
    result={"state":"PAIRED_NUMERICAL_HISTORY_CHECKED",
            "baseline":{"original_gate_passed":True,"ground_truth_sha256":"a"*64,"review_edits":{"changed_voxels":1}},
            "variant":{"original_gate_passed":True,"ground_truth_sha256":"a"*64,"review_edits":{"changed_voxels":3}},
            "changes":{"native_mesh_delta":{"fluid":{"tetrahedra":3}}},
            "numerical_sensitivity":{"variants":{"variant":{"delta":{"outlet_integral_over_recorded_interval_m3":1e-9},
                    "outlet_waveform_rmse_m3_s":2e-8}}}}
    archive=tmp_path/"archive.json"; sha=archive_pair(archive,result)
    from eonmedimage.ai_pipeline import downstream_audit
    monkeypatch.setattr(downstream_audit,"audit_downstream",lambda **kwargs:result)
    e={"spec":str(spec),"archive":str(archive),"archive_sha256":sha}
    ma={"evidence_sha256":digest(a/"manifest.json"),"passed":True,"metrics":{"1":{"dice":.8,"hd95_mm":2.}}}
    mb={"evidence_sha256":digest(b/"manifest.json"),"passed":True,"metrics":{"1":{"dice":.9,"hd95_mm":1.}}}
    row=pc._pair(e,ma,mb)
    assert row["gates_met"] and row["metrics"]["segmentation.1.dice_delta"]==pytest.approx(.1)
    assert row["metrics"]["review.changed_voxels_delta"]==2.
    assert row["metrics"]["fsi.outlet_waveform_rmse_m3_s"]==2e-8
    with pytest.raises(ValueError,match="arm order"):
        pc._pair(e,mb,ma)


def test_hpc_final_export_enters_existing_ensemble(tmp_path):
    torch=pytest.importorskip("torch")
    torch.set_num_threads(1)
    from eonmedimage.ai_pipeline import partial_hpc as hpc,dissection_ensemble as ensemble
    from test_ai_partial_hpc import fixture
    ds,dec,policy=fixture(tmp_path,1)
    root=tmp_path/"run"; sha=hpc.create(ds,dec,policy,root)["contract_sha256"]
    hpc.run(root,sha,max_epochs=2)
    r,model=ensemble._model({"name":"hpc","run":str(root/"final"),
         "receipt_sha256":digest(root/"final/receipt.json"),"development_manifest":str(ds)})
    assert model.revision=="hpc1" and r["best_epoch"] in (1,2)
