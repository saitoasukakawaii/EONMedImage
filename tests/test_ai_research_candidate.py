from types import SimpleNamespace
import copy

import pytest

from eonmedimage.ai_pipeline import foundation_compare as fc,research_candidate as rc
from eonmedimage.exchange.bundle import digest,dump_json


def test_matched_physical_clicks_and_group_weighting():
    cases=[SimpleNamespace(id="A",group="G1"),SimpleNamespace(id="B",group="G2")]
    plan={"roi_start_xyz":[0,0,0],"roi_stop_xyz":[5,5,5],
          "positive_lps_mm":[[1.,2.,3.]],"negative_lps_mm":[[0.,0.,0.]]}
    d={"target_reference_id":1,"min_dice":.8,"min_positive_groups":2}
    a=(d,cases,{"A":plan,"B":plan},{"dataset_sha256":"a"*64})
    b=copy.deepcopy(a)
    assert fc._match(a,b)==cases
    b[2]["B"]["positive_lps_mm"]=[[2.,2.,3.]]
    with pytest.raises(ValueError,match="clicks"):
        fc._match(a,b)
    rows=[{"case":"A1","group":"G1","sam":{"dice":.5},"vista":{"dice":.6}},
          {"case":"A2","group":"G1","sam":{"dice":.6},"vista":{"dice":.9}},
          {"case":"B","group":"G2","sam":{"dice":.5},"vista":{"dice":.9}}]
    kw=dict(min_groups=2,bootstrap_samples=100,seed=1)
    r=fc.summarize(rows,**kw)
    assert r["dice"]["vista_minus_sam"]==pytest.approx(.3)
    assert r["hd95_mm"]["vista_minus_sam"] is None
    rows.append({"case":"C","group":"G3","sam":{"dice":.7},"vista":{"dice":None}})
    assert fc.summarize(rows,**kw)["dice"]["vista_minus_sam"] is None


def test_candidate_missing_blocks_and_archive_replay(tmp_path):
    p=tmp_path/"spec.json"
    dump_json(p,{"schema":rc.SCHEMA,"gates":{"min_world_size":2,"min_scaling_efficiency":.5,
              "required_onnx_provider":"tensorrt"},"stages":{k:None for k in rc.STAGES}})
    r=rc.audit(p)
    assert r["blockers"]==list(rc.STAGES) and not r["all_declared_candidate_gates_met"]
    out=tmp_path/"audit.json"
    assert rc.main([str(p),str(out)])==2
    assert rc.main([str(p),str(out),"--verify-sha256",digest(out)])==2


def test_candidate_cannot_attach_unrelated_studies(tmp_path):
    sam={"spec":"sam.json","run":"sam","result_sha256":"a"*64,"source_kind":"public_reference"}
    vista={**sam,"spec":"vista.json","run":"vista","result_sha256":"b"*64}
    ready={"stages":{"sam":sam,"vista":vista,"ensemble":{"spec":"test.json","run":"test","result_sha256":"c"*64}}}
    comp={k:{n:ready["stages"][k][n] for n in ("spec","run","result_sha256")} for k in ("sam","vista")}
    rc._foundation_link(comp,ready)
    comp["vista"]["result_sha256"]="d"*64
    with pytest.raises(ValueError,match="not tied"):
        rc._foundation_link(comp,ready)
    with pytest.raises(ValueError,match="not tied"):
        rc._propagation_link({"ensemble_spec":"other","ensemble_run":"test","ensemble_result_sha256":"c"*64},ready)
