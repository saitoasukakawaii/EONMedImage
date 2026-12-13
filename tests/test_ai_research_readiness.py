import copy

import pytest

from eonmedimage.ai_pipeline import research_readiness as rr
from eonmedimage.exchange.bundle import digest,dump_json
from eonmedimage.ai_pipeline.native_pair import archive_pair


def gates():
    return {"foundation_min_dice":.8,"graz_min_dice":.8,"ensemble_min_dice":.8,
            "min_foundation_groups":2,"min_ensemble_groups":2,"min_downstream_groups":2,
            "min_calibration_coverage":.9,"max_calibrated_brier":.2}


def test_missing_stages_fail_closed_without_execution(tmp_path,monkeypatch):
    def forbidden(*args,**kwargs):
        raise AssertionError("missing stage should not invoke a checker")
    monkeypatch.setattr(rr,"_foundation",forbidden)
    monkeypatch.setattr(rr,"_graz",forbidden)
    spec=tmp_path/"spec.json"
    dump_json(spec,{"schema":rr.SCHEMA,"gates":gates(),"stages":{k:None for k in rr.STAGES}})
    result=rr.audit(spec)
    assert result["blockers"]==list(rr.STAGES)
    assert not result["all_declared_research_gates_met"]
    path=tmp_path/"audit.json"
    assert rr.main([str(spec),str(path)])==2
    assert rr.main([str(spec),str(path),"--verify-sha256",digest(path)])==2


def test_graz_only_reuse_flag_normalized():
    a={"variants":{"trainer":{"cases":[{"case":"A","reused":False,"score":.5}]}}}
    b=copy.deepcopy(a)
    b["variants"]["trainer"]["cases"][0]["reused"]=True
    assert rr._normalize_graz(a)==rr._normalize_graz(b)
    b["variants"]["trainer"]["cases"][0]["score"]+=.01
    assert rr._normalize_graz(a)!=rr._normalize_graz(b)


def test_downstream_requires_link_to_two_test_predictions(tmp_path,monkeypatch):
    a,b=(tmp_path/k for k in ("original-a","original-b"))
    for i,root in enumerate((a,b)):
        root.mkdir()
        dump_json(root/"manifest.json",{"fixture":i})
    spec=tmp_path/"downstream.json"
    dump_json(spec,{"baseline":{"original":str(a)},"variant":{"original":str(b)},"gates":{}})
    result={"state":"PAIRED_NUMERICAL_HISTORY_CHECKED",
            "baseline":{"original_gate_passed":True,"ground_truth_sha256":"a"*64},
            "variant":{"original_gate_passed":True,"ground_truth_sha256":"a"*64}}
    archive=tmp_path/"downstream-audit.json"; sha=archive_pair(archive,result)
    entry={"case":"C1","spec":str(spec),"archive":str(archive),"archive_sha256":sha}
    from eonmedimage.ai_pipeline import downstream_audit
    def fake(**kwargs):
        return result
    monkeypatch.setattr(downstream_audit,"audit_downstream",fake)
    evidence={digest(a/"manifest.json"),digest(b/"manifest.json")}
    passed,row=rr._downstream_entry(entry,{"C1":"G1"},{"C1":evidence})
    assert passed and row["group"]=="G1"
    with pytest.raises(ValueError,match="not linked"):
        rr._downstream_entry(entry,{"C1":"G1"},{"C1":{"b"*64,"c"*64}})
    result["variant"]["original_gate_passed"]=False
    with pytest.raises(ValueError,match="archived diagnostics"):
        rr._downstream_entry(entry,{"C1":"G1"},{"C1":evidence})


def test_invalid_pinned_result_never_accepted(tmp_path):
    p=tmp_path/"result.json"; dump_json(p,{"passed":True})
    with pytest.raises(ValueError,match="identity"):
        rr._pinned(p,"0"*64)
