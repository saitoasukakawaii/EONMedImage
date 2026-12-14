import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import verify_ring_root_receipt as gate


A = dict(source_outer_sha256=gate.OUTER, source_generation_sha256=gate.GEN,
         start_s=gate.H, duration_s=gate.H)
P0 = np.array([.1,.2,.3])
P1 = np.array([.11,.21,.31])


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value)+"\n", encoding="utf-8")


def manifest(root, **meta):
    files = gate.inventory(root)
    files.pop("manifest.json", None)
    write(root/"manifest.json", {**meta, "files": files})
    return gate.digest(root/"manifest.json")


def records(p, root=None, rejected=False):
    out = {}
    for i,(d,ix) in enumerate(gate.PORTS.items()):
        q = [1e-8, -1e-8] if root is None else [[1e-8, -1e-8],[-1e-8,1e-8],[-1e-8,1e-8]][i]
        state = "NATIVE_TRIAL_REJECTED" if rejected and d == "3D" else "ACCEPTED"
        r = dict(**A, domain=d, held_pressure_pa=p[ix].tolist(), time_level="finite_window_mean",
                 flow_orientation="inward_positive", state=state, evidence_sha256=str(i)*64)
        if state == "ACCEPTED":
            r.update(mean_inward_flow_m3_s=q, comparison_budget_m3_s=[1e-15]*2)
        if root is not None:
            sub = root/d
            native = dict(start_s=gate.H, duration_s=gate.H, end_s=2*gate.H,
                          state=state, pressure_pa=p[ix].tolist(), source_unchanged=True)
            if d == "0D":
                native["native_inward_m3"] = (np.array(q)*gate.H).tolist()
            elif d == "1D":
                native["native_ports"] = [dict(node=j+1,outward_m3=-x*gate.H) for j,x in enumerate(q)]
            else:
                native["arm"] = "candidate"
                if state == "ACCEPTED":
                    native["ports"] = [dict(tag=j+1,outward_flow_m3_s=-x) for j,x in enumerate(q)]
            write(sub/"trial"/("trials.jsonl" if d == "3D" else "receipt.json"),native)
            if state == "ACCEPTED":
                write(sub/"independent-audit.json", {k:r[k] for k in ("mean_inward_flow_m3_s","comparison_budget_m3_s")})
            r["evidence_sha256"] = manifest(sub,domain=d)
        out[d] = r
    if root is not None:
        write(root/"records.json",out)
    return out


def fixture(tmp):
    a, r = tmp/"assembly", tmp/"root"
    base = records(P0)
    write(a/"report.json", dict(schema=gate.ASSEMBLY,version=1,source_unchanged=True,
          native_runs_performed=0,assembly={**A,"held_pressure_pa":P0.tolist()},baseline=base))
    ash = manifest(a,schema=gate.ASSEMBLY,version=1)
    cand = records(P1,r/"candidate-0001")
    root = gate.evaluate(cand,P1)
    write(r/"report.json",dict(**A,schema=gate.ROOT,version=1,source_unchanged=True,
          method="screened-modified-newton", radius_pa=.25, assembly_manifest_sha256=ash,
          native_checkpoint_committed=False,native_coupled_restart_qualified=False,instantaneous_jacobian_qualified=False,
          held_pressure_pa=P0.tolist(),native_candidate_evaluations=1,state="CLOSED",candidate_pressure_pa=P1.tolist(),
          candidate_evidence=root["evidence"],history=[dict(iteration=0,alpha=0.,**gate.evaluate(base,P0)),
          dict(iteration=1,alpha=1.,**root)]))
    return a,r,ash,manifest(r,schema=gate.ROOT,version=1)


def test_new_root_receipt(tmp_path):
    out = gate.review(*fixture(tmp_path))
    assert out["receipt_closure_confirmed"] is True
    assert out["native_runs_performed"] == 0
    assert out["raw_state_reconstruction_performed"] is False
    assert out["native_restart_qualified"] is False


@pytest.mark.parametrize("field,value",[("candidate_evidence",{}),("state","NO_ACCEPTABLE_NATIVE_STEP"),
    ("native_candidate_evaluations",0),("native_checkpoint_committed",True),("candidate_pressure_pa",[1,2,3])])
def test_false_acceptance(tmp_path,field,value):
    a,r,ash,_ = fixture(tmp_path)
    x=gate.read(r/"report.json");x[field]=value;write(r/"report.json",x)
    with pytest.raises(ValueError):
        gate.review(a,r,ash,manifest(r,schema=gate.ROOT,version=1))


def test_manifest_tamper(tmp_path):
    a,r,ash,rsh=fixture(tmp_path)
    with (r/"candidate-0001/0D/trial/receipt.json").open("a") as f:f.write(" ")
    with pytest.raises(ValueError,match="inventory"):
        gate.review(a,r,ash,rsh)


def test_raw_flux_tamper_even_with_rehashed_manifest(tmp_path):
    p=tmp_path/"cand";r=records(P1,p);sub=p/"1D"
    x=gate.read(sub/"trial/receipt.json");x["native_ports"][0]["outward_m3"]*= -1
    write(sub/"trial/receipt.json",x);r["1D"]["evidence_sha256"]=manifest(sub,domain="1D")
    with pytest.raises(ValueError,match="raw native flux"):
        gate.evaluate(r,P1,p)


def test_negative_trial_has_no_candidate_flux(tmp_path):
    p=tmp_path/"negative";r=records(P1,p,rejected=True)
    out=gate.evaluate(r,P1,p)
    assert out["rejected_domains"]==["3D"] and "residual_m3_s" not in out
    r["3D"]["mean_inward_flow_m3_s"]=[0,0]
    with pytest.raises(ValueError,match="leaked"):
        gate.evaluate(r,P1,p)
