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
P1 = P0 + np.array([-.01, 0., .01])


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
    screened = {d: {**r, "screen": {"screen_passed": True,
                "qualified_mean_flow_jacobian": [[1e-6, 0.], [0., 1e-6]],
                "base_mean_inward_flow_m3_s": r["mean_inward_flow_m3_s"]}} for d,r in base.items()}
    write(a/"report.json", dict(schema=gate.ASSEMBLY,version=1,source_unchanged=True,
          native_runs_performed=0,assembly={**A,"held_pressure_pa":P0.tolist(),
          "mean_flow_jacobian_m3_s_pa": (np.eye(3)*2e-6).tolist(),
          "mean_flow_residual_m3_s": gate.evaluate(base,P0)["residual_m3_s"]},
          baseline=base, records=screened))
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
    assert out["fixed_jacobian_trajectory_confirmed"] is True
    assert out["accepted_iterations"] == 1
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


def replay_fixture():
    j = np.diag([1e-6, 2e-6, 3e-6])
    p = np.array([.1,.2,.3])
    r = np.array([2e-8,-4e-8,6e-8])
    step = np.linalg.solve(j,-r)
    half = p + .5*step
    root = half + np.linalg.solve(j,-r*.5)
    history = [dict(iteration=0,alpha=0.,pressure_pa=p.tolist(),accepted=True,closed=False,residual_m3_s=r.tolist()),
               dict(iteration=1,alpha=1.,pressure_pa=(p+step).tolist(),accepted=False),
               dict(iteration=1,alpha=.5,pressure_pa=half.tolist(),accepted=True,closed=False,residual_m3_s=(r*.5).tolist()),
               dict(iteration=2,alpha=1.,pressure_pa=root.tolist(),accepted=True,closed=True,residual_m3_s=[0.,0.,0.])]
    # The final full step equals the previous rejected command within roundoff
    # or exactly; use a new residual that makes the trial genuinely distinct.
    history[2]["residual_m3_s"] = (r*.4).tolist()
    history[3]["pressure_pa"] = (half + np.linalg.solve(j,-r*.4)).tolist()
    return j,p,history


def test_trajectory_rejection_and_next_iteration():
    j,p,history = replay_fixture()
    out = gate.replay_trajectory(j,p,history)
    assert out["accepted_iterations"] == 2
    assert out["rejected_or_nonimproving_trials"] == 1


@pytest.mark.parametrize("fault", ["direction", "skip", "iteration", "nonimproving", "after_closure", "singular"])
def test_trajectory_rejects_invalid_history(fault):
    j,p,history = replay_fixture()
    if fault == "direction": history[-1]["pressure_pa"][0] += .001
    if fault == "skip": history.pop(1)
    if fault == "iteration": history[-1]["iteration"] = 3
    if fault == "nonimproving": history[2]["residual_m3_s"] = history[0]["residual_m3_s"]
    if fault == "after_closure": history.append(history[-1].copy())
    if fault == "singular": j[2,2] = 0.
    with pytest.raises(ValueError):
        gate.replay_trajectory(j,p,history)


def test_matrix_scatter_tamper(tmp_path):
    a,r,_,rsh = fixture(tmp_path)
    x = gate.read(a/"report.json")
    x["assembly"]["mean_flow_jacobian_m3_s_pa"][0][1] = 1e-7
    write(a/"report.json",x)
    ash = manifest(a,schema=gate.ASSEMBLY,version=1)
    y = gate.read(r/"report.json"); y["assembly_manifest_sha256"] = ash
    write(r/"report.json",y)
    with pytest.raises(ValueError,match="receipt vector"):
        gate.review(a,r,ash,manifest(r,schema=gate.ROOT,version=1))
