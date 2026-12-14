import copy
import hashlib

import numpy as np
import pytest

from eonmedimage.exchange.finite_window_pressure_jacobian import PORT_MAP
from eonmedimage.exchange.window_ring_newton import evaluate_ring,solve_window,source_key


P=np.array([.22,.11,.05])
ROOT=P+np.array([.01,-.02,.03])
ANCHOR=("a"*64,"b"*64,.00625,.00625)
J={"0D":np.array([[3.,.1],[.15,2.]])*1e-7,
   "1D":np.array([[5.,-2.],[-1.,4.]])*1e-7,
   "3D":np.array([[3.,-1.],[-.8,4.]])*1e-7}
# Equal and opposite flows at every junction when p=ROOT.
Q={"0D":np.array([-2.,1.])*1e-8,"1D":np.array([2.,-3.])*1e-8,
   "3D":np.array([3.,-1.])*1e-8}


def records(p):
    result={}
    for d,ix in PORT_MAP.items():
        i=list(ix);q=Q[d]+J[d]@(p[i]-ROOT[i])
        result[d]={"domain":d,"time_level":"finite_window_mean","flow_orientation":"inward_positive",
                   "source_outer_sha256":ANCHOR[0],"source_generation_sha256":ANCHOR[1],
                   "start_s":ANCHOR[2],"duration_s":ANCHOR[3],"held_pressure_pa":p[i].tolist(),
                   "state":"ACCEPTED","evidence_sha256":hashlib.sha256(d.encode()+p.tobytes()).hexdigest(),
                   "mean_inward_flow_m3_s":q.tolist(),"comparison_budget_m3_s":[1e-15,1e-15]}
    return result


def screens(p):
    return {d:{**r,"screen":{"screen_passed":True,
               "base_mean_inward_flow_m3_s":r["mean_inward_flow_m3_s"],
               "qualified_mean_flow_jacobian":J[d].tolist()}}
            for d,r in records(p).items()}


def test_actual_evaluation_and_cross_terms():
    called=[]
    def evaluate(p):
        called.append(p.copy())
        return records(p)
    result=solve_window(screens(P),records(P),P,evaluate,radius_pa=.1)
    assert result["state"]=="CLOSED"
    np.testing.assert_allclose(result["candidate_pressure_pa"],ROOT,atol=1e-13,rtol=0)
    assert len(called)==1 and not np.array_equal(called[0],P)
    assert not result["native_checkpoint_committed"]
    assert not result["native_coupled_restart_qualified"]


def test_radius_not_enlarged_and_no_partial_candidate():
    result=solve_window(screens(P),records(P),P,records,radius_pa=.005)
    assert result["state"]!="CLOSED"
    assert result["candidate_pressure_pa"] is None
    assert result["candidate_evidence"] is None
    assert all(np.max(abs(np.asarray(x["pressure_pa"])-P))<=.005 for x in result["history"])


def test_rejected_native_candidates_preserved():
    def rejected(p):
        r=records(p)
        x=r["3D"]
        x["state"]="NATIVE_TRIAL_REJECTED"
        del x["mean_inward_flow_m3_s"],x["comparison_budget_m3_s"]
        return r
    result=solve_window(screens(P),records(P),P,rejected,radius_pa=.1,max_backtracks=3)
    assert result["state"]=="NO_ACCEPTABLE_NATIVE_STEP"
    assert result["candidate_pressure_pa"] is None
    assert len(result["history"])==5
    assert all(x["rejected_domains"]==["3D"] for x in result["history"][1:])


def test_singular_matrix_does_not_call_native():
    s=screens(P)
    for r in s.values():r["screen"]["qualified_mean_flow_jacobian"]=[[0.,0.],[0.,0.]]
    def fail(p):raise AssertionError("singular matrix triggered native trial")
    result=solve_window(s,records(P),P,fail,radius_pa=.1)
    assert result["state"]=="UNRESOLVED_JACOBIAN"


def test_comparison_budget_cannot_be_ignored():
    r=records(ROOT)
    r["1D"]["comparison_budget_m3_s"]=[1e-10,0.]
    assert not evaluate_ring(r,ROOT,ANCHOR)["closed"]


@pytest.mark.parametrize("key,value",[
    ("source_outer_sha256","c"*64),("source_generation_sha256","d"*64),
    ("start_s",.0125),("duration_s",.01),("time_level","instantaneous"),
    ("flow_orientation","outward_positive"),("held_pressure_pa",[0.,0.]),
    ("evidence_sha256","unbound"),("comparison_budget_m3_s",[-1.,0.])])
def test_wrong_candidate_source_or_operands_rejected(key,value):
    r=records(P);r["0D"][key]=value
    with pytest.raises(ValueError):evaluate_ring(r,P,ANCHOR)


def test_mismatched_baseline_cannot_enter_newton():
    r=records(P);r["0D"]["mean_inward_flow_m3_s"][0]+=1e-8
    with pytest.raises(ValueError):solve_window(screens(P),r,P,records,radius_pa=.1)


def test_rejected_arm_must_not_publish_flux():
    r=records(P);r["0D"]["state"]="NATIVE_TRIAL_REJECTED"
    with pytest.raises(ValueError):evaluate_ring(r,P,ANCHOR)


def test_refresh_must_keep_same_source():
    def damped(p):
        # Move halfway to the root in residual space, with the correct
        # commanded pressures. The callback then returns a bad source.
        r=records(p)
        for d in r:
            r[d]["mean_inward_flow_m3_s"]=(Q[d]+.5*(np.array(r[d]["mean_inward_flow_m3_s"])-Q[d])+1e-9).tolist()
        return r
    def refresh(p,r):
        s=screens(p);s["0D"]["source_outer_sha256"]="e"*64
        return s
    with pytest.raises(ValueError):solve_window(screens(P),records(P),P,damped,radius_pa=.1,refresh=refresh)
