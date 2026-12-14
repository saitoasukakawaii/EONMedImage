"""Bounded, source-bound finite-window ring closure (research only).

A screened Jacobian supplies directions, never a substitute for a new
native flux evaluation. All pressures are SI; positive flow enters a domain.
No native state is committed by this numerical driver.
"""
import math

import numpy as np

from .finite_window_pressure_jacobian import (
    PORT_MAP, array, assemble_ring, digest_string, positive, require)


def source_key(row):
    t=positive(row["start_s"],"source time")
    h=positive(row["duration_s"],"duration")
    require(math.isfinite(t+h) and t+h>t,"unresolved window clock")
    return (digest_string(row["source_outer_sha256"]),
            digest_string(row["source_generation_sha256"]),t,h)


def evaluate_ring(records, pressure, anchor):
    """Require independently audited window means, not instantaneous ports."""
    p=array(pressure,(3,),"global pressure")
    require(set(records)==set(PORT_MAP),"three native domain evaluations required")
    q=np.zeros(3);unc=np.zeros(3);scale=np.zeros(3)
    identities={}
    for domain,indices in PORT_MAP.items():
        row=records[domain]
        ix=list(indices)
        require(row["domain"]==domain and row["time_level"]=="finite_window_mean"
                and row["flow_orientation"]=="inward_positive"
                and source_key(row)==anchor
                and np.array_equal(array(row["held_pressure_pa"],(2,),"local command"),p[ix]),
                "native candidate source/window/command mismatch")
        identities[domain]=digest_string(row["evidence_sha256"])
        if row["state"]=="NATIVE_TRIAL_REJECTED":
            require("mean_inward_flow_m3_s" not in row and "comparison_budget_m3_s" not in row,
                    "rejected arm exposes flow")
            continue
        require(row["state"]=="ACCEPTED","invalid candidate state")
        flow=array(row["mean_inward_flow_m3_s"],(2,),"native mean inward flux")
        budget=array(row["comparison_budget_m3_s"],(2,),"flux comparison scale")
        require(np.all(budget>=0),"negative comparison scale")
        q[ix]+=flow;unc[ix]+=budget;scale[ix]=np.maximum(scale[ix],abs(flow))
    if any(row["state"]=="NATIVE_TRIAL_REJECTED" for row in records.values()):
        return {"accepted":False,"pressure_pa":p.tolist(),"evidence":identities,
                "rejected_domains":[k for k,v in records.items() if v["state"]=="NATIVE_TRIAL_REJECTED"]}
    # Existing native coupling flow tolerances, and independent ledger
    # absolute volume floor. Comparison scales are engineering, not rigorous errors.
    budget=np.minimum(1e-12+1e-9*scale,5e-13/anchor[3])
    require(all(np.isfinite(x).all() for x in (q,unc,budget,anchor[3]*q)),
            "nonfinite coupling residual")
    passed=bool(np.all(abs(q)+unc<=budget))
    return {"accepted":True,"pressure_pa":p.tolist(),"evidence":identities,
            "residual_m3_s":q.tolist(),"comparison_scale_m3_s":unc.tolist(),
            "residual_budget_m3_s":budget.tolist(),
            "volume_residual_m3":(anchor[3]*q).tolist(),"closed":passed}


def solve_window(screened, baseline, pressure, evaluator, *, radius_pa,
                 max_iterations=8,max_backtracks=8,refresh=None):
    """Safeguarded modified Newton, optionally refreshing screened Jacobians.

    evaluator(p) MUST run/verify new clone-only native trials from the same
    source, or return exact retained evidence for that identical command.
    refresh(p,records) may return freshly screened derivatives at an accepted
    iterate. The initial baseline is reused, not rerun. The callback contract
    is deliberately not an implementation of a native checkpoint writer.
    """
    radius=positive(radius_pa,"pressure trust radius")
    require(type(max_iterations) is int and 1<=max_iterations<=100
            and type(max_backtracks) is int and 0<=max_backtracks<=20,"invalid iteration budget")
    p0=array(pressure,(3,),"held pressure")
    assembly=assemble_ring(screened,p0)
    anchor=source_key(assembly)
    current=evaluate_ring(baseline,p0,anchor)
    require(current["accepted"],"initial native window rejected")
    require(np.array_equal(current["residual_m3_s"],assembly["mean_flow_residual_m3_s"]),
            "baseline flux differs from screened assembly")
    for d in PORT_MAP:
        require(np.array_equal(baseline[d]["mean_inward_flow_m3_s"],
                               screened[d]["screen"]["base_mean_inward_flow_m3_s"]),
                "baseline local flux differs from screened response")
    J=array(assembly["mean_flow_jacobian_m3_s_pa"],(3,3),"initial Jacobian")
    history=[{"iteration":0,"alpha":0.,**current}]
    p=p0.copy()
    seen={tuple(p0)}
    reason="ITERATION_BUDGET_EXHAUSTED"
    for iteration in range(1,max_iterations+1):
        if current["closed"]:
            reason="CLOSED";break
        sv=np.linalg.svd(J,compute_uv=False)
        if sv[-1]<=max(np.finfo(float).tiny,sv[0]*1e-12):
            reason="UNRESOLVED_JACOBIAN";break
        r=np.asarray(current["residual_m3_s"])
        step=np.linalg.solve(J,-r)
        if not np.isfinite(step).all():
            reason="NONFINITE_DIRECTION";break
        norm=float(np.max(abs(step)))
        if norm>radius:step*=radius/norm
        accepted=False
        for k in range(max_backtracks+1):
            alpha=2.**(-k)
            candidate=p+alpha*step
            if (not np.isfinite(candidate).all() or np.max(abs(candidate-p0))>radius
                    or tuple(candidate) in seen):
                continue
            seen.add(tuple(candidate))
            records=evaluator(candidate.copy())
            trial=evaluate_ring(records,candidate,anchor)
            history.append({"iteration":iteration,"alpha":alpha,**trial})
            if not trial["accepted"]:continue
            if (not trial["closed"] and
                    np.linalg.norm(trial["residual_m3_s"],ord=np.inf)>=np.linalg.norm(r,ord=np.inf)):
                continue
            p=candidate;current=trial;accepted=True
            if refresh is not None and not current["closed"]:
                fresh=refresh(p.copy(),records)
                updated=assemble_ring(fresh,p)
                require(source_key(updated)==anchor and
                        np.array_equal(updated["mean_flow_residual_m3_s"],current["residual_m3_s"]),
                        "refreshed screened Jacobian source/baseline mismatch")
                J=array(updated["mean_flow_jacobian_m3_s_pa"],(3,3),"refreshed Jacobian")
            break
        if not accepted:
            reason="NO_ACCEPTABLE_NATIVE_STEP";break
    if current["closed"]:reason="CLOSED"
    return {"schema":"eonmedimage.finite-window-ring-closure","version":1,
            "source_outer_sha256":anchor[0],"source_generation_sha256":anchor[1],
            "start_s":anchor[2],"duration_s":anchor[3],
            "method":"screened-newton" if refresh is not None else "screened-modified-newton",
            "held_pressure_pa":p0.tolist(),"radius_pa":radius,"state":reason,
            "candidate_pressure_pa":p.tolist() if reason=="CLOSED" else None,
            "candidate_evidence":current["evidence"] if reason=="CLOSED" else None,
            "history":history,"native_checkpoint_committed":False,
            "native_coupled_restart_qualified":False,"instantaneous_jacobian_qualified":False}
