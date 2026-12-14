"""Screen paired finite-window sensitivities and assemble a reviewed ring.

All flow operands are inward-positive window means (m3/s), never
instantaneous terminal observations. A passed screen is an engineering
agreement gate, not a proof of derivative accuracy or DAE equilibrium.
"""
import math
import re

import numpy as np

PORT_MAP = {"0D":(0,2), "1D":(0,1), "3D":(1,2)}
JUNCTIONS = ("0D_to_1D", "1D_to_3D", "3D_to_0D")
AMPS = {"base":(0.,0.)}
for j in range(2):
    for name,step in (("plus",.01),("minus",-.01),
                      ("plus_half",.005),("minus_half",-.005)):
        AMPS[f"p{j}_{name}"] = tuple(step if k==j else 0. for k in range(2))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def array(value, shape, label):
    a = np.asarray(value,float)
    require(a.shape==shape and np.isfinite(a).all(),"invalid "+label)
    return a


def digest_string(value):
    require(isinstance(value,str) and re.fullmatch("[0-9a-f]{64}",value) is not None,
            "invalid source SHA-256")
    return value


def positive(value,label):
    v=float(value)
    require(math.isfinite(v) and v>0,"invalid "+label)
    return v


def paired_screen(samples, held_pressure_pa, *, absolute_tolerance, relative_tolerance):
    """Screen derivatives elementwise using actual representable pressure steps.

    Each accepted sample contains pressure_pa, mean_inward_flow_m3_s and
    comparison_budget_m3_s (a nonnegative per-port engineering uncertainty
    scale). A rejected arm is None. The comparison scale is not an estimate
    of the native nonlinear solve's full error. No matrix is released for
    use in joint assembly unless every entry passes and both columns resolve.
    """
    p=array(held_pressure_pa,(2,),"held pressure")
    atol=positive(absolute_tolerance,"absolute derivative tolerance")
    rtol=positive(relative_tolerance,"relative derivative tolerance")
    require(rtol<1. and set(samples)==set(AMPS),"invalid paired screen controls or arms")
    data={}
    negative=[]
    for key,delta in AMPS.items():
        sample=samples[key]
        if sample is None:
            negative.append(key)
            continue
        command=array(sample["pressure_pa"],(2,),"sample command")
        require(np.array_equal(command,p+np.asarray(delta)),"pressure arm command mismatch")
        q=array(sample["mean_inward_flow_m3_s"],(2,),"mean inward flow")
        b=array(sample["comparison_budget_m3_s"],(2,),"comparison budget")
        require(np.all(b>=0),"negative comparison budget")
        # Add floating-point arithmetic allowance; keep this distinct
        # from an unavailable nonlinear/discretization error estimate.
        data[key]=(command,q,b+32*np.finfo(float).eps*abs(q))
    result={"screen_passed":False,"rejected_arms":negative,
            "absolute_tolerance_m3_s_pa":atol,"relative_tolerance":rtol,
            "qualified_mean_flow_jacobian":None,
            "instantaneous_jacobian_qualified":False,"native_dae_qualified":False}
    if negative:
        return result
    _,q0,b0=data["base"]
    def column(j,half):
        suffix="_half" if half else ""
        pp,qp,bp=data[f"p{j}_plus"+suffix]
        pm,qm,bm=data[f"p{j}_minus"+suffix]
        hp,hm=pp[j]-p[j],p[j]-pm[j]
        require(hp>0 and hm>0 and math.isfinite(hp+hm),
                "pressure perturbation lost at floating-point resolution")
        wp,wm=hm/(hp+hm)/hp,hp/(hp+hm)/hm
        estimate=wp*(qp-q0)+wm*(q0-qm)
        noise=abs(wp)*bp+abs(wm)*bm+abs(wm-wp)*b0
        even=(qp-q0)/hp-(q0-qm)/hm
        return estimate,noise,even
    a,ea,oa=map(np.column_stack,zip(*(column(j,False) for j in range(2))))
    b,eb,ob=map(np.column_stack,zip(*(column(j,True) for j in range(2))))
    discrepancy=abs(a-b)
    allowance=atol+rtol*np.maximum(abs(a),abs(b))
    total=discrepancy+ea+eb
    resolved=np.any(abs(b)>eb,axis=0)
    entry_pass=total<=allowance
    require(all(np.isfinite(x).all() for x in (a,b,ea,eb,oa,ob,discrepancy,allowance,total)),
            "nonfinite derivative screening arithmetic")
    passed=bool(np.all(entry_pass) and np.all(resolved))
    return {**result,"screen_passed":passed,
            "base_mean_inward_flow_m3_s":q0.tolist(),
            "full_mean_flow_jacobian":a.tolist(),"half_mean_flow_jacobian":b.tolist(),
            "full_comparison_scale_m3_s_pa":ea.tolist(),"half_comparison_scale_m3_s_pa":eb.tolist(),
            "entry_disagreement_m3_s_pa":discrepancy.tolist(),
            "entry_total_screen_cost_m3_s_pa":total.tolist(),
            "entry_allowance_m3_s_pa":allowance.tolist(),"entry_pass":entry_pass.tolist(),
            "column_resolved":resolved.tolist(),
            "full_one_sided_difference_m3_s_pa":oa.tolist(),
            "half_one_sided_difference_m3_s_pa":ob.tolist(),
            "qualified_mean_flow_jacobian":b.tolist() if passed else None,
            "scope":"two-amplitude engineering screening; not certified derivative error"}


def assemble_ring(records, held_pressure_pa):
    """Assemble sum S_d^T J_d S_d at identical immutable source and window.

    Domain records must come from screened finite-window maps; neither
    an instantaneous port law nor a historical star is accepted.
    """
    require(set(records)==set(PORT_MAP),"complete three-domain records required")
    p=array(held_pressure_pa,(3,),"global held pressure")
    q=np.zeros(3);J=np.zeros((3,3))
    anchor=None
    for domain,indices in PORT_MAP.items():
        row=records[domain]
        require(row["domain"]==domain and row["time_level"]=="finite_window_mean"
                and row["flow_orientation"]=="inward_positive",
                "wrong finite-window domain/time-level/orientation")
        identity=(digest_string(row["source_outer_sha256"]),
                  digest_string(row["source_generation_sha256"]),
                  positive(row["start_s"],"source time"),
                  positive(row["duration_s"],"window duration"))
        if anchor is None:
            anchor=identity
        require(identity==anchor,"different source generation or window")
        ix=list(indices)
        require(np.array_equal(array(row["held_pressure_pa"],(2,),"domain pressure"),p[ix]),
                "domain/global pressure command mismatch")
        screen=row["screen"]
        require(screen["screen_passed"] is True,"unqualified domain pressure response")
        local_q=array(screen["base_mean_inward_flow_m3_s"],(2,),"domain base mean flow")
        local_j=array(screen["qualified_mean_flow_jacobian"],(2,2),"domain Jacobian")
        q[ix]+=local_q
        J[np.ix_(ix,ix)]+=local_j
    h=anchor[3]
    singular=np.linalg.svd(J,compute_uv=False)
    require(all(np.isfinite(x).all() for x in (q,J,h*q,h*J,singular)),
            "nonfinite joint residual or Jacobian")
    cond=float(singular[0]/singular[-1]) if singular[-1]>0 else None
    if cond is not None and not math.isfinite(cond):
        cond=None
    return {"junction_order":list(JUNCTIONS),"held_pressure_pa":p.tolist(),
            "source_outer_sha256":anchor[0],"source_generation_sha256":anchor[1],
            "start_s":anchor[2],"duration_s":h,"end_s":anchor[2]+h,
            "mean_flow_residual_m3_s":q.tolist(),"volume_residual_m3":(h*q).tolist(),
            "mean_flow_jacobian_m3_s_pa":J.tolist(),"volume_jacobian_m3_pa":(h*J).tolist(),
            "singular_values_m3_s_pa":singular.tolist(),"condition_number":cond,
            "native_coupled_restart_qualified":False,"instantaneous_jacobian_qualified":False}
