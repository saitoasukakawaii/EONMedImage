"""Independent BE flux/inventory audit for the exact reviewed native 0D ring."""
import math
import numpy as np

from .finite_window_pressure_jacobian import array, positive, require
from .low_dimensional_state import zero_algebraic


def substep_times(start, duration, max_h):
    start = positive(start, "start")
    duration = positive(duration, "duration")
    max_h = positive(max_h, "max substep")
    end = start + duration
    slack = 8*np.finfo(float).eps*max(abs(start), abs(end), max_h)
    require(math.isfinite(end) and end > start and slack <= 1e-6*max_h,
            "unresolved native clock")
    count = max(1, math.ceil((end-start-slack)/max_h))
    require(count <= 1000000, "native substep limit")
    times = [start] + [start+(end-start)*(k/count) for k in range(1,count)] + [end]
    require(all(0 < b-a <= max_h+slack for a,b in zip(times,times[1:])),
            "invalid native substep partition")
    return times


def within(a,b,atol,rtol,label):
    a,b=np.asarray(a,float),np.asarray(b,float)
    require(a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
            and np.all(abs(a-b)<=atol+rtol*np.maximum(abs(a),abs(b))),label)


def audit_trace(fixture, source, endpoints, duration, pressure_pa, native_volume):
    """Reconstruct endpoint laws, BE balances and inward volume from states.

    The comparison scale is an engineering agreement budget, not a bound
    on the nonlinear solver, temporal discretization, or valve derivatives.
    """
    times=substep_times(source["time_s"],duration,fixture["max_0d_substep_s"])
    require(len(endpoints)==len(times)-1,"missing native BE endpoint")
    p=array(pressure_pa,(2,),"held pressure command")
    v=array(source["volume_m3"],(5,),"source volume")[2:]
    require(np.all(v>0) and source["external_m3"]==0,"invalid source storage")
    v0=v.copy()
    total0=math.fsum(v)
    budget=1e-16+1e-10*total0
    terms=[];scale_terms=[];diagnostics=[]
    for i,(row,left,right) in enumerate(zip(endpoints,times,times[1:]),1):
        require(row["time_s"]==right and row["identity"]==source["identity"]
                and row["initial_volume_m3"]==source["initial_volume_m3"]
                and row["external_m3"]==0 and row["history_sizes"]==source["history_sizes"],
                "native 0D endpoint clock/identity mismatch")
        within(row["port_pressure_pa"],p,1e-10,1e-13,"endpoint command mismatch")
        dt=right-left
        w=array(row["volume_m3"],(5,),"endpoint volume")
        require(np.all(w[:2]==0) and np.all(w[2:]>0),"invalid endpoint storage")
        w=w[2:]
        law=zero_algebraic(fixture,right,w,p)
        q=array(law["flow_m3_s"],(4,),"independent branch flows")
        actual=array(row["flow_m3_s"],(4,),"native branch flows")
        within(row["pressure_pa"],law["pressure_pa"],1e-9,1e-10,"endpoint pressure law mismatch")
        within(actual,q,1e-15,1e-10,"endpoint branch law mismatch")
        q0,q1,q2,q3=q
        local=w-v-dt*np.array([q2-q3,q3-q0,q1-q2])
        require(np.max(abs(local))<=budget,"independent node BE balance failed")
        inward=np.array([-q0,q1])
        terms.append(dt*inward)
        scale_terms.append(dt*(1e-15+1e-10*np.maximum(abs(q[:2]),abs(actual[:2]))))
        diagnostics.append({"index":i,"time_s":right,"dt_s":dt,
                            "inward_flow_m3_s":inward.tolist(),
                            "node_be_residual_m3":local.tolist(),"valves":law["valves"]})
        v=w
    independent=np.array([math.fsum(float(x[j]) for x in terms) for j in range(2)])
    native=array(native_volume,(2,),"native integrated volume")
    within(native,independent,1e-18,1e-9,"native/independent integrated flux mismatch")
    residual=math.fsum([*v,*(-v0),*(-independent)])
    require(abs(residual)<=budget,"independent window inventory balance failed")
    h=times[-1]-times[0]
    scale=(1e-18+1e-9*np.maximum(abs(native),abs(independent))+
           np.array([math.fsum(float(x[j]) for x in scale_terms) for j in range(2)]))/h
    mean=independent/h
    require(np.isfinite(scale).all() and np.isfinite(mean).all(),"nonfinite window response")
    return {"independent_inward_volume_m3":independent.tolist(),
            "mean_inward_flow_m3_s":mean.tolist(),"comparison_budget_m3_s":scale.tolist(),
            "inventory_residual_m3":residual,"inventory_budget_m3":budget,
            "substeps":diagnostics,"valve_switches_across_arms_not_certified":True}
