"""Time-level-aware inward-flow diagnostics for the reviewed three-domain ring.

Historical accepted substep stars and adjacent FV cell values are not
new instantaneous terminal fluxes. No endpoint mismatch is a restart gate.
"""
import math

import numpy as np


JUNCTIONS = (
    ("0D_to_1D", ("0D",0), ("1D",0)),
    ("1D_to_3D", ("1D",1), ("3D",0)),
    ("3D_to_0D", ("3D",1), ("0D",1)),
)
DOMAINS = ("0D","1D","3D")


def _vector(value, size, label):
    a = np.asarray(value,dtype=float)
    if a.shape != (size,) or not np.isfinite(a).all():
        raise ValueError("invalid "+label)
    return a


def verify_ring(junctions):
    """Require the reviewed topology; order of ports in a pair is immaterial."""
    if not isinstance(junctions,list) or len(junctions)!=3:
        raise ValueError("invalid reviewed ring junctions")
    groups=[]
    for group in junctions:
        if (not isinstance(group,list) or len(group)!=2
                or any(not isinstance(p,list) or len(p)!=2
                       or p[0] not in DOMAINS or type(p[1]) is not int
                       or p[1] not in (0,1) for p in group)):
            raise ValueError("invalid reviewed ring junction")
        groups.append(frozenset(tuple(p) for p in group))
    if set(groups)!={frozenset((a,b)) for _,a,b in JUNCTIONS}:
        raise ValueError("wrong reviewed ring topology")


def signed_flows(zero_branch_q, one_cell_q, one_stars, cap_outward_q):
    """Convert each source to positive-inward SI flows without mixing clocks."""
    q0 = _vector(zero_branch_q,4,"0D branch flow")
    q1 = np.asarray(one_cell_q,float)
    if q1.ndim!=1 or len(q1)<2 or not np.isfinite(q1).all():
        raise ValueError("invalid 1D FV flow")
    star = _vector(one_stars,6,"historical 1D star")
    if min(star[0],star[1],star[4])<=0:
        raise ValueError("invalid historical 1D star area or speed")
    cap = _vector(cap_outward_q,2,"3D outward cap flow")
    return {"0D_instantaneous_m3_s":[-float(q0[0]),float(q0[1])],
            "1D_adjacent_cell_proxy_m3_s":[float(q1[0]),-float(q1[-1])],
            "1D_historical_star_m3_s":[float(star[2]),-float(star[3])],
            "3D_instantaneous_cap_m3_s":(-cap).tolist()}


def endpoint_diagnostics(zero_branch_q, one_cell_q, one_stars, cap_outward_q):
    """Report same-time defects only where both actual instantaneous fluxes exist."""
    flows=signed_flows(zero_branch_q,one_cell_q,one_stars,cap_outward_q)
    actual={"0D":flows["0D_instantaneous_m3_s"],
            "3D":flows["3D_instantaneous_cap_m3_s"]}
    results={}
    for name,a,b in JUNCTIONS:
        if a[0]!="1D" and b[0]!="1D":
            value=math.fsum(actual[d][i] for d,i in (a,b))
            results[name]={"instantaneous_inward_sum_m3_s":value,
                           "instantaneous_observable":True,
                           "adjacent_cell_proxy_sum_m3_s":None,
                           "historical_star_mixed_time_sum_m3_s":None}
        else:
            def residual(one_key):
                values={**actual,"1D":flows[one_key]}
                return math.fsum(values[d][i] for d,i in (a,b))
            results[name]={"instantaneous_inward_sum_m3_s":None,
                           "instantaneous_observable":False,
                           "adjacent_cell_proxy_sum_m3_s":residual("1D_adjacent_cell_proxy_m3_s"),
                           "historical_star_mixed_time_sum_m3_s":residual("1D_historical_star_m3_s")}
    return {"signed_inward_flows":flows,"junctions":results,
            "instantaneous_1d_terminal_flux_reconstructed":False,
            "native_coupled_restart_qualified":False}


def compare_endpoints(accepted,candidate):
    """Keep the source mismatch distinct from the perturbation-induced change."""
    result={}
    for name,_,_ in JUNCTIONS:
        a,b=accepted["junctions"][name],candidate["junctions"][name]
        if a["instantaneous_observable"]!=b["instantaneous_observable"]:
            raise ValueError("endpoint observability changed")
        delta={}
        for key in ("instantaneous_inward_sum_m3_s","adjacent_cell_proxy_sum_m3_s",
                    "historical_star_mixed_time_sum_m3_s"):
            if (a[key] is None)!=(b[key] is None):
                raise ValueError("endpoint diagnostic schema changed")
            delta[key]=None if a[key] is None else math.fsum([b[key],-a[key]])
        result[name]=delta
    return result


def historical_window(records, junctions, accepted_time_s):
    """Integrate original accepted windows only; never infer history from endpoints."""
    verify_ring(junctions)
    if not records or not math.isfinite(accepted_time_s) or accepted_time_s<=0:
        raise ValueError("missing accepted history")
    volumes={(d,i):[] for d in DOMAINS for i in (0,1)}
    previous=0.
    for row in records:
        t0,t1=float(row["t0"]),float(row["t1"])
        if not math.isfinite(t0) or not math.isfinite(t1) or t0!=previous or t1<=t0:
            raise ValueError("noncontiguous accepted history")
        previous=t1
        if set(row["domains"])!=set(DOMAINS):
            raise ValueError("missing accepted domains")
        for d in DOMAINS:
            ports=row["domains"][d]["ports"]
            if (len(ports)!=2 or {p["id"] for p in ports}!={0,1}
                    or any(type(p["id"]) is not int for p in ports)):
                raise ValueError("missing or duplicate accepted port")
            for p in ports:
                v=float(p["inward_volume_m3"])
                if not math.isfinite(v):
                    raise ValueError("nonfinite historical volume")
                volumes[d,p["id"]].append(v)
    if previous!=accepted_time_s:
        raise ValueError("history endpoint mismatch")
    sums={p:math.fsum(v) for p,v in volumes.items()}
    return {"duration_s":previous,"windows":len(records),
            "inward_volume_m3":{d:[sums[d,0],sums[d,1]] for d in DOMAINS},
            "junctions":{name:{
                "integrated_inward_sum_m3":math.fsum([sums[a],sums[b]]),
                "window_mean_inward_sum_m3_s":math.fsum([sums[a],sums[b]])/previous}
                for name,a,b in JUNCTIONS},
            "scope":"original accepted history, not candidate or endpoint quadrature"}
