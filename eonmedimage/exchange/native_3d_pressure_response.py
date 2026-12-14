"""Two-amplitude finite-window 3D cap-flow response; not an instantaneous DAE tangent."""
import math

import numpy as np

AMPLITUDE_PA = .01
ARMS = {"base": (0.,0.), "p0_plus": (.01,0.), "p0_minus": (-.01,0.),
        "p0_plus_half": (.005,0.), "p0_minus_half": (-.005,0.),
        "p1_plus": (0.,.01), "p1_minus": (0.,-.01),
        "p1_plus_half": (0.,.005), "p1_minus_half": (0.,-.005)}


def response(flows, duration_s):
    """Inward-positive dQ/dp in m3/(s Pa); preserve every negative arm."""
    if set(flows)!=set(ARMS) or not math.isfinite(duration_s) or duration_s<=0:
        raise ValueError("complete fixed-window pressure arm set required")
    negative = [key for key,value in flows.items() if value is None]
    result = {"duration_s":float(duration_s),"full_amplitude_pa":AMPLITUDE_PA,
              "half_amplitude_pa":AMPLITUDE_PA/2,"rejected_arms":negative,
              "response_available":False,"native_dae_qualified":False,
              "instantaneous_jacobian_qualified":False,
              "scope":"finite BE window response from immutable common source"}
    arrays = {}
    for key,value in flows.items():
        if value is None:
            continue
        x=np.asarray(value,float)
        if x.shape!=(2,) or not np.isfinite(x).all():
            raise ValueError("two finite inward cap flows required")
        arrays[key]=x
    if negative:
        return result
    full,half,even_full,even_half=[],[],[],[]
    for i in range(2):
        k=f"p{i}_"
        full.append((arrays[k+"plus"]-arrays[k+"minus"])/(2*AMPLITUDE_PA))
        half.append((arrays[k+"plus_half"]-arrays[k+"minus_half"])/AMPLITUDE_PA)
        even_full.append(arrays[k+"plus"]+arrays[k+"minus"]-2*arrays["base"])
        even_half.append(arrays[k+"plus_half"]+arrays[k+"minus_half"]-2*arrays["base"])
    a,b=np.column_stack(full),np.column_stack(half)
    ef,eh=np.column_stack(even_full),np.column_stack(even_half)
    if not all(np.isfinite(x).all() for x in (a,b,ef,eh)):
        raise ValueError("nonfinite pressure response")
    scale=np.maximum(np.linalg.norm(a,axis=0),np.linalg.norm(b,axis=0))
    error=np.linalg.norm(a-b,axis=0)
    if not np.isfinite(scale).all() or not np.isfinite(error).all():
        raise ValueError("nonfinite pressure response comparison")
    # This is a reported sensitivity diagnostic, not a tuned acceptance
    # tolerance. Zero/unresolved columns are not silently declared accurate.
    return {**result,"response_available":True,
            "row_order":["3D_cap_1_inward","3D_cap_2_inward"],
            "column_order":["pressure_cap_1","pressure_cap_2"],
            "full_dq_dp_m3_s_pa":a.tolist(),"half_dq_dp_m3_s_pa":b.tolist(),
            "full_dvolume_dp_m3_pa":(duration_s*a).tolist(),
            "half_dvolume_dp_m3_pa":(duration_s*b).tolist(),
            "column_absolute_disagreement_m3_s_pa":error.tolist(),
            "column_relative_disagreement":[float(e/s) if s>0 else None for e,s in zip(error,scale)],
            "full_even_defect_m3_s":ef.tolist(),"half_even_defect_m3_s":eh.tolist(),
            "derivative_tolerance_qualified":False}
