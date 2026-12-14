import copy
import math

import numpy as np
import pytest

from eonmedimage.exchange.native_0d_pressure_response import audit_trace, substep_times


def manufactured():
    # Passive interval, mitral/aortic both closed. Construct exact BE
    # volumes backward from prescribed endpoint states. SI throughout.
    f={"period_s":.8,"max_0d_substep_s":.0005,
       "pump":{"reference_volume_m3":1e-5,"compliance_m3_pa":1e-8,
               "active_to_passive_elastance_ratio":6.,
               "onset_s":.1,"rise_s":.15,"fall_s":.2},
       "arterial":{"reference_volume_m3":1e-5,"compliance_m3_pa":1e-8},
       "venous":{"reference_volume_m3":1e-5,"compliance_m3_pa":1e-8},
       "proximal_resistance_pa_s_m3":2e7,"distal_resistance_pa_s_m3":2e7,
       "mitral_resistance_pa_s_m3":1e7,"aortic_resistance_pa_s_m3":1e7}
    p=np.array([.45,.2])
    t,h=.00625,.001
    times=substep_times(t,h,f["max_0d_substep_s"])
    v=np.array([1.0003e-5,1.0005e-5,1.00025e-5])
    records=[];increments=[]
    for a,b in reversed(list(zip(times,times[1:]))):
        ps=(v-1e-5)/1e-8
        assert ps[2]<ps[0]<ps[1]
        q0=(ps[1]-p[0])/2e7
        q1=(p[1]-ps[2])/2e7
        q=np.array([q0,q1,0.,0.])
        records.append({"time_s":b,"identity":"reviewed","initial_volume_m3":3e-5,
                        "external_m3":0.,"history_sizes":{"qmean":4,"qforward":4},
                        "port_pressure_pa":p.copy(),"volume_m3":np.r_[0.,0.,v],
                        "pressure_pa":np.r_[p,ps],"flow_m3_s":q})
        increments.append((b-a)*np.array([-q0,q1]))
        v=v-(b-a)*np.array([0.,-q0,q1])
    records.reverse()
    source={**records[0],"time_s":t,"volume_m3":np.r_[0.,0.,v]}
    volume=np.array([math.fsum(float(x[j]) for x in increments) for j in range(2)])
    return f,source,records,h,p,volume


def test_be_trace_checks_all_native_endpoints_and_inward_sign():
    f,source,rows,h,p,volume=manufactured()
    r=audit_trace(f,source,rows,h,p,volume)
    np.testing.assert_allclose(r["independent_inward_volume_m3"],volume,rtol=1e-10)
    np.testing.assert_allclose(r["mean_inward_flow_m3_s"],volume/h,rtol=1e-10)
    assert all(v<0 for v in r["mean_inward_flow_m3_s"])
    assert len(r["substeps"])==2
    assert abs(r["inventory_residual_m3"])<=r["inventory_budget_m3"]
    assert all(v>0 for v in r["comparison_budget_m3_s"])


def test_substep_partition_matches_native_clock():
    times=substep_times(.00625,.00625,.0005)
    assert len(times)==14 and times[-1]==.0125
    assert max(np.diff(times))<=.0005
    with pytest.raises(ValueError):
        substep_times(.00625,0.,.0005)
    with pytest.raises(ValueError):
        substep_times(1e20,1e-5,.0005)


@pytest.mark.parametrize("mutation",["missing","clock","identity","command","flow","pressure","inventory","native_flux"])
def test_fail_closed(mutation):
    f,source,rows,h,p,volume=manufactured()
    rows=copy.deepcopy(rows)
    if mutation=="missing": rows.pop()
    elif mutation=="clock": rows[0]["time_s"]+=1e-5
    elif mutation=="identity": rows[0]["identity"]="wrong"
    elif mutation=="command": rows[0]["port_pressure_pa"][0]+=.01
    elif mutation=="flow": rows[0]["flow_m3_s"][0]+=1e-8
    elif mutation=="pressure": rows[0]["pressure_pa"][2]+=.01
    elif mutation=="inventory": source["volume_m3"][2]+=1e-9
    elif mutation=="native_flux": volume[0]+=1e-10
    with pytest.raises(ValueError):
        audit_trace(f,source,rows,h,p,volume)
