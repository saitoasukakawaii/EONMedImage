"""Pinned low-dimensional state wire format and detached inventory tests."""
import json
import math
import numpy as np
import pytest

# Dedicated retained-state CI installs PyYAML explicitly. The minimal
# project test extra does not require this optional wire-format reader.
pytest.importorskip("yaml")

from eonmedimage.exchange.low_dimensional_state import (
    PA_PER_MMHG, M3_PER_ML, NODES, BRANCHES, ONE_FIELDS, LowChart,
    outer_payload, zero_algebraic, zero_state, one_state)


def fixture():
    return {
        "period_s":.8,"max_0d_substep_s":.0005,
        "pump":{"reference_volume_m3":1e-5,"compliance_m3_pa":1e-8,
                "initial_pressure_pa":.3,"active_to_passive_elastance_ratio":6.,
                "onset_s":.1,"rise_s":.15,"fall_s":.2},
        "arterial":{"reference_volume_m3":1e-5,"compliance_m3_pa":1e-8,"initial_pressure_pa":.5},
        "venous":{"reference_volume_m3":1e-5,"compliance_m3_pa":1e-8,"initial_pressure_pa":.25},
        "proximal_resistance_pa_s_m3":2e7,"distal_resistance_pa_s_m3":2e7,
        "mitral_resistance_pa_s_m3":1e7,"aortic_resistance_pa_s_m3":1e7,
    }


def quoted(s):
    return '"'+s.replace("\\","\\\\").replace('"','\\"')+'"'


def vec(v):
    return " ".join([str(len(v)),*(format(float(x),".17g") for x in v)])


def identity(f):
    out=[quoted("EONCardio0D:01d285332ca03dda19558f3aeb7b230e3ce13f57:1"),quoted(""),
         str(60/f["period_s"]),"1e-5",str(f["max_0d_substep_s"]),
         "800","80","2","1","0","0","0","2","0","1","5"]
    for i,name in enumerate(NODES):
        out += [quoted(name),str([5,5,4,0,0][i])]
        a=np.zeros(20)
        if i<2:a[4]=f[("arterial","venous")[i]]["initial_pressure_pa"]/PA_PER_MMHG
        else:
            x=f[("pump","arterial","venous")[i-2]]
            a[0]=1/(x["compliance_m3_pa"]*PA_PER_MMHG*1e6)
            a[3]=x["reference_volume_m3"]*1e6
            a[2]=a[3]+x["compliance_m3_pa"]*x["initial_pressure_pa"]*1e6
            if i==2:
                a[1]=a[0]*x["active_to_passive_elastance_ratio"]
                a[7:10]=[x["onset_s"],x["rise_s"],x["fall_s"]]
        out.extend(str(x) for x in a)
    out.append("4")
    for name,src,dst,valve,key in BRANCHES:
        out.extend([quoted(name),quoted(src),quoted(dst),str(int(valve)),
                    str(f[key]*1e-6/PA_PER_MMHG),*["0"]*11,"0","0"])
    out.extend(["0","0","0"])
    return " ".join(out)+" "


def checkpoints():
    f=fixture();t=.00625;p=np.array([.45,.4,.2])
    v=np.array([1.0003e-5,1.0005e-5,1.00025e-5])
    z=zero_algebraic(f,t,v,p[[0,2]])
    id0=identity(f)
    initial=math.fsum(f[k]["reference_volume_m3"]+f[k]["compliance_m3_pa"]*f[k]["initial_pressure_pa"] for k in ("pump","arterial","venous"))
    zero=" ".join(["CARDIO0D","1",quoted(id0),str(t),"0",str(initial/M3_PER_ML),
        *map(str,p[[0,2]]/PA_PER_MMHG),vec(z["pressure_pa"]/PA_PER_MMHG),
        vec(np.r_[0.,0.,v]/M3_PER_ML),vec(z["flow_m3_s"]/M3_PER_ML),
        vec([]),vec([]),vec(np.zeros(4)),vec(np.zeros(4))])
    config={"network":[{"label":"b0001","M":5,"L":.02}],"solver":{"Ccfl":.5}}
    a=np.array([.001,.0011,.0012,.0013,.0014]);q=np.arange(5)*1e-8
    V=math.fsum(a*.004)
    fields=[a,q]+[np.zeros(5)]*10+[np.zeros(0)]
    assert len(fields)==len(ONE_FIELDS)
    native=" ".join(["EON1D","1",quoted(json.dumps(config)),str(t),".001","7",str(V),".001","1",
                    quoted("b0001"),*[vec(x) for x in fields],".001",".001","0","0","1","0","-1"])
    one=" ".join(["CARDIO1D","1",".5","10000","2","1e-10","-2e-10",quoted(native)])
    outer=" ".join(["EONCOUPLE","1",str(t),"3","3",
        quoted("0D_to_1D"),str(p[0]),"2","0","0","1","0",
        quoted("1D_to_3D"),str(p[1]),"2","1","1","2","0",
        quoted("3D_to_0D"),str(p[2]),"2","2","1","0","1",
        quoted(zero),quoted(one),quoted("opaque native 3D state")])
    return f,t,p,v,a,q,config,zero,one,outer


def test_outer_and_native_storage_fields():
    f,t,p,v,a,q,config,zero,one,outer=checkpoints()
    time,pressure,payload=outer_payload(outer)
    assert time==t and payload==[zero,one,"opaque native 3D state"]
    np.testing.assert_array_equal(pressure,p)
    z=zero_state(payload[0],f,t,p)
    o=one_state(payload[1],config,t)
    np.testing.assert_allclose(z["volume_m3"][2:],v,rtol=1e-15)
    np.testing.assert_array_equal(o["area_m2"],a)
    np.testing.assert_array_equal(o["flow_m3_s"],q)
    assert o["volume_m3"]==pytest.approx(math.fsum(a*.004))
    assert z["history_sizes"]=={"qforward":4,"qmean":4}
    assert len(o["cache_sizes"])==11


def test_fail_closed_wrong_native_source_or_truncated_payload():
    f,t,p,v,a,q,config,zero,one,outer=checkpoints()
    with pytest.raises(ValueError,match="topology"):outer_payload(outer.replace('"0D_to_1D" 0.45 2 0 0 1 0','"0D_to_1D" 0.45 2 0 1 1 0'))
    with pytest.raises(ValueError):zero_state(zero,f,t+.01,p)
    with pytest.raises(ValueError):zero_state(zero,f,t,p+1.)
    f["proximal_resistance_pa_s_m3"]*=2
    with pytest.raises(ValueError):zero_state(zero,f,t,p)
    config["network"][0]["L"]=.03
    with pytest.raises(ValueError,match="configuration identity"):one_state(one,config,t)
    with pytest.raises(ValueError):outer_payload(outer+" extra")
    with pytest.raises(ValueError):one_state(one[:-8],config,t)


def test_joint_inventory_and_terminal_cells_for_all_modes():
    f,t,p,v,a,q,config,zero,one,_=checkpoints()
    z=zero_state(zero,f,t,p);o=one_state(one,config,t)
    chart=LowChart.build(5,.004)
    assert len(chart.keys)==9 and chart.basis.shape==(9,8)
    np.testing.assert_allclose(chart.basis.T@chart.basis,np.eye(8),atol=1e-14)
    np.testing.assert_allclose(chart.inventory_gradient@chart.basis,0,atol=1e-24)
    for kind in ("storage","area","flow","redistribution"):
        direction=chart.direction(kind)
        for eps in (.1,.05):
            report,arms=chart.pair(f,t,z,o,direction,eps)
            for name,w in arms.items():
                assert abs(report[name]["combined_inventory_error_m3"])<1e-18
                np.testing.assert_array_equal(w["area_m2"][[0,-1]],a[[0,-1]])
                np.testing.assert_array_equal(w["flow_m3_s"][[0,-1]],q[[0,-1]])
                if kind=="redistribution":
                    assert abs(report[name]["zero_inventory_change_m3"])>0
                    assert report[name]["zero_inventory_change_m3"]==pytest.approx(-report[name]["one_inventory_change_m3"],abs=1e-19)
                else:
                    assert abs(report[name]["zero_inventory_change_m3"])<1e-18
                    assert abs(report[name]["one_inventory_change_m3"])<1e-18
    np.testing.assert_array_equal(o["area_m2"],a)
    np.testing.assert_array_equal(o["flow_m3_s"],q)
    with pytest.raises(ValueError,match="inventory tangent"):
        chart.pair(f,t,z,o,np.eye(len(chart.keys))[0],.1)


def test_ideal_valve_active_set_is_not_smoothed():
    f=fixture();p=np.array([.45,.2]);t=.00625
    base=np.array([1.00025e-5,1.0005e-5,1.00025e-5])
    law=zero_algebraic(f,t,base,p)
    assert abs(law["flow_m3_s"][2])<1e-15
    positive=base.copy();positive[2]+=1e-10
    law=zero_algebraic(f,t,positive,p)
    assert law["valves"]["mitral"]["open"] and law["flow_m3_s"][2]>0
    positive[2]-=2e-10
    assert zero_algebraic(f,t,positive,p)["flow_m3_s"][2]==0


def test_zero_directional_audit_at_exact_valve_kink():
    from eonmedimage.exchange.low_dimensional_state import zero_directional_audit
    f = fixture()
    v = np.array([f[k]["reference_volume_m3"] for k in ("pump", "arterial", "venous")])
    d = np.array([1e-9, -1e-9, 0.])
    out = zero_directional_audit(f, .00625, v, np.zeros(2), d, .1)
    mitral, aortic = (out["branches"][k] for k in ("mitral", "aortic"))
    assert mitral["at_nonsmooth_base"] and aortic["at_nonsmooth_base"]
    assert mitral["right_derivative_m3_s"] == 0.
    assert mitral["left_derivative_m3_s"] < 0.
    assert aortic["right_derivative_m3_s"] > 0.
    assert aortic["left_derivative_m3_s"] == 0.
    for arm in (mitral, aortic):
        assert arm["switch_location_dimensionless"] == 0.
        assert not arm["smooth_on_closed_probe_interval"]
        assert arm["maximum_secant_error_m3_s"] <= arm["roundoff_budget_m3_s"]
        assert arm["observed_centered_m3_s"] == pytest.approx(
            .5*(arm["right_derivative_m3_s"]+arm["left_derivative_m3_s"]), abs=1e-18)


def test_zero_directional_audit_finite_crossing_and_shrunk_probe():
    from eonmedimage.exchange.low_dimensional_state import zero_directional_audit
    f = fixture()
    v = np.array([f[k]["reference_volume_m3"] for k in ("pump", "arterial", "venous")])
    # Aortic baseline margin is positive; the negative full arm closes it.
    d = np.array([1e-9, -1e-9, 0.])
    v[0] += .15e-9
    full = zero_directional_audit(f, .00625, v, np.zeros(2), d, .1)["branches"]["aortic"]
    half = zero_directional_audit(f, .00625, v, np.zeros(2), d, .05)["branches"]["aortic"]
    assert full["switch_location_dimensionless"] == pytest.approx(-.075, abs=1e-10)
    assert not full["smooth_on_closed_probe_interval"]
    assert not full["at_nonsmooth_base"]
    assert half["smooth_on_closed_probe_interval"]
    assert full["right_derivative_m3_s"] == full["left_derivative_m3_s"]
    assert full["observed_centered_m3_s"] < full["right_derivative_m3_s"]
    assert half["observed_centered_m3_s"] == pytest.approx(half["right_derivative_m3_s"], abs=1e-18)
    with pytest.raises(ValueError):
        zero_directional_audit(f, .00625, v, np.zeros(2), d, 0.)
    with pytest.raises(ValueError):
        zero_directional_audit(f, .00625, v, np.zeros(2), [0., np.nan, 0.], .1)


def test_zero_directional_audit_zero_storage_direction():
    from eonmedimage.exchange.low_dimensional_state import zero_directional_audit
    f, t, p, v, *_ = checkpoints()
    out = zero_directional_audit(f, t, v, p[[0, 2]], np.zeros(3), .1)
    for branch in out["branches"].values():
        assert branch["observed_forward_backward_m3_s"] == [0., 0.]
        assert branch["right_derivative_m3_s"] == branch["left_derivative_m3_s"] == 0.
        assert branch["smooth_on_closed_probe_interval"]


def test_cross_runner_basis_diagnostics_checked_by_invariants():
    import copy
    from eonmedimage.exchange.low_dimensional_state import compare_chart_report, verify_basis_replay
    chart=LowChart.build(5,.004)
    b=chart.basis
    a=b[:,::-1].copy()
    a[:,0]*=-1
    g=chart.inventory_gradient
    def stage(z):
        return {"basis_orthogonality_frobenius":float(np.linalg.norm(z.T@z-np.eye(z.shape[1]))),
                "inventory_tangent_residual_m3":float(np.linalg.norm(g@z)),
                "time_s":.00625,"candidate":{"valve_open":True,"volume_m3":1e-5}}
    old=stage(a);fresh=stage(b)
    # Representation-dependent diagnostics may differ within roundoff.
    old["basis_orthogonality_frobenius"]+=1e-15
    # Keep the recorded diagnostic a JSON-native float, not a NumPy scalar.
    old["inventory_tangent_residual_m3"]+=float(1e-16*np.linalg.norm(g))
    def report(s):
        return {"schema":"test","stages":{"source":s,"continued":s}}
    compare_chart_report(report(old),report(fresh))
    verify_basis_replay(a,b,g,old,fresh)
    changed=copy.deepcopy(old);changed["candidate"]["valve_open"]=False
    with pytest.raises(ValueError,match="candidate.valve_open"):
        compare_chart_report(report(changed),report(fresh))
    changed=copy.deepcopy(old);changed["candidate"]["volume_m3"]+=1e-16
    with pytest.raises(ValueError,match="candidate.volume_m3"):
        compare_chart_report(report(changed),report(fresh))
    changed=copy.deepcopy(old);changed["basis_orthogonality_frobenius"]=1e-9
    with pytest.raises(ValueError,match="basis diagnostic"):
        verify_basis_replay(a,b,g,changed,fresh)
    broken=a.copy();broken[:,0]+=g/np.linalg.norm(g)*.01
    with pytest.raises(ValueError,match="basis diagnostic|subspace"):
        verify_basis_replay(broken,b,g,old,fresh)
