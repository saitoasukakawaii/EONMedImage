"""Manufactured source identity, orientation and independent closure tests."""
import copy
import math

import numpy as np
import pytest

from eonmedimage.exchange.frozen_ring_pressure import ElasticPort, NAMES
from eonmedimage.exchange.retained_ring_pressure import bind_observation, independent_junctions, solve_case


def fixture():
    return {"period_s":.8,
            "pump":{"reference_volume_m3":1e-5,"compliance_m3_pa":1e-8,
                    "active_to_passive_elastance_ratio":6.,"onset_s":.1,"rise_s":.15,"fall_s":.2},
            "arterial":{"reference_volume_m3":1e-5,"compliance_m3_pa":1e-8},
            "venous":{"reference_volume_m3":1e-5,"compliance_m3_pa":1e-8},
            "proximal_resistance_pa_s_m3":1e8,"distal_resistance_pa_s_m3":2e8,
            "mitral_resistance_pa_s_m3":1e7,"aortic_resistance_pa_s_m3":1e7}


SHA="a"*64
TIME=.00625


def port(model,p):
    r=1+(p-model.offset)/model.beta
    A=model.area0*r*r
    c=math.sqrt(model.beta*r/(2*model.rho))
    q=-model.inward(p)
    return {"area_m2":A,"pressure_pa":p,"outward_flow_m3_s":q,
            "inward_flow_m3_s":-q,"port_mach":abs(q/A)/c,
            "wall_parameters":{"face_reference_area_m2":model.area0,
                "face_beta_pa":model.beta,"density_kg_m3":model.rho,
                "external_pressure_pa":model.offset,"diastolic_pressure_pa":0.}}


def case():
    f=fixture();m=ElasticPort(1e-4,8000.,1060.,1000.,8.)
    target=np.array([1800.,2200.,1900.])
    held=target+np.array([50.,-50.,50.])
    cap=np.array([m.inward(target[1]),-2e-6])
    art=target[0]+f["proximal_resistance_pa_s_m3"]*m.inward(target[0])
    ven=target[2]-f["distal_resistance_pa_s_m3"]*cap[1]
    v=np.array([1.01e-5,1e-5+1e-8*art,1e-5+1e-8*ven])
    obs={"time_s":TIME,"held_pressure_pa":held[:2].tolist(),
         "checkpoint_sha256":SHA,"checkpoint_unchanged":True,"no_time_advance":True,
         "native_coupled_restart_qualified":False,
         "ports":[port(m,p) for p in held[:2]]}
    return f,v,obs,held,cap,target


def test_same_time_bound_three_junction_closure():
    f,v,obs,held,cap,target=case()
    old=copy.deepcopy(obs)
    result=solve_case(f,TIME,v,obs,SHA,held,cap,(10.,100.))
    narrow,wide=result["pressure_budget_sweep"]
    assert narrow["candidate_pressures_pa"] is None
    assert not narrow["frozen_3d_flow_closure"]
    assert wide["frozen_3d_flow_closure"],wide
    np.testing.assert_allclose(wide["candidate_pressures_pa"],target,rtol=0,atol=1e-4)
    for name in NAMES:
        a=wide["independent_candidate_junctions"][name]
        assert abs(a["residual_m3_s"])<=a["budget_m3_s"]
    assert obs==old
    assert result["native_coupled_restart_qualified"] is False


@pytest.mark.parametrize("key,value",[("time_s",TIME+.001),
                                     ("checkpoint_sha256","b"*64),
                                     ("held_pressure_pa",[0.,0.])])
def test_reject_different_source(key,value):
    _,_,obs,held,_,_=case()
    obs[key]=value
    with pytest.raises(ValueError,match="binding"):
        bind_observation(obs,TIME,held[:2],SHA)


@pytest.mark.parametrize("key",["checkpoint_unchanged","no_time_advance"])
def test_reject_mutating_observation(key):
    _,_,obs,held,_,_=case();obs[key]=False
    with pytest.raises(ValueError,match="observation receipt"):
        bind_observation(obs,TIME,held[:2],SHA)


def test_reject_corrupted_sign():
    _,_,obs,held,_,_=case()
    obs["ports"][0]["inward_flow_m3_s"]*=-1
    with pytest.raises(ValueError,match="anchor observation"):
        bind_observation(obs,TIME,held[:2],SHA)


def test_independent_junction_signs():
    f,v,obs,_,cap,target=case()
    audit=independent_junctions(f,TIME,v,obs["ports"],cap,target)
    assert audit["1D_to_3D"]["inward_flows_m3_s"][1]==-cap[0]
    assert audit["3D_to_0D"]["inward_flows_m3_s"][0]==-cap[1]
    assert max(abs(a["residual_m3_s"]) for a in audit.values())<1e-13


@pytest.mark.parametrize("radii",[(),(0.,),(100.,10.),(10.,10.),(float("inf"),)])
def test_reject_invalid_pressure_sweep(radii):
    f,v,obs,held,cap,_=case()
    with pytest.raises(ValueError,match="pressure budgets"):
        solve_case(f,TIME,v,obs,SHA,held,cap,radii)
