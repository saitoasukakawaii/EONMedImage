import copy
import math

import pytest

from eonmedimage.exchange.instantaneous_ports import (
    spatial_end_value,verify_observation,verify_port,
)


def fixture(inlet,balanced=False):
    state={"time_s":.1,"area_m2":[1.,1.,1.,1.],
           "flow_m3_s":[.25,.25,.25,.25],"dx_m":.1}
    beta,rho,face=8.,1.,1.
    c=math.sqrt(beta/(2*rho))
    u=(-1. if inlet else 1.)*.25
    port={"node":1 if inlet else 2,"end":"inlet" if inlet else "outlet",
          "pressure_balanced":balanced,"interior_area_m2":1.,
          "interior_axial_flow_m3_s":.25,"face_reference_area_m2":face,
          "face_beta_pa":beta,"density_kg_m3":rho,"external_pressure_pa":1.,
          "diastolic_pressure_pa":2.,"reference_wave_speed_m_s":c,
          "cell_reference_area_m2":1.,"cell_beta_pa":beta,
          "neighbour_reference_area_m2":1.,"neighbour_beta_pa":beta,
          "area_m2":1.,"pressure_pa":3.,"outward_flow_m3_s":u,
          "wave_speed_m_s":c,"dp_doutflow_pa_s_m3":-rho*c*c/(c-u)}
    return state,port


@pytest.mark.parametrize("inlet",[True,False])
@pytest.mark.parametrize("balanced",[True,False])
def test_constant_accepted_spatial_characteristic(inlet,balanced):
    state,p=fixture(inlet,balanced)
    got=verify_port(state,p,3.,inlet)
    assert got["inward_flow_m3_s"]==(.25 if inlet else -.25)
    assert got["invariant_defect_m_s"]==0.
    assert got["port_mach"]==.125


def test_pinned_end_limiter_not_generic_superbee():
    assert spatial_end_value(1.,2.,.1,True)==1.
    assert spatial_end_value(1.,2.,.1,False)==1.
    # At a positive terminal slope the pinned xi_R limits r=INT_MAX.
    k=1./3.
    phi=2./(1-k+(1+k)*2147483647.)
    assert spatial_end_value(2.,1.,.1,False)==pytest.approx(2.+.25*phi*(1-k),
                                                        rel=0,abs=1e-15)


def test_nontrivial_pressure_boundary():
    state,p=fixture(False)
    a=1.01**2
    c=math.sqrt(4.*1.01)
    u=.25+4.*(2.-c)
    p.update(area_m2=a,pressure_pa=3.08,outward_flow_m3_s=a*u,
             wave_speed_m_s=c,dp_doutflow_pa_s_m3=-c*c/(a*(c-u)))
    assert verify_port(state,p,3.08,False)["invariant_defect_m_s"]==pytest.approx(0.,abs=1e-14)


@pytest.mark.parametrize("field",["outward_flow_m3_s","interior_axial_flow_m3_s",
                                  "dp_doutflow_pa_s_m3","wave_speed_m_s"])
def test_reject_tampered_native_fields(field):
    state,p=fixture(True)
    p[field]*=1.01
    with pytest.raises(ValueError,match="differs"):
        verify_port(state,p,3.,True)


def test_observation_requires_byte_identity_and_no_time_advance():
    state,a=fixture(True)
    _,b=fixture(False)
    obs={"time_s":state["time_s"],"ports":[a,b],
         **{k:True for k in ("checkpoint_unchanged","repeat_exact",
                             "invalid_command_rejected","no_time_advance","no_trial")}}
    r=verify_observation(state,obs,[3.,3.])
    assert not r["native_coupled_restart_qualified"]
    for key in ("checkpoint_unchanged","repeat_exact","invalid_command_rejected",
                "no_time_advance","no_trial"):
        bad=copy.deepcopy(obs);bad[key]=False
        with pytest.raises(ValueError,match="transaction"):
            verify_observation(state,bad,[3.,3.])
