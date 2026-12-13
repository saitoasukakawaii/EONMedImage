import json
import numpy as np
import pytest
from eonmedimage.exchange.rcr import impedance,advance_be,native_0d_rcr,eonsim_outlet
from eonmedimage.exchange.window_audit import audit_windows,periodic_gate
from eonmedimage.exchange.scenario_sensitivity import evaluate_scenarios
from eonmedimage.exchange.native_cardio1d import native_config
from eonmedimage.exchange.dissection_graph import dissection_graph
from test_medimg_native_exchange import example,settings
from test_medimg_19_26 import mini

def rcr():
    return {'Rp_pa_s_m3':2e8,'Rd_pa_s_m3':8e8,'C_m3_pa':1e-10,'distal_pressure_pa':9000.,'initial_capacitor_pressure_pa':10000.}

def test_rcr_units_and_be():
    s=rcr(); z=impedance(s,[0,1e7])
    assert z[0]==pytest.approx(1e9)
    assert z[-1].real==pytest.approx(2e8,rel=1e-9)
    r=advance_be(s,10000.,2e-7,.001)
    assert abs(r['volume_residual_m3'])<1e-20
    assert r['port_pressure_pa']==pytest.approx(r['capacitor_pressure_pa']+40)
    m=native_0d_rcr(s,name='r',upstream='a',downstream='b',zero_pressure_volume_m3=1e-6)
    assert m['Rp']==pytest.approx(200/133.322387415)
    assert m['C']==pytest.approx(1e-4*133.322387415)
    assert m['Vinit']==pytest.approx(2.)
    assert eonsim_outlet(s,100)['initial_capacitor_pressure']==10000.

def test_variable_wall_and_uncertainty():
    n=example(); n['branches'][0]['wall_thickness_m']=[.00025,.0003,.00023]
    v,r=native_config(n,**settings(),allow_variable_wall=True)
    assert 'hLists' in v['network'][0] and len(v['network'][0]['hLists'])==v['network'][0]['M']+1
    report=evaluate_scenarios(n,[{'id':'larger','radius_factor':1.1,'thickness_factor':1.2,'young_factor':.9}],reviewed=True)
    # Radius scaling changes Poiseuille R by rf^-4, regardless of radius profile.
    a=report['scenarios'][0]['branches'][0]; b=n['branches'][0]
    assert a['R_pa_s_m3']/b['R_pa_s_m3']==pytest.approx(1.1**-4)

def test_window_audit_detects_cancelling_port_errors():
    p=[{'id':1,'v1_out':1e-8,'v0_in':1e-8,'p1_pa':1e4,'p0_pa':1e4,'w1_out':1e-4,'w0_in':1e-4},
       {'id':2,'v1_out':-1e-8,'v0_in':-1e-8,'p1_pa':1e4,'p0_pa':1e4,'w1_out':-1e-4,'w0_in':-1e-4}]
    r={'t0':0.,'t1':.01,'v1_before':1e-6,'v1_after':1e-6,'v0_before':2e-6,'v0_after':2e-6,'ports':p}
    kw={'port_ids':[1,2],'abs_volume_m3':1e-16,'abs_pressure_pa':1e-6,'abs_work_j':1e-12}
    assert audit_windows([r],**kw)['passed']
    p[0]['v0_in']+=1e-9;p[1]['v0_in']-=1e-9
    a=audit_windows([r],**kw)
    assert not a['passed'] and len(a['failures'])==2
    p[0]['p0_pa']+=1.
    assert not audit_windows([r],**kw)['passed']

def test_periodic_gate_consecutive_pass_and_failure():
    wave=np.array([[1.,2.],[2.,3.]])
    out=periodic_gate([wave,wave,wave],[.1,.1],tolerance=.01)
    assert out['converged']
    assert not periodic_gate([wave,wave,2*wave,wave],[.1,.1],tolerance=.01)['converged']

def test_dissection_parallel_tears_preserved():
    d=mini(); r=dissection_graph(d,{'a':1e9,'b':2e9},reviewed=True)
    assert len(r['nodes'])==2 and len(r['tears'])==2
    assert all(x['from']=='TL' and x['to']=='FL1' for x in r['tears'])
    with pytest.raises(ValueError,match='resistance'):
        dissection_graph(d,{'a':1e9},reviewed=True)


def test_native_profile_accepts_flux_but_rejects_unrepresented_swirl():
    from eonmedimage.exchange.profile_projection import project_profile
    p=np.array([[0,0,0],[.002,0,0],[.002,.002,0],[0,.002,0],[.001,.001,0]])
    # outward -z; native +z
    f=np.array([[0,4,1],[1,4,2],[2,4,3],[3,4,0]])
    u=np.zeros((2,5,3));u[:,4,2]=[.03,.05]
    kw={'period_s':1.,'profile':{'axis':2,'lower':[0,0,0],'upper':[.002,.002,0]},
        'max_relative_l2':.01,'max_abs_error_m_s':.001,'velocity_floor_m_s':1e-6}
    r=project_profile(p,f,[0.,.5],u,**kw)
    np.testing.assert_allclose([x[1] for x in r['inlet']['flow_rate']['samples']],[.03*4e-6/3,.05*4e-6/3])
    assert r['max_relative_lumped_l2']<1e-12
    u[:,4,0]=.01
    with pytest.raises(ValueError,match='not representable'):
        project_profile(p,f,[0.,.5],u,**kw)

def test_audit_rejects_domain_swap_hidden_in_total():
    p=[{'id':1,'v1_out':0.,'v0_in':0.,'p1_pa':1e4,'p0_pa':1e4,'w1_out':0.,'w0_in':0.}]
    r={'t0':0.,'t1':.01,'v1_before':1e-6,'v1_after':1e-6,'v0_before':2e-6,'v0_after':2e-6,'ports':p}
    r2={**r,'t0':.01,'t1':.02,'v1_before':2e-6,'v1_after':2e-6,'v0_before':1e-6,'v0_after':1e-6}
    out=audit_windows([r,r2],port_ids=[1],abs_volume_m3=1e-16,abs_pressure_pa=1e-6,abs_work_j=1e-12)
    assert not out['passed'] and out['failures'][0]['kind']=='domain storage continuity'
