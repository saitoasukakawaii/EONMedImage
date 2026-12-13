import copy
import numpy as np
import pytest
from eonmedimage.exchange.temporal_ledger import integral_increment,audit_temporal_ledger
from eonmedimage.exchange.phase_acceptance import assess_cycles


def test_variable_bdf2_quadratic_and_ratio():
    a,rate=integral_increment('bdf2',.1,.2)
    assert a==pytest.approx(.02)  # BE startup
    # With exact previous increment for z=t^2 and q=2t, BDF2 is exact.
    b,r=integral_increment('bdf2',.15,.5,previous_h=.1,previous_increment=.01,previous_rate=.2)
    assert b==pytest.approx(.25**2-.1**2)
    with pytest.raises(ValueError,match='ratio'):integral_increment('bdf2',.21,.62,previous_h=.1)


def test_alpha_integral_linear_rate():
    rho=.5;am=(3-rho)/(2*(1+rho));af=1/(1+rho);gamma=.5+am-af
    h=.1;q=1.5
    v,r=integral_increment('generalized_alpha',h,q,previous_h=h,previous_rate=1.,rho_infinity=rho)
    assert r==pytest.approx(1.+.5/am)
    assert v==pytest.approx(h*((1-gamma)+gamma*r))


def make_records(scheme):
    # Exact discrete port history from separate algebraic coefficients.
    rows=[];t=0.;hp=None;oldv=[0.,0.];oldw=[0.,0.];oldq=[0.,0.];oldpower=[0.,0.]
    for k,h in enumerate([.125,.0625,.09375,.125]):
        pressure=[2.+k,1.+.2*k];q=[-1e-7,1e-7];d=[];temp=[]
        for i in range(2):
            p=pressure[i];power=p*q[i]
            if k==0:dv=h*q[i];dw=h*power;rate=q[i];pr=power;af=1.
            elif scheme=='bdf2':
                r=h/hp;den=1+2*r
                dv=(h*(1+r)*q[i]+r*r*oldv[i])/den
                dw=(h*(1+r)*power+r*r*oldw[i])/den;rate=q[i];pr=power;af=1.
            else:
                am=5/6;af=2/3;gamma=2/3
                rate=oldq[i]+(q[i]-oldq[i])/am
                pr=oldpower[i]+(power-oldpower[i])/am
                dv=h*((1-gamma)*oldq[i]+gamma*rate)
                dw=h*((1-gamma)*oldpower[i]+gamma*pr)
            d.append({'id':i,'inward_volume_m3':-dv,'pressure_pa':p,'inward_work_j':-dw})
            temp.append({'id':i,'time_order':1 if k==0 else 2,'evaluation_s':t+af*h,'stage_pressure_pa':p,
                'stage_outward_flow_m3_s':q[i],'endpoint_outward_flow_m3_s':q[i],
                'integral_rate_m3_s':rate,'integral_power_w':pr})
            oldv[i]=dv;oldw[i]=dw;oldq[i]=rate;oldpower[i]=pr
        # 0D and 1D exchange exactly opposite 3D volumes; their internal
        # shared port uses common held pressure. Each domain has zero net.
        z=[{'id':0,'pressure_pa':3.,'inward_volume_m3':d[0]['inward_volume_m3'],'inward_work_j':3*d[0]['inward_volume_m3']},
           {'id':1,'pressure_pa':pressure[1],'inward_volume_m3':-d[1]['inward_volume_m3'],'inward_work_j':-pressure[1]*d[1]['inward_volume_m3']}]
        # sign at internal 0D -> 1D connection must balance
        z[0]['inward_volume_m3']=d[1]['inward_volume_m3'];z[0]['inward_work_j']=3*z[0]['inward_volume_m3']
        a=[{'id':0,'pressure_pa':3.,'inward_volume_m3':-z[0]['inward_volume_m3'],'inward_work_j':-z[0]['inward_work_j']},
           {'id':1,'pressure_pa':pressure[0],'inward_volume_m3':-d[0]['inward_volume_m3'],'inward_work_j':-pressure[0]*d[0]['inward_volume_m3']}]
        rows.append({'scheme':scheme,'t0':t,'t1':t+h,'temporal':temp,
           'domains':{k:{'volume_before_m3':1e-5,'volume_after_m3':1e-5,'ports':v} for k,v in [('0D',z),('1D',a),('3D',d)]}})
        t+=h;hp=h
    return rows


@pytest.mark.parametrize('scheme',['bdf2','generalized_alpha'])
def test_mixed_work_history_not_silently_held(scheme):
    rows=make_records(scheme)
    kw={'scheme':scheme,'rho_infinity':.5,'steps_s':[.125,.0625,.09375,.125],
        'junctions':[[['0D',0],['1D',0]],[['1D',1],['3D',0]],[['3D',1],['0D',1]]]}
    r=audit_temporal_ledger(rows,**kw)
    assert r['passed'] and not r['raw_pressure_work_conservation_qualified']
    assert r['temporal_max_errors']['raw_junction_work_defect_j']>1e-10
    assert r['temporal_max_errors']['history_corrected_junction_work_j']<1e-20
    bad=copy.deepcopy(rows);bad[2]['domains']['3D']['ports'][0]['inward_work_j']+=1e-9
    assert not audit_temporal_ledger(bad,**kw)['passed']


def test_phase_requires_complete_accepted_grid_and_channels():
    rows=[{'accepted':True,'time_s':i/4,'channels':{'p':float(i%4),'v':1.}} for i in range(1,13)]
    kw={'period_s':1.,'phase_count':4,'start_s':0.,'channel_floors':{'p':.1,'v':1e-6},'required_channels':['p','v'],'tolerance':1e-6}
    assert assess_cycles(rows,**kw)['converged']
    with pytest.raises(ValueError,match='complete'):assess_cycles(rows[:-1],**kw)
    bad=copy.deepcopy(rows);bad[5]['time_s']+=.01
    with pytest.raises(ValueError,match='misaligned'):assess_cycles(bad,**kw)
    bad=copy.deepcopy(rows);bad[-1]['channels']['v']=1.01
    assert not assess_cycles(bad,**kw)['converged']
