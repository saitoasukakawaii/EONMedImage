"""Independent time-map audit for mixed-order native 0D/1D/3D held-pressure windows.

3D transport histories are reconstructed from raw stage rates, not from
endpoint Q*dt. 0D and 1D retain their accepted existing integration schemes.
A history-dependent pressure-work increment is not p_end times its volume
increment. Report raw pressure-work mismatch, and audit the predicted
history contribution separately. This does not assert total energy balance
or second-order convergence of the coupled system.
"""
import copy
import math
import numpy as np
from .coupling_ledger import audit_ledger


def _finite(x,name):
    if type(x) not in (int,float) or not math.isfinite(x):
        raise ValueError('invalid finite '+name)
    return float(x)


def integral_increment(scheme,h,q,*,previous_h=None,previous_increment=0.,previous_rate=0.,rho_infinity=.5):
    """Reconstruct z'=q by independent derivative coefficients in SI."""
    h=_finite(h,'step');q=_finite(q,'stage rate')
    old_v=_finite(previous_increment,'previous increment');old_q=_finite(previous_rate,'previous rate')
    rho=_finite(rho_infinity,'spectral radius')
    if scheme not in ('be','bdf2','generalized_alpha') or h<=0 or not 0<=rho<=1:
        raise ValueError('invalid temporal scheme or step')
    if previous_h is None or scheme=='be':
        return h*q,q
    hp=_finite(previous_h,'previous step')
    if hp<=0:raise ValueError('invalid previous step')
    if scheme=='bdf2':
        ratio=h/hp
        if ratio>2*(1+8*np.finfo(float).eps):raise ValueError('BDF2 step ratio exceeds 2')
        a=(1+2*ratio)/(1+ratio);b=ratio*ratio/(1+ratio)
        return (h*q+b*old_v)/a,q
    am=(3-rho)/(2*(1+rho));af=1/(1+rho);gamma=.5+am-af
    rate=(q-(1-am)*old_q)/am
    return h*((1-gamma)*old_q+gamma*rate),rate


def audit_temporal_ledger(records,*,scheme,steps_s,rho_infinity,junctions,
                         abs_volume_m3=5e-13,storage_abs_m3=1e-11,
                         storage_relative=.03,abs_pressure_pa=1e-8):
    if scheme not in ('bdf2','generalized_alpha') or not records or len(records)!=len(steps_s):
        raise ValueError('complete native high-order schedule required')
    if any(type(h) not in (int,float) or not math.isfinite(h) or h<=0 for h in steps_s):
        raise ValueError('positive finite scheduled steps required')
    rho=_finite(rho_infinity,'spectral radius')
    if not 0<=rho<=1:raise ValueError('invalid spectral radius')
    # Exact same physical mass/pressure checks as held BE, applied to a
    # separately labelled history-corrected work ledger. Raw native work
    # remains untouched in the input and in the reported defect below.
    corrected=copy.deepcopy(records)
    history={};previous_h=None;expected_t=0.
    max_errors={'integral_volume_m3':0.,'integral_rate_m3_s':0.,
                'integral_work_j':0.,'integral_power_w':0.,
                'raw_junction_work_defect_j':0.,'history_work_defect_j':0.,
                'history_corrected_junction_work_j':0.}
    order_counts={1:0,2:0}
    failures=[]
    def gate(name,got,expected,absolute):
        got=_finite(got,name);expected=_finite(expected,name)
        error=abs(got-expected);max_errors[name]=max(max_errors[name],error)
        if error>absolute+1e-9*max(abs(got),abs(expected)):
            failures.append({'window':k,'port':pid,'kind':name})
    for k,(row,proxy,h) in enumerate(zip(records,corrected,steps_s),1):
        if row.get('scheme')!=scheme or row['t0']!=expected_t or row['t1']!=expected_t+h:
            raise ValueError('scheme or accepted time schedule differs')
        order=1 if previous_h is None else 2
        af=1. if order==1 or scheme=='bdf2' else 1/(1+rho)
        order_counts[order]+=1
        observed=row['temporal']
        if not isinstance(observed,list) or len(observed)!=2 or {p['id'] for p in observed}!={0,1}:
            raise ValueError('two complete 3D temporal port receipts required')
        raw_by_id={p['id']:p for p in row['domains']['3D']['ports']}
        proxy_by_id={p['id']:p for p in proxy['domains']['3D']['ports']}
        for p in observed:
            pid=p['id'];raw=raw_by_id[pid];out=proxy_by_id[pid]
            if p['time_order']!=order or not math.isclose(_finite(p['evaluation_s'],'evaluation time'),expected_t+af*h,rel_tol=0,abs_tol=1e-14):
                raise ValueError('wrong stage order or evaluation time')
            pressure=_finite(p['stage_pressure_pa'],'stage pressure');q=_finite(p['stage_outward_flow_m3_s'],'stage flow')
            if not math.isclose(pressure,raw['pressure_pa'],rel_tol=1e-12,abs_tol=1e-12):
                raise ValueError('held pressure changed during native window')
            if af==1. and not math.isclose(q,_finite(p['endpoint_outward_flow_m3_s'],'endpoint flow'),rel_tol=1e-10,abs_tol=1e-14):
                raise ValueError('endpoint and stage flow differ on BE/BDF2')
            old=history.get(pid,(0.,0.,0.,0.))
            dv,rate=integral_increment(scheme,h,q,previous_h=previous_h,previous_increment=old[0],previous_rate=old[1],rho_infinity=rho)
            dw,power=integral_increment(scheme,h,pressure*q,previous_h=previous_h,previous_increment=old[2],previous_rate=old[3],rho_infinity=rho)
            gate('integral_volume_m3',-raw['inward_volume_m3'],dv,1e-19)
            gate('integral_rate_m3_s',p['integral_rate_m3_s'],rate,1e-14)
            gate('integral_work_j',-raw['inward_work_j'],dw,1e-18)
            gate('integral_power_w',p['integral_power_w'],power,1e-14)
            history[pid]=(dv,rate,dw,power)
            # Independent predicted inward correction: -W + p*V.
            # Subtract ONLY this known memory contribution from the native
            # increment in the auxiliary pressure-volume consistency audit.
            correction=-dw+pressure*dv
            out['inward_work_j']=raw['inward_work_j']-correction
            max_errors['history_work_defect_j']=max(max_errors['history_work_defect_j'],abs(correction))
        for group in junctions:
            def work(data):
                return math.fsum(next(x['inward_work_j'] for x in data['domains'][d]['ports'] if x['id']==i) for d,i in group)
            max_errors['raw_junction_work_defect_j']=max(max_errors['raw_junction_work_defect_j'],abs(work(row)))
            max_errors['history_corrected_junction_work_j']=max(max_errors['history_corrected_junction_work_j'],abs(work(proxy)))
        previous_h=h;expected_t+=h
    mass=audit_ledger(corrected,domain_ports={'0D':[0,1],'1D':[0,1],'3D':[0,1]},junctions=junctions,
         abs_volume_m3=abs_volume_m3,abs_pressure_pa=abs_pressure_pa,abs_work_j=1e-12,
         storage_abs_m3=storage_abs_m3,storage_relative=storage_relative)
    return {'scheme_3d':scheme,'rho_infinity':rho,'windows':len(records),'end_time_s':expected_t,
            'time_order_counts':{str(k):v for k,v in order_counts.items()},'temporal_max_errors':max_errors,
            'history_corrected_pressure_volume_ledger':mass,'temporal_failures':failures,
            'passed':mass['passed'] and not failures,
            'raw_pressure_work_conservation_qualified':False,'whole_system_second_order_qualified':False,
            'scope':'mixed temporal discretizations; independently reconstructed native 3D integral histories; raw work defect disclosed'}
