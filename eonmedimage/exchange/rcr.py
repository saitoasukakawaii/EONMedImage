"""Explicit SI RCR contract and native 0D/EONSim representations.

No distal impedance is identified from CTA radius alone. Pressure datum,
initial capacitor state and reference volume are reviewed inputs.
"""
import numpy as np
_MMHG=133.322387415


def rcr_load(spec):
    keys={'Rp_pa_s_m3','Rd_pa_s_m3','C_m3_pa','distal_pressure_pa','initial_capacitor_pressure_pa'}
    if not isinstance(spec,dict) or set(spec)!=keys or any(type(v) not in (int,float) or not np.isfinite(v) for v in spec.values()):
        raise ValueError('complete finite SI RCR and pressure data required')
    if any(spec[k]<=0 for k in ('Rp_pa_s_m3','Rd_pa_s_m3','C_m3_pa')):
        raise ValueError('positive RCR components required')
    return {k:float(v) for k,v in spec.items()}


def impedance(spec,frequencies_hz):
    s=rcr_load(spec); f=np.asarray(frequencies_hz,float)
    if f.ndim!=1 or not len(f) or not np.isfinite(f).all() or np.any(f<0):
        raise ValueError('finite nonnegative frequencies required')
    return s['Rp_pa_s_m3']+s['Rd_pa_s_m3']/(1+2j*np.pi*f*s['Rd_pa_s_m3']*s['C_m3_pa'])


def advance_be(spec,pressure_cap_pa,outward_q_m3_s,dt_s,*,distal_pressure_pa=None):
    s=rcr_load(spec); pd=s['distal_pressure_pa'] if distal_pressure_pa is None else distal_pressure_pa
    if not np.isfinite([pressure_cap_pa,outward_q_m3_s,dt_s,pd]).all() or dt_s<=0:
        raise ValueError('finite state, flux, positive step required')
    rp,rd,c=(s[k] for k in ('Rp_pa_s_m3','Rd_pa_s_m3','C_m3_pa'))
    pc=(pressure_cap_pa+dt_s*(outward_q_m3_s+pd/rd)/c)/(1+dt_s/(rd*c))
    qd=(pc-pd)/rd
    return {'capacitor_pressure_pa':float(pc),'port_pressure_pa':float(pc+rp*outward_q_m3_s),
            'distal_flow_m3_s':float(qd),'storage_change_m3':float(c*(pc-pressure_cap_pa)),
            'volume_residual_m3':float(c*(pc-pressure_cap_pa)-dt_s*(outward_q_m3_s-qd))}


def native_0d_rcr(spec,*,name,upstream,downstream,zero_pressure_volume_m3,external_pressure_pa=0.):
    s=rcr_load(spec)
    if not np.isfinite([zero_pressure_volume_m3,external_pressure_pa]).all() or zero_pressure_volume_m3<0:
        raise ValueError('reviewed nonnegative reference volume required')
    v=zero_pressure_volume_m3+s['C_m3_pa']*(s['initial_capacitor_pressure_pa']-external_pressure_pa)
    if v<=0: raise ValueError('initial RCR volume must be positive')
    return {'type':'RCR','name':name,'from':upstream,'to':downstream,
            'Rp':s['Rp_pa_s_m3']*1e-6/_MMHG,'Rd':s['Rd_pa_s_m3']*1e-6/_MMHG,
            'C':s['C_m3_pa']*_MMHG*1e6,'V0':zero_pressure_volume_m3*1e6,'Vinit':v*1e6,
            'Pext':external_pressure_pa/_MMHG}


def eonsim_outlet(spec,tag):
    s=rcr_load(spec)
    if type(tag)!=int or not (tag==2 or 100<=tag<=2147483647):
        raise ValueError('explicit outlet patch tag required')
    return {'tag':tag,'proximal_resistance':s['Rp_pa_s_m3'],'distal_resistance':s['Rd_pa_s_m3'],
            'compliance':s['C_m3_pa'],'distal_pressure':s['distal_pressure_pa'],
            'initial_capacitor_pressure':s['initial_capacitor_pressure_pa']}
